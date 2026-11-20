//! The worker groups a scheduler places requests on (`specs/scheduler-design.md` §2.1
//! `WorkerGroup` and `Capacity`).
//!
//! A worker group is the ranks that run the same blocks under one queue depth. Its
//! [`WorkerGroup`] row holds what the deployment configures for it, what its workers stated
//! when they were ready ([`Capacity`]), how the epoch's session with the buffer pool states it
//! (its [`GroupId`], memory, slot region and per class its device regions), and the occupancy the
//! scheduler counts. A scheduler's groups are its own: the data-parallel replicas of a configured
//! group under it and its media stages. A group of the `Experts`
//! role serves no phase and is never a placement.
//!
//! The rules here are SD §3.4 and §3.5:
//!
//! - **Phases and roles.** A group serves a phase when its workers stated it and its role
//!   allows it: an `Experts` group serves none.
//! - **Occupancy.** The stage that serves a phase holds at most `Capacity::rows` requests at once.
//!   A request holds the stage while a call of the phase is in flight, so its further calls (a
//!   pipelined decode, the next denoising step) run beside it; the denoiser is held from the
//!   request's latent preparation to its last applied step, since its trajectory lives there
//!   across the gaps between its calls (SD §7.3).
//! - **Buckets.** A batch is formed only while it fits a bucket the workers captured.

use crate::batch::cache::CacheGroupKind;
pub(super) use crate::batch::capacity::variants;
use crate::batch::{Batch, Capacity, Extent, Phase, Shape};
use proto::config::{BlockConfig, HostBlock, KvCacheConfig, WorkerGroupConfig, WorkerGroupRole};
use proto::request::{DiffusionRequest, GenerationFeatures};
use storage::Key;
use storage::runtime::{self, GroupId};
use uniserve::video::{Pipeline, ProductSpec};

use super::Error;

/// One worker group of a scheduler.
///
/// Invariants: `in_flight <= config.queue_depth` and `occupied[p] <= capacity.rows[p]` for every
/// phase index `p`.
#[derive(Clone, Debug)]
pub(crate) struct WorkerGroup {
    /// The group as the deployment configures it: its role, ranks and queue depth.
    config: WorkerGroupConfig,
    /// What the group's workers serve, as they stated it once they were ready.
    capacity: Capacity,
    /// The group as the epoch's session with the buffer pool states it: the [`GroupId`] batches,
    /// requests and stamps name it by, the device memory its ranks address, its slot region, and
    /// per class the device regions its owners' blocks are taken from, as indices into the
    /// session's regions (one per class, one per backing rank of a product, none for a class the
    /// group lacks).
    layout: runtime::Group,
    /// Per position of the group's ranks, the phases the blocks the deployment places there serve
    /// (`crate::process::ranks::rank::video::served_phases`), resolved once against the media
    /// pipeline the group states; empty for a group of a text deployment.
    positions: Vec<Vec<Phase>>,
    /// Per phase, by [`Phase::index`], the requests the stage serving it holds now.
    occupied: [u32; Phase::COUNT],
    /// Batches submitted to the group whose output has not been applied.
    in_flight: u32,
    /// Requests placed on the group.
    num_requests: u32,
}

impl WorkerGroup {
    /// A group with nothing placed on it and nothing in flight.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidRequest`] for a media group whose configuration places a block the
    /// pipeline it states declares no part of, or a block of a form its owner does not admit.
    pub(crate) fn new(
        config: WorkerGroupConfig,
        capacity: Capacity,
        layout: runtime::Group,
    ) -> Result<Self, Error> {
        let positions = match &capacity.pipeline {
            Some(pipeline) => (0..config.ranks.len())
                .map(|position| {
                    crate::process::ranks::rank::video::served_phases(pipeline, &config, position)
                })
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
            occupied: [0; Phase::COUNT],
            in_flight: 0,
            num_requests: 0,
        })
    }

    /// The number the session gives the group.
    pub(crate) fn id(&self) -> GroupId {
        self.layout.id
    }

    /// The configured identifier of the group.
    pub(crate) fn name(&self) -> &str {
        self.config.id.0.as_str()
    }

    /// How many worker ranks back the group.
    pub(crate) fn rank_count(&self) -> usize {
        self.config.ranks.len()
    }

    /// The index of the session's slot region for this group.
    pub(crate) fn slot_region(&self) -> usize {
        usize::from(self.layout.slots)
    }

    /// The device regions the group's owners take blocks of `class` from, as indices into the
    /// session's regions; empty for a class the group lacks.
    pub(crate) fn regions(&self, class: u8) -> &[u8] {
        self.layout
            .regions
            .get(usize::from(class))
            .map_or(&[], Vec::as_slice)
    }

    /// The regions the group receives crossed blocks of `class` into, as indices into the
    /// session's regions; empty for a class the group does not receive.
    pub(crate) fn receiving_regions(&self, class: u8) -> &[u8] {
        self.layout
            .receives
            .get(usize::from(class))
            .map_or(&[], Vec::as_slice)
    }

    /// Whether the group states any receiving region for `class`.
    pub(crate) fn has_receiving_regions(&self, class: u8) -> bool {
        !self.receiving_regions(class).is_empty()
    }

    /// Whether `self` and `other` share a device region for `class`, or at least one states none.
    pub(crate) fn passes_class_with(&self, other: &Self, class: u8, crossing: bool) -> bool {
        let ours = self.regions(class);
        let theirs = other.regions(class);
        ours.is_empty()
            || theirs.is_empty()
            || ours.iter().any(|region| theirs.contains(region))
            || (crossing
                && (self.has_receiving_regions(class) || other.has_receiving_regions(class)))
    }

    /// Whether `self` reads blocks of `class` from `writer` (either sharing a region or
    /// receiving the class via a crossing).
    pub(crate) fn reads_class_from(&self, writer: &Self, class: u8) -> bool {
        self.regions(class)
            .iter()
            .any(|region| writer.regions(class).contains(region))
            || self.has_receiving_regions(class)
    }

    /// Whether the group runs calls of `phase`: its workers stated the phase, and its role
    /// allows it. An `Experts` group serves the deployment's schedulers and runs no phase of a
    /// request; a model group runs every phase its workers serve, whatever the replica's role,
    /// which decides which requests the scheduler takes (`super::handoff`).
    pub(crate) fn serves(&self, phase: Phase) -> bool {
        self.config.role == WorkerGroupRole::Model && self.capacity.serves(phase)
    }

    /// Whether the group's workers stated at least one phase.
    pub(crate) fn serves_any_phase(&self) -> bool {
        self.capacity.phases != 0
    }

    /// How many requests are currently placed on this group.
    pub(crate) fn num_requests(&self) -> u32 {
        self.num_requests
    }

    /// How many submitted batches of this group have not had their output applied yet.
    pub(crate) fn in_flight(&self) -> u32 {
        self.in_flight
    }

    /// Whether the group's submission queue can take another batch right now.
    pub(crate) fn has_queue_room(&self) -> bool {
        (self.in_flight as usize) < self.config.queue_depth
    }

    /// Whether the group's queue holds one more batch beyond `formed` already assembled in this step.
    pub(crate) fn can_queue(&self, formed: usize) -> bool {
        (self.in_flight as usize).saturating_add(formed) < self.config.queue_depth
    }

    /// Counts a batch submitted to this group.
    pub(crate) fn submit_batch(&mut self) {
        self.in_flight = self.in_flight.saturating_add(1);
    }

    /// Counts a submitted batch whose output has been applied.
    pub(crate) fn complete_batch(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    /// Updates the group's queue depth and recomputes its call window accordingly.
    pub(crate) fn retune_queue_depth(&mut self, depth: usize) {
        if self.config.queue_depth == depth {
            return;
        }
        self.config.queue_depth = depth;
        self.refresh_call_window();
    }

    /// Applies updated kernel-generation phases and captured buckets, refreshing the call window
    /// when buckets change.
    pub(crate) fn update_graphs(&mut self, phases: Option<u32>, buckets: Option<&[Shape]>) {
        if let Some(phases) = phases {
            self.capacity.phases = phases;
        }
        if let Some(buckets) = buckets
            && self.capacity.buckets != buckets
        {
            self.capacity.buckets = buckets.to_vec();
            self.refresh_call_window();
        }
    }

    fn refresh_call_window(&mut self) {
        let calls = self.capacity.buckets.iter().map(|shape| shape.rows).max();
        let window = crate::memory::division::call_window(
            self.config.queue_depth,
            calls.unwrap_or(1).max(1) as usize,
        );
        if let Ok(window) = window {
            self.capacity.call_window = u32::try_from(window).unwrap_or(u32::MAX);
        }
    }

    /// Request slots the group's workers hold.
    pub(crate) fn slots(&self) -> u32 {
        self.capacity.slots
    }

    /// Longest token sequence the group's page tables are laid out for.
    pub(crate) fn max_model_len(&self) -> u32 {
        self.capacity.max_model_len
    }

    /// Maximum unresolved calls per request allowed on this group (at least 1).
    pub(crate) fn call_window(&self) -> u32 {
        self.capacity.call_window.max(1)
    }

    /// Default denoising steps stated by the group's workers.
    pub(crate) fn denoise_steps(&self) -> u32 {
        self.capacity.denoise_steps
    }

    /// Beginning-of-sequence token id stated by the group's workers.
    pub(crate) fn bos_token_id(&self) -> u32 {
        self.capacity.bos_token_id
    }

    /// Token history window required by the model on new slots.
    pub(crate) fn token_history(&self) -> u32 {
        self.capacity.token_history
    }

    /// Feature bytes per vision token stated by the group's encoder workers.
    pub(crate) fn feature_bytes(&self) -> u32 {
        self.capacity.feature_bytes
    }

    /// End-of-sequence token ids stated by the group's workers.
    pub(crate) fn eos_token_ids(&self) -> &[u32] {
        self.capacity.eos_token_ids.as_slice()
    }

    /// Cache group kinds and block sizes (in class order).
    pub(crate) fn cache_groups(&self) -> &[(CacheGroupKind, u32)] {
        self.capacity.cache_groups.as_slice()
    }

    /// Whether the group holds a KV cache.
    pub(crate) fn has_kv_cache(&self) -> bool {
        self.capacity.kv_cache.is_some()
    }

    /// KV cache configuration of this group, if it holds one.
    pub(crate) fn kv_cache(&self) -> Option<&KvCacheConfig> {
        self.capacity.kv_cache.as_ref()
    }

    /// Decoded tokens between recurrent-state checkpoints on this group, if it holds a KV cache.
    pub(crate) fn state_interval(&self) -> Option<u32> {
        self.capacity
            .kv_cache
            .as_ref()
            .map(|config| config.state_interval.get())
    }

    /// Block size of the group's recurrent-state cache group, when present and positive.
    pub(crate) fn state_block(&self) -> Option<u32> {
        self.capacity
            .cache_groups
            .iter()
            .find(|(kind, _)| kind.is_state())
            .map(|&(_, block)| block)
            .filter(|block| *block > 0)
    }

    /// KV page size in tokens stated in a token batch: the first required cache group's block
    /// size, else the first cache group's; 0 without a cache.
    pub(crate) fn page_size(&self) -> u32 {
        let groups = &self.capacity.cache_groups;
        groups
            .iter()
            .find(|(kind, _)| kind.required_rows())
            .or(groups.first())
            .map_or(0, |&(_, block)| block)
    }

    /// Whether the group's buckets and slot limit hold one more call of `phase` in `batch`.
    pub(crate) fn holds_batch(&self, batch: &Batch, phase: Phase) -> bool {
        self.capacity.holds(batch, phase)
    }

    /// Shapes captured by this group's workers.
    pub(crate) fn buckets(&self) -> &[Shape] {
        self.capacity.buckets.as_slice()
    }

    /// Most tokens a prefill chunk on this group holds: its widest captured prefill bucket's;
    /// unbounded when it captured none.
    pub(crate) fn widest_prefill(&self) -> u32 {
        self.capacity
            .buckets
            .iter()
            .filter(|shape| variants(Phase::Prefill).contains(&shape.variant))
            .map(|shape| shape.tokens)
            .max()
            .unwrap_or(u32::MAX)
    }

    /// Whether every rank of this group that runs calls of `phase` runs calls of `before` too,
    /// so each such rank's worker executes `before` ahead of `phase` in submission order.
    pub(crate) fn orders_phases(&self, before: Phase, phase: Phase) -> bool {
        self.positions
            .iter()
            .all(|phases| !phases.contains(&phase) || phases.contains(&before))
    }

    /// First rank index in this group that serves `phase`, if any.
    pub(crate) fn first_rank_serving(&self, phase: Phase) -> Option<usize> {
        (0..self.config.ranks.len()).find(|&position| {
            self.positions
                .get(position)
                .is_some_and(|phases| phases.contains(&phase))
        })
    }

    /// Smallest of this group's captured media shapes that holds `video` and states the bytes of
    /// every product kind, with its trajectory's and products' bytes.
    pub(crate) fn captured_media(
        &self,
        video: &DiffusionRequest,
    ) -> Option<&(Shape, u64, Vec<u64>)> {
        let declared = self
            .capacity
            .pipeline
            .as_ref()
            .map(|pipeline| pipeline.products.len());
        self.capacity
            .media_bytes
            .iter()
            .filter(|(shape, _, bytes)| {
                Some(bytes.len()) == declared && shape_holds_video(shape, video)
            })
            .min_by_key(|(shape, _, _)| *shape)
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

    /// Whether the stage that serves `phase` can take the next call of a request: the request
    /// holds the stage already (`already_holding`), or the stage holds fewer requests than its
    /// rows.
    pub(crate) fn has_room(&self, phase: Phase, already_holding: bool) -> bool {
        let stage = self.stage(phase).index();
        match (self.occupied.get(stage), self.capacity.rows.get(stage)) {
            (Some(occupied), Some(rows)) => already_holding || occupied < rows,
            _ => false,
        }
    }

    /// Counts a scheduled call of `phase` of a request, whose `in_flight_after` already counts
    /// this call: the request takes the stage when the call is its only one of the phase in
    /// flight, or, on the denoiser, when the call is its latent preparation.
    pub(crate) fn occupy(&mut self, phase: Phase, in_flight_after: u32) {
        let stage = self.stage(phase);
        let takes = match stage {
            Phase::Denoise => phase == Phase::LatentPrepare,
            _ => in_flight_after == 1,
        };
        if takes && let Some(occupied) = self.occupied.get_mut(stage.index()) {
            *occupied += 1;
        }
    }

    /// Counts the applied output of a call of `phase` of a request, whose `in_flight_after` and
    /// `denoising_done` already reflect this completion: the request gives the stage up when no
    /// call of the phase remains in flight, or, on the denoiser, when the output is its last step.
    pub(crate) fn vacate(&mut self, phase: Phase, in_flight_after: u32, denoising_done: bool) {
        let stage = self.stage(phase);
        let gives_up = match stage {
            Phase::Denoise => phase == Phase::Denoise && denoising_done,
            _ => in_flight_after == 0,
        };
        if gives_up {
            self.release(stage);
        }
    }

    /// Counts a request placed on the group; [`WorkerGroup::leave`] takes it out again.
    pub(crate) fn join(&mut self) {
        self.num_requests += 1;
    }

    /// Takes a request off the group, once for each [`WorkerGroup::join`], releasing every stage
    /// in `held_stages` that the request still occupied on this group.
    pub(crate) fn leave(&mut self, held_stages: &[Phase]) {
        self.num_requests = self.num_requests.saturating_sub(1);
        for &phase in held_stages {
            // Each stage once: a latent preparation's hold is the denoiser's.
            if self.stage(phase) == phase {
                self.release(phase);
            }
        }
    }

    fn release(&mut self, stage: Phase) {
        if let Some(occupied) = self.occupied.get_mut(stage.index()) {
            *occupied = occupied.saturating_sub(1);
        }
    }

    /// The block of this group whose ranks serve video decodes, by the pipeline of `groups`.
    pub(crate) fn decoder_block<'a>(&'a self, groups: &[Self]) -> Option<&'a BlockConfig> {
        pipeline(groups)?
            .serving(Phase::VideoDecode)
            .find_map(|block| self.config.blocks.get(&block.name))
    }

    /// Whether `self`'s video codec encodes every unit decoded by `decoder` on the host that
    /// decoded it (`S/worker/codecs.rs:25`).
    pub(crate) fn encodes_on_host_of(&self, decoder: &Self, groups: &[Self]) -> bool {
        let (Some(decoding), Some(encoding)) = (
            decoder.decoder_block(groups),
            self.config.blocks.get(HostBlock::VideoCodec.name()),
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
            host(&decoder.config, decoding.ranks.get(position / per_decoder))
                == host(&self.config, encoding.ranks.get(position / per_encoder))
        })
    }

    /// Agreed page seeds across `groups`, or `None` if two groups disagree.
    pub(super) fn agreed_seeds(groups: &[Self]) -> Option<Vec<Key>> {
        agreed(groups.iter().map(|group| &group.capacity.seeds))
    }

    /// Agreed encoder weight identity across `groups`, or `None` if two groups disagree.
    pub(super) fn agreed_encoder_identity(groups: &[Self]) -> Option<String> {
        agreed(groups.iter().map(|group| &group.capacity.encoder_identity))
    }

    /// Agreed latent seed across `groups`, or `None` if two groups disagree.
    pub(super) fn agreed_latent_seed(groups: &[Self]) -> Option<u64> {
        agreed(groups.iter().map(|group| &group.capacity.latent_seed))
    }

    /// Agreed media pipeline across `groups`, or `None` if two groups disagree.
    pub(super) fn agreed_pipeline(groups: &[Self]) -> Option<Option<Pipeline>> {
        agreed(groups.iter().map(|group| &group.capacity.pipeline))
    }

    /// The ceilings derived from the capacities of `groups`.
    pub(super) fn ceilings_of(groups: &[Self]) -> Ceilings {
        ceilings(groups.iter().map(|group| &group.capacity))
    }
}

/// The media pipeline the groups serve parts of (`Capacity::pipeline`); `None` for text.
pub(super) fn pipeline(groups: &[WorkerGroup]) -> Option<&Pipeline> {
    groups
        .iter()
        .find_map(|group| group.capacity.pipeline.as_ref())
}

/// The products of the groups' pipeline, in the order of their classes; empty for text.
pub(super) fn products(groups: &[WorkerGroup]) -> &[ProductSpec] {
    pipeline(groups).map_or(&[], |pipeline| pipeline.products.as_slice())
}

/// The one value of `stated` that every group stating a non-default value agrees on.
fn agreed<'a, T>(stated: impl IntoIterator<Item = &'a T>) -> Option<T>
where
    T: Clone + Default + PartialEq + 'a,
{
    let empty = T::default();
    let mut stated = stated.into_iter().filter(|value| **value != empty);
    let first = stated.next().cloned().unwrap_or_default();
    stated.all(|other| *other == first).then_some(first)
}

/// Whether a captured denoising shape holds a video request (`crate::runner::buckets`).
pub(super) fn shape_holds_video(shape: &Shape, video: &DiffusionRequest) -> bool {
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

/// The generation features `groups` serve (SD §7.2).
pub(super) fn served_features(groups: &[WorkerGroup]) -> GenerationFeatures {
    let serves = |phase: Phase| groups.iter().any(|group| group.serves(phase));
    let mut features = GenerationFeatures::empty();
    if serves(Phase::Prefill) && (serves(Phase::Decode) || serves(Phase::Verify)) {
        features |= GenerationFeatures::UNDERSTANDING;
    }
    if serves(Phase::VisionEncode) {
        features |= GenerationFeatures::VISION_ENCODE;
    }
    if serves(Phase::LatentEncode) {
        features |= GenerationFeatures::LATENT_ENCODE;
    }
    features
}

/// What a scheduler's groups bound its steps to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ceilings {
    /// Tokens of one step, and of one prefill chunk: the widest prefill bucket the workers
    /// captured; `u32::MAX` when they captured none, and nothing binds.
    pub tokens: u32,
    /// Calls of one step: the largest bucket's rows; `usize::MAX` when none binds.
    pub rows: usize,
}

/// The ceilings of a scheduler whose workers captured the buckets of `capacities`: the step's
/// tokens and a prefill chunk at most the widest prefill bucket's tokens, its calls at most the
/// largest bucket's rows. A bound no captured bucket states (no group captured a prefill, or any,
/// bucket: no such batch is formed) does not bind.
pub fn ceilings<'a>(capacities: impl IntoIterator<Item = &'a Capacity>) -> Ceilings {
    let buckets: Vec<&crate::batch::Shape> = capacities
        .into_iter()
        .flat_map(|capacity| &capacity.buckets)
        .collect();

    let tokens = buckets
        .iter()
        .filter(|shape| shape.variant.stage() == crate::batch::Stage::Prefill)
        .map(|shape| shape.tokens)
        .max()
        .unwrap_or(u32::MAX);
    let rows = buckets
        .iter()
        .map(|shape| shape.rows as usize)
        .max()
        .unwrap_or(usize::MAX);

    Ceilings { tokens, rows }
}

#[cfg(test)]
impl WorkerGroup {
    pub(crate) fn capacity_for_test(&self) -> &Capacity {
        &self.capacity
    }

    pub(crate) fn capacity_mut(&mut self) -> &mut Capacity {
        &mut self.capacity
    }

    pub(crate) fn config_for_test(&self) -> &WorkerGroupConfig {
        &self.config
    }

    pub(crate) fn config_mut(&mut self) -> &mut WorkerGroupConfig {
        &mut self.config
    }

    pub(crate) fn layout_for_test(&self) -> &runtime::Group {
        &self.layout
    }

    pub(crate) fn layout_mut(&mut self) -> &mut runtime::Group {
        &mut self.layout
    }

    pub(crate) fn set_num_requests_for_test(&mut self, count: u32) {
        self.num_requests = count;
    }

    pub(crate) fn set_in_flight_for_test(&mut self, calls: u32) {
        self.in_flight = calls;
    }

    pub(crate) fn add_in_flight_for_test(&mut self, calls: u32) {
        self.in_flight += calls;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::batch::{Batch, BatchId, Columns, Extent, Phase, Shape, Variant};
    use proto::config::{WorkerGroupConfig, WorkerGroupId, WorkerGroupRole, WorkerRank};
    use storage::runtime::{self, GroupId};

    use super::super::Request;
    use super::{Capacity, WorkerGroup};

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

    fn pipeline() -> uniserve::video::Pipeline {
        testkit::layouts::pipeline()
    }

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

    fn request(id: u64) -> Request {
        Request::for_test(id)
    }

    fn schedule(group: &mut WorkerGroup, request: &mut Request, phase: Phase) {
        assert!(group.has_room(phase, request.holds_stage(phase, group)));
        request.record_scheduled_call(phase, 0);
        group.occupy(phase, request.in_flight(phase));
    }

    fn complete(group: &mut WorkerGroup, request: &mut Request, phase: Phase) {
        let index = request.completed_count(phase);
        request.complete(phase, index);
        group.vacate(
            phase,
            request.in_flight(phase),
            request.finished_denoising(group),
        );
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
            requests: (0..calls).map(proto::request::RequestId).collect(),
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
        assert!(!group.has_room(Phase::Decode, second.holds_stage(Phase::Decode, &group)));

        complete(&mut group, &mut first, Phase::Decode);
        assert!(!group.has_room(Phase::Decode, second.holds_stage(Phase::Decode, &group)));
        complete(&mut group, &mut first, Phase::Decode);
        assert!(group.has_room(Phase::Decode, second.holds_stage(Phase::Decode, &group)));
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
        first.complete(Phase::VideoEncode, 1);
        group.vacate(
            Phase::VideoEncode,
            first.in_flight(Phase::VideoEncode),
            first.finished_denoising(&group),
        );
        assert!(!group.has_room(
            Phase::VideoEncode,
            second.holds_stage(Phase::VideoEncode, &group)
        ));

        first.complete(Phase::VideoEncode, 0);
        group.vacate(
            Phase::VideoEncode,
            first.in_flight(Phase::VideoEncode),
            first.finished_denoising(&group),
        );
        assert!(group.has_room(
            Phase::VideoEncode,
            second.holds_stage(Phase::VideoEncode, &group)
        ));
    }

    #[test]
    fn the_denoiser_is_held_from_latent_preparation_to_the_last_applied_step() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::LatentPrepare, Phase::Denoise], 1),
        );
        let (mut first, second) = (request(1), request(2));

        schedule(&mut group, &mut first, Phase::LatentPrepare);
        assert!(!group.has_room(
            Phase::LatentPrepare,
            second.holds_stage(Phase::LatentPrepare, &group)
        ));

        // Between its calls nothing of the first request is in flight, and it keeps the denoiser.
        complete(&mut group, &mut first, Phase::LatentPrepare);
        schedule(&mut group, &mut first, Phase::Denoise);
        complete(&mut group, &mut first, Phase::Denoise);
        assert!(!group.has_room(
            Phase::LatentPrepare,
            second.holds_stage(Phase::LatentPrepare, &group)
        ));

        schedule(&mut group, &mut first, Phase::Denoise);
        complete(&mut group, &mut first, Phase::Denoise);
        assert!(group.has_room(
            Phase::LatentPrepare,
            second.holds_stage(Phase::LatentPrepare, &group)
        ));
    }

    #[test]
    fn a_request_that_ends_before_its_last_step_holds_the_denoiser_until_it_leaves() {
        let mut group = group(
            config("g", WorkerGroupRole::Model, &["a"]),
            capacity(&[Phase::LatentPrepare, Phase::Denoise], 1),
        );
        let (mut first, second) = (request(1), request(2));
        first.assign_phase(Phase::LatentPrepare, group.id());
        first.assign_phase(Phase::Denoise, group.id());
        group.join();

        schedule(&mut group, &mut first, Phase::LatentPrepare);
        complete(&mut group, &mut first, Phase::LatentPrepare);
        schedule(&mut group, &mut first, Phase::Denoise);
        complete(&mut group, &mut first, Phase::Denoise);
        first.set_status_for_test(super::super::RequestStatus::Finished);
        assert!(!group.has_room(
            Phase::LatentPrepare,
            second.holds_stage(Phase::LatentPrepare, &group)
        ));

        let held = first.held_stages_on(&group);
        group.leave(&held);
        assert!(group.has_room(
            Phase::LatentPrepare,
            second.holds_stage(Phase::LatentPrepare, &group)
        ));
        assert_eq!(group.num_requests(), 0);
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
}
