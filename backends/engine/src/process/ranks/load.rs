//! Rank loading, collective setup, and `ModelRunner` construction.

use std::collections::BTreeMap;
use std::sync::{Arc, Barrier, Mutex, OnceLock, Weak};

use anyhow::{Context as _, Result, bail};
use nn::WeightKey;
use nn::family::ExpertOrder;
use ops::Generation;
use ops::collective::Meet;
use platform::{DeviceId, Stream};
use proto::config::{DEFAULT_BLOCK, EngineArgs, Partition, WorkerGroupConfig};
use uniserve::video::{Phase, Pipeline};

use super::memory::{Peaks, fewest_units, granularity, replaces};
use super::model::{Collective, Mapping, ModelRunner, graph_buckets, placed_ranks};
use super::text::{Keys, encoder_class, keys, profile, vision_runner};
use super::video::{DenoiserGroups, VideoRank, held_kinds, product_ranks};
use crate::batch::Batch;
use crate::batch::capacity::HostBlock;
use crate::memory::buffers::{BufferMemory, UNIT_BYTES};
use crate::memory::client::StorageClient;
use crate::memory::division;
use crate::memory::graph_pool::GraphPool;
use crate::memory::pool::{CacheLayout, KvCacheMemory};
use crate::memory::reload::MetaWeights;
use crate::memory::room::RoomAsk;
use crate::memory::weights::WeightStore;
use crate::package::video_api::VideoFamily;
use crate::parallel::{HostGroup, Rendezvous};
use crate::process::binding;
use crate::runner::graphs::{Graphs, Profiles};
use crate::runner::step::experts::JoinHook;
use crate::runner::step::{StepConfig, StepRunner, vision};
use crate::worker::Worker;

/// Checks the blocks every media group of `groups` places against their owners' declarations.
pub(crate) fn check_blocks(pipeline: &Pipeline, groups: &[WorkerGroupConfig]) -> Result<()> {
    for group in groups {
        for (name, block) in &group.blocks {
            let partition = if name == DEFAULT_BLOCK {
                Partition::Group
            } else if let Some(host) = HostBlock::of(name) {
                host.partition()
            } else {
                pipeline
                    .block(name)
                    .with_context(|| {
                        let declared: Vec<&str> = pipeline
                            .blocks
                            .iter()
                            .map(|block| block.name.as_str())
                            .chain(HostBlock::ALL.iter().map(|host| host.name()))
                            .collect();
                        format!(
                            "worker group {}: block {name} is no part of the pipeline the model \
                             family declares (blocks {})",
                            group.id,
                            declared.join(", ")
                        )
                    })?
                    .partition
            };
            block.admits(partition).map_err(|refusal| {
                anyhow::anyhow!("block {name} of worker group {}: {refusal}", group.id)
            })?;
        }
    }
    Ok(())
}

/// How the weight binding loads this rank's model again: the rank's model runner, pointed at the
/// target.
pub(crate) struct RankModel {
    model_runner: ModelRunner,
}

impl RankModel {
    pub(crate) fn new(model_runner: ModelRunner) -> Self {
        Self { model_runner }
    }
}

impl RankModel {
    /// The rank's model runner pointed at `target`'s checkpoint, drafts and deployment module.
    fn aimed(&self, target: &crate::process::binding::Target) -> Result<ModelRunner> {
        self.model_runner.aimed(target)
    }
}

impl crate::process::binding::ModelLoad for RankModel {
    fn load(
        &self,
        target: &crate::process::binding::Target,
        weights: &dyn nn::RetainedWeights,
    ) -> std::result::Result<(), String> {
        self.model(target, weights).map(drop)
    }

    fn model(
        &self,
        target: &crate::process::binding::Target,
        weights: &dyn nn::RetainedWeights,
    ) -> std::result::Result<crate::runner::model::Model, String> {
        let model_runner = self.aimed(target).map_err(|error| format!("{error:#}"))?;
        let loaded = if model_runner.is_video() {
            model_runner
                .load_video(weights)
                .map(crate::runner::model::Model::from_video)
        } else {
            model_runner
                .load_text(weights, &target.experts)
                .map(crate::runner::model::Model::from_text)
        };
        loaded.map_err(|error| format!("{error:#}"))
    }

    fn expert_layers(&self) -> BTreeMap<String, u32> {
        self.model_runner.expert_layers()
    }
}

impl ModelRunner {
    /// The epoch `launch` builds, with this node's arguments resolved against it.
    #[cfg(test)]
    pub(crate) fn of(launch: &EngineArgs) -> Result<Self> {
        Self::of_with_video(launch, None)
    }

    /// The epoch `launch` builds, with an optional packaged video pipeline family.
    pub(crate) fn of_with_video(
        launch: &EngineArgs,
        video_family: Option<Arc<dyn VideoFamily>>,
    ) -> Result<Self> {
        let build = &launch.engine_config;
        let mapping = Mapping::of(launch, build)?;
        if launch.devices.is_empty() {
            bail!(
                "rank {} of group {} was started with no device to serve",
                launch.rank,
                launch.group
            );
        }
        let mut devices = Vec::with_capacity(launch.devices.len());
        for ordinal in &launch.devices {
            let ordinal = i32::try_from(*ordinal).with_context(|| {
                format!("device ordinal {ordinal} is outside the driver's range")
            })?;
            devices.push(DeviceId(ordinal));
        }
        // A speculating deployment's decode steps are verifications, each prefill and
        // verification followed by its drafter's bucket.
        let buckets = graph_buckets(build, &build.cuda_graph)?
            .with_drafts(build.speculative.num_draft_tokens);
        let rows_bound = u32::try_from(build.max_running_requests.get())
            .context("more request slots than the protocol addresses")?;
        let mut runner = Self {
            launch: Arc::new(launch.clone()),
            devices,
            slots: rows_bound,
            buckets,
            rank: launch.rank,
            group: launch.group.clone(),
            world_size: launch.world_size as usize,
            mapping,
            union: None,
            video_family,
            pipeline: None,
            condition_rows: None,
        };
        if runner.is_video() {
            let (_, opened) = runner.open_video_checkpoint()?;
            let pipeline = opened.pipeline();
            pipeline
                .check()
                .context("the model family declares a pipeline execution cannot run")?;
            check_blocks(&pipeline, &build.parallel.worker_groups)
                .context("the deployment places a block its pipeline does not admit")?;
            runner.pipeline = Some(Arc::new(pipeline));
            runner.condition_rows = Some(runner.condition_capacity(opened.as_ref())?);
        }
        Ok(runner)
    }

    /// One model runner per rank this process serves (one main process drives every device of its
    /// node, one worker each), in rank order, each numbered and placed as the deployment places it
    /// on this process's host ([`placed_ranks`]).
    pub(crate) fn ranks(&self) -> Result<Vec<Self>> {
        let text = !self.is_video();
        let attention = self.attention_ranks()?;
        // Dedicated expert ranks hold the experts between them, whatever the schedulers number.
        let expert_ranks = match attention {
            0 => self.mapping.expert_parallel,
            _ => self.devices.len() as u32 - attention,
        };
        let union_ranks = expert_ranks + attention;
        let tensor = self.mapping.tensor_parallel;
        if text && tensor > 1 && union_ranks > 1 {
            bail!(
                "a deployment of {tensor} tensor ranks and {union_ranks} expert ranks in one \
                 process: a tensor group and an expert union of one process's devices are not \
                 served together"
            );
        }
        if text {
            self.check_text_groups(union_ranks)?;
        }
        // This process's ranks, each on the device that places it ([`placed_ranks`]).
        let placed = placed_ranks(&self.launch)?;
        let count = placed.len();
        if text && union_ranks == 1 {
            return placed
                .into_iter()
                .map(|(rank, _, _, device)| {
                    let mut rank_runner = self.placed(rank)?;
                    rank_runner.devices = vec![device];
                    Ok(rank_runner)
                })
                .collect();
        }
        if !text {
            return self.media_ranks();
        }
        if count != union_ranks as usize {
            bail!(
                "this node serves {count} devices and the deployment's experts are exchanged over \
                 {union_ranks} ranks: an expert union lives on one node's devices, one rank each"
            );
        }
        let groups = &self.engine_config().parallel.worker_groups;
        placed
            .into_iter()
            .enumerate()
            .map(|(index, (rank, group, _, device))| {
                let mut rank_runner = self.clone();
                rank_runner.devices = vec![device];
                rank_runner.rank = rank;
                rank_runner.world_size = 1;
                rank_runner.group.clone_from(&groups[group].id.0);
                rank_runner.mapping.union_rank = index as u32;
                rank_runner.mapping.attention_ranks = attention;
                rank_runner.mapping.expert_parallel = expert_ranks;
                rank_runner.mapping.expert_rank = (index as u32).saturating_sub(attention);
                rank_runner.union = Some(union_ranks);
                Ok(rank_runner)
            })
            .collect()
    }
}

/// The number of the generation a start serves: its kernels on a device, none on the meta device.
/// A start is not an update: nothing is kept beside it.
pub(crate) const FIRST_GENERATION: u64 = 1;

/// What resolves the kernels a rank launches into modules loaded on its device.
pub(crate) type Resolve<'a> = dyn Fn(DeviceId, &Keys) -> Result<Resolved> + Sync + 'a;

/// What a rank's profiled keys resolve to: the modules their calls reached, loaded on the rank's
/// device, by key.
pub(crate) type Resolved = Vec<(compile::Key, Arc<ops::Image>)>;

/// The workers of the members of the node's expert union, in member order, once they are
/// spawned.
pub(super) type Members = Arc<OnceLock<Vec<Weak<Worker>>>>;

/// What the layout states of a sample a trajectory holds on a rank of a denoising group: the
/// whole video and audio latents on every rank, since a step gathers the velocity to every rank
/// of its sequence group before the solver's update.
pub(super) const WHOLE_SAMPLES: &str = "video and audio latents, whole on every rank";

/// What the ranks of a start load onto.
#[derive(Clone, Copy)]
pub(crate) enum Backing<'a> {
    /// The node's Storage Server, whose claim the daemon responded: each rank publishes its weights
    /// there, divides its GPU's quota and creates its cache's segments, and its tensor group
    /// forms its communicator. `kernels` resolves the rank's profiled keys into its serving
    /// generation.
    Serving {
        storage: &'a crate::memory::client::StorageLaunch,
        kernels: &'a Resolve<'a>,
        /// Whom the rank asks for room in its GPU's quota where its start lacks it: the epoch
        /// serving beside it, through the daemon (`crate::memory::room`).
        room: &'a Arc<dyn RoomAsk>,
    },
    /// Nothing outside this process: each rank's model is loaded from the shard headers alone
    /// ([`nn::MetaWeights`]), its runner and owners hold no device, its tensor group
    /// states its split with no communicator, and it serves generation [`FIRST_GENERATION`] of
    /// no kernel.
    Meta {
        /// The multiprocessors of the device a rank stands in for, which a member of an expert
        /// union shapes its exchange for and the exchange's key states: the driver's count of
        /// this host's device (`platform::DeviceId::multiprocessors`) for a start whose keys are
        /// those a serving start of the launch resolves, a stated count for a start of devices
        /// the host does not hold. It is asked only of a rank of an expert union.
        multiprocessors: fn(DeviceId) -> platform::Result<u32>,
    },
}

impl Backing<'_> {
    /// The multiprocessors of `device`, which a member of an expert union shapes its exchange
    /// for: the device's own count on a start that holds it, what a meta start states of the
    /// device the rank stands in for.
    ///
    /// # Errors
    ///
    /// The driver's or the statement's failure to state the count.
    fn multiprocessors(&self, device: DeviceId) -> Result<u32> {
        let count = match self {
            Self::Serving { .. } => device.multiprocessors(),
            Self::Meta { multiprocessors } => multiprocessors(device),
        };
        count.with_context(|| {
            format!(
                "reading the multiprocessors of device {}, which its expert exchange is compiled \
                 for",
                device.0
            )
        })
    }
}

/// One rank of this process: loaded to its division by [`load_ranks`], then opened over the
/// session's memory by [`open_ranks`], which is what its worker is spawned over.
pub(crate) struct LoadedRank {
    /// The rank's own model runner, whose one device is the rank's.
    pub(crate) model_runner: ModelRunner,
    /// The rank's Storage Server client, whose scope is the rank's; a meta start has none.
    pub(crate) client: Option<Arc<StorageClient>>,
    /// The store the rank's weights are retained in, which a second load publishes beside;
    /// `None` for a meta start.
    pub(crate) store: Option<Arc<WeightStore>>,
    /// The weights its load reached, in order, each with whether the model writes it after the
    /// load: what an expert redistribution pairs against. Empty for a meta start.
    pub(crate) weights: Vec<(WeightKey, bool)>,
    /// The device's graph and scratch pools, which the runners' graphs address, once the rank is
    /// opened; `None` for a meta start.
    pub(crate) pool: Option<Arc<Mutex<GraphPool>>>,
    /// The streams the rank's runners compute on, named `device` as the always-on counters
    /// record their device time (`crate::profiling::counters::Counters::start`); empty for a
    /// meta start. The copy streams are timed by events instead (`crate::profiling::copies`).
    pub(crate) streams: Vec<(&'static str, Stream)>,
    /// Every kernel the rank's profile run launches, which its generation resolves: the record a
    /// start resolves from and the meta start's statement of what the rank launches.
    #[expect(
        dead_code,
        reason = "a served start resolves the keys before the rank is built"
    )]
    pub(crate) keys: Keys,
    /// The generation the rank serves.
    pub(crate) kernels: Arc<Generation>,
    /// What the rank computes with.
    pub(crate) loaded: Loaded,
}

/// What a rank computes with, by the kind of model its deployment serves.
pub(crate) enum Loaded {
    /// A rank's unified step runner over its cache.
    Text(Box<TextRank>),
    /// A rank of a media deployment: its media runners over its media memory.
    Video(Box<VideoRank>),
}

/// A rank of a text deployment as its start holds it.
pub(crate) struct TextRank {
    /// The rank's partition of the model.
    pub(crate) model: Arc<crate::package::PackageModel>,
    /// The units of the rank's cache, the padding unit included: the division's count, which every
    /// rank of its host group agreed, in whole segments, numbering the region as if the epoch
    /// served the GPU alone; from the rank's opening on, the region's numbering as the session
    /// holds it, which an earlier epoch of the layout may have stated ([`open_ranks`]).
    pub(crate) units: u32,
    /// The units of `units` the rank's start creates segments for before its warm-up, which
    /// every rank of its host group agreed: the whole segments from the first that the GPU's
    /// quota held free at the division, beside the process measured before the warm-up. Once the
    /// rank is warm it gives back those its quota no longer holds beside its warm process; the
    /// rest of the numbering is created by a grow as an epoch the rank's succeeds gives its
    /// memory back.
    pub(crate) first: u32,
    /// Whether the rank replaces another process of its scope and epoch, as a lost rank's
    /// relaunch does, which every rank of its host group agreed: the GPU's quota held that
    /// process's reservations when the rank divided it (`memory::replaces`). Its start maps the
    /// segments its regions' tables state, the memory its predecessor left, and creates none past
    /// them, so it needs no storage its epoch does not hold already; once warm, it creates what
    /// its quota holds past them beside its warm process ([`open_ranks`]).
    pub(crate) replaces: bool,
    /// What the profile run states of the rank's runner, which its pools are sized by.
    pub(crate) peaks: Peaks,
    /// What the profile run states of the rank's vision runner (`RunnerId(1)`), on a rank that
    /// encodes images (`ModelRunner::encodes_images`); `None` on any other. It computes no paired
    /// forward, so it states no shadow region.
    pub(crate) vision: Option<Peaks>,
    /// What the rank's one profile pass found of each bucket of its runner, which the serving
    /// runner takes at the rank's opening instead of profiling again ([`open_ranks`]).
    pub(crate) profiles: Profiles,
    /// The same of the rank's vision runner, on a rank that encodes images.
    pub(crate) vision_profiles: Option<Profiles>,
    /// The communicator of the rank's worker group, over the group's one parallel axis (its
    /// tensor, pipeline or sequence ranks); `None` for a group of one and on the meta device.
    pub(crate) group: Option<Arc<ops::Group>>,
    /// The config of the rank's runner: the profiled runner's until the rank is opened, the
    /// serving runner's after.
    pub(crate) config: StepConfig,
    /// The rank's cache, its recurrent state's blocks included, which its runner reads and the
    /// weight binding operates: the profile run's owner, which holds no device, until the rank is
    /// opened over the session's memory.
    pub(crate) cache: Arc<Mutex<KvCacheMemory>>,
    /// The rank's serving runner, from its opening until its worker takes it ([`spawn`]).
    pub(crate) runner: Option<StepRunner>,
    /// The serving vision step runner of a rank that encodes images, from its opening until its
    /// worker takes it beside the causal step runner.
    pub(crate) vision_runner: Option<StepRunner>,
    /// The node's expert union this rank is a member of: the union's host group, the members'
    /// workers once [`spawn`] set them, the rank's place among them, and the multiprocessors of
    /// the rank's device its exchange is compiled for, as its start's backing stated them
    /// ([`Backing`]); `None` outside a union.
    pub(crate) union: Option<(Arc<HostGroup>, Members, usize, u32)>,
}

impl LoadedRank {
    /// What the weight binding holds of this rank once `worker` serves it
    /// ([`crate::process::binding::Rank`]): the owners of its device's storage, a stream of the
    /// device for the weight binding's own operations, and how it loads its model again; `None`
    /// for a rank of a meta start, which holds no device.
    ///
    /// # Errors
    ///
    /// When the device gives no stream.
    pub(crate) fn data_rank(
        &self,
        worker: &Arc<Worker>,
    ) -> Result<Option<crate::process::binding::Rank>> {
        let (Some(client), Some(store), Some(pool)) = (&self.client, &self.store, &self.pool)
        else {
            return Ok(None);
        };
        let device = self.device()?;
        let (cache, min_cache_units) = match &self.loaded {
            Loaded::Text(text) => {
                let min_units = {
                    let cache = service::lock(&text.cache);
                    let layout = cache.layout();
                    super::memory::fewest_units(layout)
                        .saturating_add(self.model_runner.slot_state_units(layout))
                };
                (Some(Arc::clone(&text.cache)), min_units)
            }
            Loaded::Video(_) => (None, 0),
        };

        let (_, fraction) = self.model_runner.fractions()?;
        Ok(Some(crate::process::binding::Rank {
            rank: self.model_runner.rank(),
            worker: Arc::downgrade(worker),
            device,
            fraction,
            client: Arc::clone(client),
            weights: Arc::clone(store),
            cache,
            min_cache_units,
            graphs: Arc::clone(pool),
            stream: Stream::new(device)
                .with_context(|| format!("creating device {}'s stream", device.0))?,
            // A communicator states no bytes NVML attributes to no process (`ops::Group`).
            unattributed: 0,
            model: Arc::new(RankModel::new(self.model_runner.clone())),
            serving: self.weights.clone(),
            encodes: self.encodes(),
        }))
    }

    /// The bytes this media rank's share of its GPU leaves for its request slots once its weights
    /// are mapped (`ModelRunner::media_left`); `None` for a rank backed by nothing.
    pub(crate) fn media_left(&self) -> Result<Option<u64>> {
        let Some(client) = &self.client else {
            return Ok(None);
        };
        let video = self.video()?;
        let tables = self.store.as_deref().map_or(0, WeightStore::table_bytes);
        self.model_runner
            .media_left(client, self.device()?, &video.peaks, video.buffers, tables)
            .map(Some)
    }

    /// Whether the rank computes encoder outputs: it serves an image or text encoding whose
    /// outputs the encoder identity of its group keys (`Capacity::encoder_identity`).
    pub(crate) fn encodes(&self) -> bool {
        match &self.loaded {
            Loaded::Text(text) => {
                let serves = |function: &str| {
                    let images = function == "encode_image" && text.vision.is_some();
                    images || text.config.functions.iter().any(|f| f == function)
                };
                ["encode", "encode_image", "encode_latent"]
                    .into_iter()
                    .any(serves)
            }
            Loaded::Video(video) => [Phase::TextEncode, Phase::VisionEncode, Phase::LatentEncode]
                .into_iter()
                .any(|phase| video.capacity.serves_phase(phase)),
        }
    }

    /// The rank's one device.
    pub(super) fn device(&self) -> Result<DeviceId> {
        self.model_runner
            .device()
            .context("this rank serves no device")
    }

    /// The rank of a text deployment this rank is.
    pub(crate) fn text(&self) -> Result<&TextRank> {
        match &self.loaded {
            Loaded::Text(text) => Ok(text.as_ref()),
            Loaded::Video(_) => bail!("rank {} is a media rank", self.model_runner.rank()),
        }
    }

    /// The rank of a media deployment this rank is.
    pub(crate) fn video(&self) -> Result<&VideoRank> {
        match &self.loaded {
            Loaded::Video(video) => Ok(video.as_ref()),
            Loaded::Text(_) => bail!("rank {} is a text rank", self.model_runner.rank()),
        }
    }
}

/// Where the ranks of a process's worker group form their host group.
pub(crate) enum Meeting {
    /// This process holds every rank: they are connected within the process.
    Local,
    /// The group has ranks on other hosts: its members meet at the rendezvous, which the process
    /// that holds rank 0 serves on the socket its daemon reserved.
    World(Rendezvous),
}

/// Loads every rank of this process to its division, each on a thread of its own, onto
/// `backing` (steps 1-15).
///
/// The ranks agree their cache's units and exchange their communicators' ids over one host group,
/// whose collectives every member must reach, so they run side by side rather than one after
/// another; the weights of four ranks then also load at once. The group is formed within the
/// process when this process holds all its members, and at the group's rendezvous
/// ([`Meeting::World`]) when other hosts hold some, each rank a member under its rank number in the
/// deployment (a media process's ranks need not be consecutive: a host may hold ranks of several
/// groups). The members of an expert union, which lives on one node's devices, form a host group of
/// their own within the process for the union's own collectives.
///
/// The request slots of a media deployment's groups are agreed over the same host group once
/// every rank is loaded ([`fit_media_slots`]).
///
/// # Errors
///
/// The first rank's failure, or a meeting the process's ranks do not fit.
pub(crate) fn load_ranks(
    model_runners: Vec<ModelRunner>,
    backing: Backing<'_>,
    launch: &EngineArgs,
    meeting: Meeting,
) -> Result<Vec<LoadedRank>> {
    let count = model_runners.len();
    // Each rank's member of the host group: by its index in this process when the process holds
    // every member, and by its rank number in the deployment when other hosts hold some.
    let mut hosts: Vec<Option<HostGroup>> = match meeting {
        Meeting::Local => HostGroup::local(count)
            .context("connecting this process's ranks")?
            .into_iter()
            .map(Some)
            .collect(),
        Meeting::World(rendezvous) => {
            let members = launch.world_size as usize;
            let held: Vec<usize> = model_runners
                .iter()
                .map(|model_runner| model_runner.rank() as usize)
                .collect();
            HostGroup::world(rendezvous, &held, members)
                .context("joining the deployment's ranks at their rendezvous")?
                .into_iter()
                .map(Some)
                .collect()
        }
    };
    // The expert union's members, by their place in the union: every member is a rank of this
    // process.
    let mut unions: Vec<Option<HostGroup>> =
        match model_runners.first().and_then(ModelRunner::union) {
            Some((members, _)) => HostGroup::local(members as usize)
                .context("connecting this node's expert union")?
                .into_iter()
                .map(Some)
                .collect(),
            None => Vec::new(),
        };
    // One join target list for the union, which `spawn` fills with its members' workers.
    let targets: Members = Arc::default();
    let meetings = meetings(&model_runners)?;
    let barriers = step_barriers(&model_runners)?;
    // When all local ranks belong to one symmetric tensor-parallel text group (no pipeline split
    // and no expert union), every rank has identical model, cache layout, buckets, and kernel
    // keys. Profile once on rank 0 with bounded parallelism instead of duplicating 4x identical
    // profile passes across all ranks.
    let symmetric_tp = count > 1
        && model_runners.iter().all(|r| {
            !r.is_video()
                && r.union().is_none()
                && r.pipeline_stages() == 1
                && r.group() == model_runners[0].group()
                && r.world_size() == model_runners[0].world_size()
                && r.slots() == model_runners[0].slots()
                && r.experts() == model_runners[0].experts()
        });
    let shared_profile = symmetric_tp.then(|| Arc::new(ProfileShare::new()));
    let room_batcher = match backing {
        Backing::Serving { room, .. }
            if count > 1 && !model_runners.iter().any(ModelRunner::is_video) =>
        {
            Some(Arc::new(RoomBatcher::new(count, Arc::clone(room))))
        }
        _ => None,
    };

    // Each rank's profile pass runs over instances of its runner, the process's host threads
    // shared among its ranks when profiling independently, or bounded on rank 0 when shared.
    let profilers = match model_runners.first() {
        Some(first) if symmetric_tp => first.host_threads()?.get().min(24).max(1),
        Some(first) => (first.host_threads()?.get() / count.max(1)).max(1),
        None => 1,
    };

    let mut ranks = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(count);
        for (index, ((model_runner, meets), step_barrier)) in model_runners
            .into_iter()
            .zip(meetings)
            .zip(barriers)
            .enumerate()
        {
            let host = hosts[index]
                .take()
                .context("a rank of this process has no member of the host group")?;
            let union = match model_runner.union() {
                Some((_, place)) => {
                    let group = unions
                        .get_mut(place as usize)
                        .and_then(Option::take)
                        .with_context(|| {
                            format!(
                                "two ranks of this process are place {place} of its expert union"
                            )
                        })?;
                    Some((group, Arc::clone(&targets)))
                }
                None => None,
            };
            let profile_role = match &shared_profile {
                Some(share) if index == 0 => ProfileRole::Lead(Arc::clone(share)),
                Some(share) => ProfileRole::Follower(Arc::clone(share)),
                None => ProfileRole::Solo,
            };
            let room_guard = room_batcher
                .as_ref()
                .map(|batcher| RoomGuard(Some(Arc::clone(batcher))));
            let handle = std::thread::Builder::new()
                .name(format!("rank-load-{index}"))
                .spawn_scoped(scope, move || {
                    load_rank(
                        model_runner,
                        host,
                        union,
                        (meets, step_barrier),
                        (backing, profilers, profile_role, room_guard),
                    )
                })
                .context("starting a rank's load")?;
            handles.push(handle);
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a rank's load panicked"))?
            })
            .collect::<Result<Vec<LoadedRank>>>()
    })?;

    if ranks.iter().any(|rank| rank.video().is_ok()) {
        let hosts: Vec<HostGroup> = ranks
            .iter_mut()
            .filter_map(|rank| match &mut rank.loaded {
                Loaded::Video(video) => video.host.take(),
                Loaded::Text(_) => None,
            })
            .collect();
        fit_media_slots(&mut ranks, LoadedRank::media_left, |fewest| {
            agree_slots(&hosts, fewest)
        })?;
    }
    Ok(ranks)
}

/// Agrees `fewest`, this process's request slots of each of the deployment's worker groups, with
/// every other process of the deployment, over `hosts`.
fn agree_slots(hosts: &[HostGroup], fewest: &[u32]) -> Result<Vec<u32>> {
    let values: Vec<i64> = fewest.iter().map(|slots| i64::from(*slots)).collect();
    let agreed = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(hosts.len());
        for (index, host) in hosts.iter().enumerate() {
            let values = &values;
            let handle = std::thread::Builder::new()
                .name(format!("rank-slots-{index}"))
                .spawn_scoped(scope, move || host.all_reduce_min(values))
                .context("starting a rank's agreement of request slots")?;
            handles.push(handle);
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("a rank's agreement of request slots panicked"))?
                    .context("agreeing the request slots of the media groups")
            })
            .collect::<Result<Vec<Vec<i64>>>>()
    })?;

    let agreed = agreed
        .into_iter()
        .next()
        .context("this process holds no member of the ranks' host group")?;
    agreed
        .into_iter()
        .map(|slots| u32::try_from(slots).context("a negative count of request slots was agreed"))
        .collect()
}

/// Profile output published by rank 0 of a symmetric local tensor-parallel group and adopted by
/// its peer ranks to avoid duplicating identical meta-profile work across every GPU.
#[derive(Clone)]
struct SharedProfile {
    multicast: bool,
    profiles: Profiles,
    vision_profiles: Option<Profiles>,
    keys: Keys,
    peaks: Peaks,
    vision: Option<Peaks>,
}

/// Synchronizes a single shared profile pass from rank 0 to peer ranks in a symmetric local TP
/// group.
struct ProfileShare {
    state: Mutex<Option<std::result::Result<SharedProfile, String>>>,
    ready: std::sync::Condvar,
}

impl ProfileShare {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
            ready: std::sync::Condvar::new(),
        }
    }

    fn publish(&self, outcome: std::result::Result<SharedProfile, String>) {
        let mut guard = service::lock(&self.state);
        if guard.is_none() {
            *guard = Some(outcome);
            self.ready.notify_all();
        }
    }

    fn wait(&self) -> Result<SharedProfile> {
        let mut guard = service::lock(&self.state);
        loop {
            if let Some(outcome) = guard.as_ref() {
                return outcome
                    .clone()
                    .map_err(|msg| anyhow::anyhow!("rank 0 profile failed: {msg}"));
            }
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Ensures follower ranks are always woken with an error if the lead rank exits early.
struct LeadGuard(Option<Arc<ProfileShare>>);

impl LeadGuard {
    fn complete(mut self, profile: SharedProfile) {
        if let Some(share) = self.0.take() {
            share.publish(Ok(profile));
        }
    }
}

impl Drop for LeadGuard {
    fn drop(&mut self) {
        if let Some(share) = self.0.take() {
            share.publish(Err(
                "rank 0 returned before publishing its profile".to_owned()
            ));
        }
    }
}

/// Role of a rank in symmetric TP profile sharing.
enum ProfileRole {
    Solo,
    Lead(Arc<ProfileShare>),
    Follower(Arc<ProfileShare>),
}

/// Coalesces per-rank division room requests across all local ranks into one batched
/// `RoomAsk::ask` RPC so the serving epoch executes one shrink instead of `N` serial shrinks.
struct RoomBatcher {
    expected: usize,
    room: Arc<dyn RoomAsk>,
    state: Mutex<RoomBatchState>,
    ready: std::sync::Condvar,
}

struct RoomBatchState {
    arrived: usize,
    wanted: Vec<([u8; 16], u64)>,
    outcome: Option<std::result::Result<(), String>>,
}

impl RoomBatcher {
    fn new(expected: usize, room: Arc<dyn RoomAsk>) -> Self {
        Self {
            expected,
            room,
            state: Mutex::new(RoomBatchState {
                arrived: 0,
                wanted: Vec::new(),
                outcome: None,
            }),
            ready: std::sync::Condvar::new(),
        }
    }

    fn submit(&self, need: Option<([u8; 16], u64)>) -> Result<()> {
        let to_ask = {
            let mut guard = service::lock(&self.state);
            if let Some(outcome) = guard.outcome.as_ref() {
                return outcome
                    .clone()
                    .map_err(|reason| anyhow::anyhow!("making room for the ranks: {reason}"));
            }
            if let Some(entry) = need {
                guard.wanted.push(entry);
            }
            guard.arrived += 1;
            if guard.arrived == self.expected {
                Some(std::mem::take(&mut guard.wanted))
            } else {
                None
            }
        };

        if let Some(devices) = to_ask {
            let outcome = if devices.is_empty() {
                Ok(())
            } else {
                self.room.ask(&devices)
            };
            let mut guard = service::lock(&self.state);
            guard.outcome = Some(outcome.clone());
            self.ready.notify_all();
            return outcome.map_err(|reason| {
                anyhow::anyhow!(
                    "the ranks' division requires room on {} GPU(s), and no room was made: \
                     {reason}",
                    devices.len()
                )
            });
        }

        let mut guard = service::lock(&self.state);
        loop {
            if let Some(outcome) = guard.outcome.as_ref() {
                return outcome
                    .clone()
                    .map_err(|reason| anyhow::anyhow!("making room for the ranks: {reason}"));
            }
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn abort(&self, reason: &str) {
        let mut guard = service::lock(&self.state);
        if guard.outcome.is_none() {
            guard.outcome = Some(Err(reason.to_owned()));
            self.ready.notify_all();
        }
    }
}

/// Ensures peer ranks waiting at [`RoomBatcher`] are woken if a rank returns early.
struct RoomGuard(Option<Arc<RoomBatcher>>);

impl RoomGuard {
    fn submit(mut self, need: Option<([u8; 16], u64)>) -> Result<()> {
        match self.0.take() {
            Some(batcher) => batcher.submit(need),
            None => Ok(()),
        }
    }
}

impl Drop for RoomGuard {
    fn drop(&mut self) {
        if let Some(batcher) = self.0.take() {
            batcher.abort("a peer rank exited before division room negotiation");
        }
    }
}

/// Loads one rank onto `backing` to its division over `host`, its member of the deployment's host
/// group, and in an expert union `union`, its member of the union's host group with the union's
/// join targets. `meets` holds the host meeting of each of the rank's collective groups that meets
/// ([`meetings`]). The rank's profile pass runs over `profilers` instances of its runner at once.
fn load_rank(
    model_runner: ModelRunner,
    host: HostGroup,
    union: Option<(HostGroup, Members)>,
    (meets, step_barrier): (Vec<Option<Meet>>, Option<Arc<ops::collective::StepBarrier>>),
    (backing, profilers, profile_role, mut room_guard): (
        Backing<'_>,
        usize,
        ProfileRole,
        Option<RoomGuard>,
    ),
) -> Result<LoadedRank> {
    let device = model_runner
        .device()
        .context("this rank serves no device")?;
    // The start's phases are logged with the time since the rank's load began.
    let began = std::time::Instant::now();
    let elapsed_ms = || began.elapsed().as_millis() as u64;

    // Step 1: the rank's Storage Server client, and the epoch's limit of its GPU: the shares of
    // every rank the deployment places on the GPU, which each of them states alike.
    let client = match backing {
        Backing::Serving { storage, .. } => {
            let client = StorageClient::connect_rank(
                storage,
                model_runner.group(),
                model_runner.rank(),
                model_runner.engine_id(),
            )
            .context("connecting to the Storage Server")?;
            let (_, fraction) = model_runner.fractions()?;
            client
                .state_quota(device, fraction)
                .context("stating this rank's quota of its device")?;
            Some(client)
        }
        Backing::Meta { .. } => None,
    };
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        "the rank's storage client is open"
    );

    if model_runner.is_video() {
        return load_video_rank(model_runner, device, client, host, meets, backing);
    }

    // Step 3 + 4 overlapped: open the worker group's communicator (primary context + NCCL +
    // multicast) concurrently with loading the rank's meta model from checkpoint headers.
    let meet = meets.into_iter().next().flatten();
    let experts = model_runner.experts();
    let (group, (planned, meta)) = std::thread::scope(|scope| -> Result<_> {
        let model_runner_ref = &model_runner;
        let experts_ref = &experts;
        let meta_thread = std::thread::Builder::new()
            .name(format!("rank-meta-{}", model_runner_ref.rank()))
            .spawn_scoped(scope, move || {
                let planned = MetaWeights::new();
                let meta = model_runner_ref
                    .load_text(&planned, experts_ref)
                    .context("loading the epoch's model from its checkpoint's headers")?;
                Ok::<_, anyhow::Error>((planned, meta))
            })
            .context("starting the rank's meta load")?;
        let group = match model_runner.parallel_groups()? {
            Some(collective) => group_over(
                &host,
                device,
                &collective,
                client.is_some(),
                meet,
                step_barrier,
            )
            .context("forming the worker group's communicator")?,
            None => None,
        };
        let loaded = meta_thread
            .join()
            .map_err(|_| anyhow::anyhow!("the rank's meta load panicked"))??;
        Ok((group, loaded))
    })?;
    let layout = Arc::new(model_runner.cache_layout(meta.as_ref())?);
    let least = fewest_units(&layout);
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        "the rank's communicator and meta model are ready"
    );
    let (meta_config, meta_cache) = meta_owners(&model_runner, meta.as_ref(), &layout)?;

    // A member of the expert union takes its place in the union and the multiprocessors its
    // exchange is compiled for, which the backing states of its device; the profile run's
    // member records the exchange's keys for them, and the opening's member is shaped alike.
    let union = match union {
        Some((group, targets)) => {
            let multiprocessors = backing.multiprocessors(device)?;
            let place = group.rank();
            Some((Arc::new(group), targets, place, multiprocessors))
        }
        None => None,
    };

    let has_multicast = group
        .as_ref()
        .is_some_and(|g| g.communicator().multicast().is_some());
    let images = model_runner.image_rows(meta.as_ref());

    // When a peer rank already ran the identical profile pass for this symmetric TP group with the
    // same multicast capability, adopt its result directly instead of duplicating the pass.
    let adopted = match &profile_role {
        ProfileRole::Follower(share) => {
            let shared = share.wait()?;
            (shared.multicast == has_multicast).then_some(shared)
        }
        ProfileRole::Lead(_) | ProfileRole::Solo => None,
    };
    let lead_guard = match profile_role {
        ProfileRole::Lead(share) => Some(LeadGuard(Some(share))),
        ProfileRole::Follower(_) | ProfileRole::Solo => None,
    };

    let (profiles, vision_profiles, keys, peaks, vision) = if let Some(shared) = adopted {
        let mut keys = shared.keys;
        keys.extend(meta.open_keys().iter().cloned());
        tracing::info!(
            rank = model_runner.rank(),
            elapsed_ms = elapsed_ms(),
            "the rank adopted its symmetric group's profile"
        );
        (
            shared.profiles,
            shared.vision_profiles,
            keys,
            shared.peaks,
            shared.vision,
        )
    } else {
        let meta_member = match &union {
            Some((group, targets, place, multiprocessors)) => model_runner.union_member(
                (device, *multiprocessors),
                meta.as_ref(),
                Arc::clone(group),
                join_hook(Arc::clone(targets), *place),
            )?,
            None => None,
        };
        let inputs = StepRunner::input_bytes(&meta_config, meta.as_ref())?;
        crate::modules::kernels::ensure_base();
        let unserved = Arc::new(crate::modules::kernels::generation(0));
        let mut profiled = model_runner.runner(
            Arc::clone(&meta),
            meta_config.clone(),
            Graphs::meta(Arc::clone(&unserved), inputs),
            None,
            &meta_cache,
            group.clone(),
            meta_member,
            &unserved,
        )?;

        // A rank that encodes images profiles its causal runner lent a feature buffer, whose
        // prefills place image rows, and its vision runner, over a media memory of no device: the
        // region numbers it states are none of a forward's concern.
        let class = encoder_class(&layout)?;
        let media = if model_runner.encodes_images(meta.as_ref())? {
            let slots = (0, model_runner.slots());
            let memory = Arc::new(BufferMemory::meta(
                model_runner.rank(),
                (1, 1),
                slots,
                0,
                &[],
            )?);
            profiled.set_features(Arc::clone(&memory), class)?;
            Some(memory)
        } else {
            None
        };
        // The instances beside the profiled runner, each over a meta model and owners of its own; a
        // member of an expert union profiles alone, its exchange recorded by its one member.
        let beside = match &union {
            Some(_) => Vec::new(),
            None => profile_instances(
                &model_runner,
                profilers.saturating_sub(1),
                (&layout, &experts),
                (&unserved, inputs),
                group.as_ref(),
                media.as_ref().map(|_| class),
            )?,
        };
        let profiles = profile(&profiled, beside)?;
        tracing::info!(
            rank = model_runner.rank(),
            elapsed_ms = elapsed_ms(),
            instances = profilers,
            "the rank's causal runner was profiled"
        );
        let mut keys = keys(&profiled)?;
        keys.extend(meta.open_keys().iter().cloned());
        let graphs = crate::runner::Forward::graphs(&profiled);
        keys.extend(ops::comparison::profile_difference(
            Arc::clone(&unserved),
            meta.packages(),
            &graphs.written_layouts(),
        ));
        let peaks = Peaks {
            graph: graphs.peak(),
            shadow: graphs.shadow_peak(StepRunner::cache_writes(&meta_config, &layout)),
            inputs: graphs.input_peak(),
        };
        drop(profiled);

        let (vision, vision_profiles) = match media {
            Some(memory) => {
                let inputs = vision::input_bytes(meta.as_ref(), images)?;
                let graphs = Graphs::meta(Arc::clone(&unserved), inputs);
                let model = Arc::clone(&meta);
                let threads = model_runner.host_threads()?;
                let runner = vision_runner(model, graphs, None, memory, (class, images), threads)?;
                let profiles = profile(&runner, Vec::new())?;
                let graphs = crate::runner::Forward::graphs(&runner);
                keys.extend(graphs.keys());
                keys.extend(ops::comparison::profile_difference(
                    Arc::clone(&unserved),
                    meta.packages(),
                    &graphs.written_layouts(),
                ));
                let peaks = Peaks {
                    graph: graphs.peak(),
                    shadow: 0,
                    inputs: graphs.input_peak(),
                };
                (Some(peaks), Some(profiles))
            }
            None => (None, None),
        };
        if let Some(guard) = lead_guard {
            guard.complete(SharedProfile {
                multicast: has_multicast,
                profiles: profiles.clone(),
                vision_profiles: vision_profiles.clone(),
                keys: keys.clone(),
                peaks,
                vision,
            });
        }
        (profiles, vision_profiles, keys, peaks, vision)
    };
    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        graph = peaks.graph,
        shadow = peaks.shadow,
        inputs = peaks.inputs,
        vision_graph = vision.map_or(0, |vision| vision.graph),
        vision_inputs = vision.map_or(0, |vision| vision.inputs),
        image_rows = images,
        "the rank's runners were profiled: the bytes of their regions, shadow regions and inputs"
    );

    let (storage, resolve, room) = match backing {
        Backing::Serving {
            storage,
            kernels,
            room,
        } => (storage, kernels, room),
        Backing::Meta { .. } => {
            // The meta device allocates nothing, so each unit is one allocation granularity of it: its cache
            // is the fewest units it serves with, each unit a segment.
            let units = crate::memory::pool::segments::segmented_units_above(
                least,
                layout.plane_bytes,
                layout.plane_bytes,
            );
            return Ok(LoadedRank {
                model_runner,
                client: None,
                store: None,
                weights: Vec::new(),
                pool: None,
                streams: Vec::new(),
                keys,
                kernels: Arc::new(crate::modules::kernels::generation(FIRST_GENERATION)),
                loaded: Loaded::Text(Box::new(TextRank {
                    model: meta,
                    units,
                    first: units,
                    replaces: false,
                    peaks,
                    vision,
                    profiles,
                    vision_profiles,
                    group,
                    config: meta_config,
                    cache: meta_cache,
                    runner: None,
                    vision_runner: None,
                    union,
                })),
            });
        }
    };
    let client = client.context("a served rank holds its Storage Server client")?;

    // Step 9: the generation the rank serves, every kernel it launches resolved.
    let modules = resolve(device, &keys).context("resolving the rank's kernels")?;
    let kernels =
        Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));

    // Step 10: the weights, retained at the Storage Server and mapped on the device. A start
    // beside a serving epoch asks it at once for the room of every weight the load adds, which a
    // meta load of the model states; a publication the GPU's quota still refuses asks for its
    // own room and is published again.
    let store =
        Arc::new(WeightStore::new(Arc::clone(&client), device)?.with_room(Arc::clone(room)));
    let available = {
        let (quota, _) = client.usage(device)?;
        let room = binding::Room::of(&quota, device.memory_info()?.free, client.epoch());
        room.quota.min(room.free)
    };
    let asked = store
        .ask_room(&planned.into_loads(), available)
        .context("making room for the epoch's weights")?;
    if asked > 0 {
        tracing::info!(
            rank = model_runner.rank(),
            device = %device,
            asked,
            available,
            "the serving epoch made room for the weights the rank's load adds"
        );
    }
    let model = if !meta.open_keys().is_empty() {
        let load_stream = Stream::new(device).context("creating weight-load stream")?;
        let load_ctx = ops::Context::new(
            device.0 as usize,
            load_stream.clone(),
            Arc::clone(&kernels),
            platform::DeviceRange::new(platform::DevicePtr::from_address(0), 0),
        );
        let _load_guard = load_ctx.enter();
        let loaded = model_runner
            .load_text(store.as_ref(), &experts)
            .context("loading the epoch's model")?;
        load_stream
            .synchronize()
            .context("synchronizing device weight initialization")?;
        loaded
    } else {
        model_runner
            .load_text(store.as_ref(), &experts)
            .context("loading the epoch's model")?
    };
    let weights = store.finish().context(
        "publishing the multiples of the allocation granularity of the epoch's packed weights",
    )?;

    // Steps 11-15: the division of the GPU's quota into the pools, the expert transport of a union
    // member as its package states it, the request slots and the cache's units; on a rank that
    // encodes images, also its vision runner's region, its region of encoder outputs and its
    // causal runner's feature buffer.
    let (graph, scratch) = {
        let meta = service::lock(&meta_cache);
        model_runner.pools(
            device,
            (&meta_config, meta.layout(), meta.width()),
            &runner_peaks(peaks, vision),
        )?
    };
    let mut regions = vec![("graph pool", graph), ("scratch pool", scratch)];
    if vision.is_some() {
        regions.push(("buffer pool", encoder_bytes(model.as_ref(), images)?));
        let features = StepRunner::image_bytes(&meta_config, model.as_ref())?;
        regions.push(("image features", features));
    }
    // Only a member of the expert union holds a transport.
    let transport = match &union {
        Some((.., multiprocessors)) => {
            model_runner.transport_bytes((device, *multiprocessors), model.as_ref(), &kernels)?
        }
        None => 0,
    };
    regions.push(("expert transport", transport));
    let tables = store.table_bytes();
    let need = model_runner.division_room_needed(
        &client,
        device,
        model.as_ref(),
        &layout,
        &regions,
        tables,
    )?;
    if let Some(guard) = room_guard.take() {
        guard.submit(need)?;
    } else if let Some((gpu, wanted)) = need {
        room.ask(&[(gpu, wanted)]).map_err(|reason| {
            anyhow::anyhow!(
                "the rank's division requires {wanted} bytes of room on its GPU, and no room was \
                 made: {reason}"
            )
        })?;
    }
    let (slots, (units, first)) = model_runner.divide(
        &client,
        device,
        &host,
        model.as_ref(),
        &layout,
        &regions,
        tables,
    )?;
    let replaces = replaces(&client, device, &host)?;

    // A rank whose share holds fewer slots than the deployment runs serves with those: the
    // storages its slots take are sized by them from here on. Its buckets and its pools are the
    // deployment's, which the slots do not change.
    let (model_runner, meta_config, meta_cache) = if slots == model_runner.slots() {
        (model_runner, meta_config, meta_cache)
    } else {
        let model_runner = model_runner.with_slots(slots);
        let (config, cache) = meta_owners(&model_runner, model.as_ref(), &layout)?;
        (model_runner, config, cache)
    };

    tracing::info!(
        rank = model_runner.rank(),
        elapsed_ms = elapsed_ms(),
        group = model_runner.group(),
        slots,
        units,
        first,
        replaces,
        storage = %storage.socket,
        "the rank loaded its model and divided its device's quota"
    );
    Ok(LoadedRank {
        model_runner,
        client: Some(client),
        store: Some(store),
        weights,
        pool: None,
        streams: Vec::new(),
        keys,
        kernels,
        loaded: Loaded::Text(Box::new(TextRank {
            model,
            units,
            first,
            replaces,
            peaks,
            vision,
            profiles,
            vision_profiles,
            group,
            config: meta_config,
            cache: meta_cache,
            runner: None,
            vision_runner: None,
            union,
        })),
    })
}

/// `count` instances of the profiled runner of `model_runner`'s rank beside the one the rank
/// profiles with ([`super::text::profile`]), each over a meta model of its own, loaded from the
/// checkpoint's headers as the rank's is, with `experts` in their order, its own meta owners of
/// a cache over `layout`, and graphs that hold no device serving `unserved` with `inputs` bytes
/// of input tensors; on a rank that encodes images (`features` states their class), each lent a
/// feature buffer of a media memory of its own. The instances load at once, each on a thread of
/// its own.
///
/// # Errors
///
/// What a load, an owner or a runner refuses, or a thread that cannot start or that panicked.
fn profile_instances(
    model_runner: &ModelRunner,
    count: usize,
    (layout, experts): (&Arc<CacheLayout>, &ExpertOrder),
    (unserved, inputs): (&Arc<Generation>, u64),
    group: Option<&Arc<ops::Group>>,
    features: Option<u8>,
) -> Result<Vec<StepRunner>> {
    let instance = || -> Result<StepRunner> {
        let model = model_runner
            .load_text(&nn::MetaWeights::new(), experts)
            .context("loading an instance of the epoch's model from its checkpoint's headers")?;
        let (config, cache) = meta_owners(model_runner, model.as_ref(), layout)?;
        let mut runner = model_runner.runner(
            model,
            config,
            Graphs::meta(Arc::clone(unserved), inputs),
            None,
            &cache,
            group.cloned(),
            None,
            unserved,
        )?;
        if let Some(class) = features {
            let slots = (0, model_runner.slots());
            let memory = BufferMemory::meta(model_runner.rank(), (1, 1), slots, 0, &[])?;
            runner.set_features(Arc::new(memory), class)?;
        }
        Ok(runner)
    };

    std::thread::scope(|scope| {
        let mut threads = Vec::with_capacity(count);
        for index in 0..count {
            let thread = std::thread::Builder::new()
                .name(format!("rank-instance-{}", index + 1))
                .spawn_scoped(scope, instance)
                .context("starting a thread of the rank's profile instances")?;
            threads.push(thread);
        }
        threads
            .into_iter()
            .map(|thread| {
                thread
                    .join()
                    .map_err(|_| anyhow::anyhow!("loading a profile instance panicked"))?
            })
            .collect()
    })
}

/// The meta owner of a text rank's cache over `layout`, at the fewest units the cache serves
/// with, and the config of its runner of `model` over it, as `model_runner` sizes them (steps
/// 6-7): what the rank's profile run computes over, and what its statement reads until its
/// opening.
///
/// # Errors
///
/// What the runner's config or the owner refuses.
fn meta_owners(
    model_runner: &ModelRunner,
    model: &crate::package::PackageModel,
    layout: &Arc<CacheLayout>,
) -> Result<(StepConfig, Arc<Mutex<KvCacheMemory>>)> {
    let least = fewest_units(layout);
    let config = model_runner.causal_config(model, layout, least)?;
    let cache = Arc::new(Mutex::new(KvCacheMemory::meta(model_runner.cache_config(
        Arc::clone(layout),
        least,
        None,
    ))?));
    Ok((config, cache))
}

/// The peaks of a text rank's runners, in the order of their ids: its causal runner's `peaks`,
/// then the `vision` runner's of a rank that encodes images.
pub(super) fn runner_peaks(peaks: Peaks, vision: Option<Peaks>) -> Vec<Peaks> {
    std::iter::once(peaks).chain(vision).collect()
}

/// The device bytes of the region of encoder outputs of a rank that encodes `model`'s images of
/// at most `rows` rows (`VisionRunner::region_units`), which its media memory takes from the
/// resident pool.
///
/// # Errors
///
/// A model without a vision tower, no rows, or a region of more units than a session numbers.
pub(super) fn encoder_bytes(model: &crate::package::PackageModel, rows: u32) -> Result<u64> {
    let units = vision::region_units(model, rows)?;
    Ok(BufferMemory::device_bytes(units, 0, 0, UNIT_BYTES))
}

/// Loads a rank of a media deployment onto `backing`, over `client` (`None` on the meta device).
fn load_video_rank(
    model_runner: ModelRunner,
    device: DeviceId,
    client: Option<Arc<StorageClient>>,
    host: HostGroup,
    meets: Vec<Option<Meet>>,
    backing: Backing<'_>,
) -> Result<LoadedRank> {
    let pipeline = model_runner.pipeline()?;
    let serves = |block: &str, phase: Phase| {
        pipeline
            .block(block)
            .is_some_and(|declared| declared.phases.contains(&phase))
    };
    let communicates = client.is_some();
    let mut tensor = None;
    let mut denoiser: DenoiserGroups = Default::default();
    let mut decoder = None;
    for (kind, formed) in model_runner.media_collectives()?.iter().enumerate() {
        let what = || {
            format!(
                "forming block {}'s group along {:?}",
                formed.block, formed.axis
            )
        };
        match formed.axis {
            Some(axis) => {
                let meet = meets.get(kind).cloned().flatten();
                let group = group_over(&host, device, &formed.collective, communicates, meet, None)
                    .with_context(what)?;
                if serves(&formed.block, Phase::Denoise) && group.is_some() {
                    denoiser[axis] = group;
                } else if serves(&formed.block, Phase::TextEncode)
                    && axis == crate::package::video_api::TENSOR_AXIS
                    && group.is_some()
                {
                    tensor = group;
                }
            }
            None => {
                let group = group_over(&host, device, &formed.collective, communicates, None, None)
                    .with_context(what)?;
                if serves(&formed.block, Phase::VideoDecode) && group.is_some() {
                    decoder = group;
                }
            }
        }
    }

    let meta = model_runner
        .load_profiled()
        .context("loading the epoch's pipeline from its checkpoint's headers")?;
    let open_keys = meta.open_keys().clone();
    let tasks = u32::try_from(model_runner.media_tasks()?).unwrap_or(u32::MAX);
    let (mut video, mut keys) = model_runner.profile_media(meta, (tensor, denoiser), tasks)?;
    keys.extend(open_keys.iter().cloned());
    video.host = Some(host);
    video.decoder = decoder;

    let (storage, resolve, room) = match backing {
        Backing::Serving {
            storage,
            kernels,
            room,
        } => (storage, kernels, room),
        Backing::Meta { .. } => {
            return Ok(LoadedRank {
                model_runner,
                client: None,
                store: None,
                weights: Vec::new(),
                pool: None,
                streams: Vec::new(),
                keys,
                kernels: Arc::new(crate::modules::kernels::generation(FIRST_GENERATION)),
                loaded: Loaded::Video(Box::new(video)),
            });
        }
    };
    let client = client.context("a served rank holds its Storage Server client")?;

    let modules = resolve(device, &keys).context("resolving the rank's kernels")?;
    let kernels =
        Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));
    video.granularity = granularity(device)?;

    let store =
        Arc::new(WeightStore::new(Arc::clone(&client), device)?.with_room(Arc::clone(room)));
    video.model = if !open_keys.is_empty() {
        let load_stream = Stream::new(device).context("creating weight-load stream")?;
        let load_ctx = ops::Context::new(
            device.0 as usize,
            load_stream.clone(),
            Arc::clone(&kernels),
            platform::DeviceRange::new(platform::DevicePtr::from_address(0), 0),
        );
        let _load_guard = load_ctx.enter();
        let loaded = model_runner
            .load_video(store.as_ref())
            .context("loading the epoch's pipeline")?;
        load_stream
            .synchronize()
            .context("synchronizing device weight initialization")?;
        loaded
    } else {
        model_runner
            .load_video(store.as_ref())
            .context("loading the epoch's pipeline")?
    };
    let weights = store.finish().context(
        "publishing the multiples of the allocation granularity of the epoch's packed weights",
    )?;

    tracing::info!(
        rank = model_runner.rank(),
        group = model_runner.group(),
        storage = %storage.socket,
        "the media rank loaded its pipeline"
    );
    Ok(LoadedRank {
        model_runner,
        client: Some(client),
        store: Some(store),
        weights,
        pool: None,
        streams: Vec::new(),
        keys,
        kernels,
        loaded: Loaded::Video(Box::new(video)),
    })
}

/// The hook through which union member `place` asks every other member to join its step: a
/// join batch to each one's worker, of the group that worker serves, once [`spawn`] set the
/// members' workers in `targets`.
pub(super) fn join_hook(targets: Members, place: usize) -> JoinHook {
    Arc::new(move |batch: Batch| {
        let members = targets.get().ok_or(crate::worker::Error::State(
            "the expert union's workers are not spawned",
        ))?;
        for (index, worker) in members.iter().enumerate() {
            if index == place {
                continue;
            }
            let worker = worker.upgrade().ok_or(crate::worker::Error::State(
                "a worker of the expert union is closed",
            ))?;
            let mut join = batch.clone();
            join.group = worker.group();
            worker.join(join)?;
        }
        Ok(())
    })
}

/// The group a runner's collectives of `collective` go through ([`communicator_over`]), absent
/// for a group of one and for a start that `communicates` none. One that does not communicate
/// states the split alone, which the runner's graphs take ([`Graphs::set_group`]).
///
/// `meet` is how the group's ranks in this process meet before each collective launch outside a
/// capture (`ops::Group::with_meet`, [`meetings`]); `None` for a group that does not meet.
pub(super) fn group_over(
    host: &HostGroup,
    device: DeviceId,
    collective: &Collective,
    communicates: bool,
    meet: Option<Meet>,
    step_barrier: Option<Arc<ops::collective::StepBarrier>>,
) -> Result<Option<Arc<ops::Group>>> {
    let communicator = communicator_over(host, device, collective, communicates)?;

    communicator
        .map(|communicator| {
            let mut group = ops::Group::new(communicator)?;
            if let Some(meet) = meet {
                group = group.with_meet(meet);
            }
            if let Some(barrier) = step_barrier {
                group = group.with_step_barrier(barrier);
            }
            Ok(Arc::new(group))
        })
        .transpose()
}

/// Per rank of `model_runners`: a lock-free per-step spin-barrier shared across local ranks of
/// each text tensor-parallel group (`local.len() > 1`), used right before `cuGraphLaunch` to
/// eliminate Layer-0 cross-rank launch stagger.
fn step_barriers(
    model_runners: &[ModelRunner],
) -> Result<Vec<Option<Arc<ops::collective::StepBarrier>>>> {
    let groups: Vec<Option<usize>> = model_runners
        .iter()
        .map(|mr| {
            Ok(mr
                .parallel_groups()?
                .and_then(|collective| collective.member.map(|(group, _)| group)))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut barriers: Vec<Option<Arc<ops::collective::StepBarrier>>> = vec![None; groups.len()];
    for (index, group) in groups.iter().enumerate() {
        if group.is_none() || barriers[index].is_some() {
            continue;
        }
        let local: Vec<usize> = (0..groups.len())
            .filter(|other| groups[*other] == *group)
            .collect();
        if local.len() <= 1 {
            continue;
        }
        let barrier = Arc::new(ops::collective::StepBarrier::new(local.len()));
        for member in local {
            barriers[member] = Some(Arc::clone(&barrier));
        }
    }
    Ok(barriers)
}

/// Per rank of `model_runners`, this process's, in their order: the host meeting of each of its
/// collective groups that meets, in the order of [`meeting_groups`], which the rank's group of
/// that kind takes (`ops::Group::with_meet`). A meeting is a barrier of the group's ranks in this
/// process, shared by them; a group with no other rank here meets no one (`None`).
///
/// A group meets when one of its ranks' threads can need the process while a peer's device
/// waits in an eager collective launch (`ops::collective`): a pipeline's stages, whose thread
/// issues a whole stage of layers before the handoff the next stage's device waits in, and the
/// ranks of a media rank's text encoder and denoiser, which warm up and prepare generations in
/// eager forwards whose kernels' first uses take a lock of the whole process.
///
/// # Errors
///
/// As [`meeting_groups`].
fn meetings(model_runners: &[ModelRunner]) -> Result<Vec<Vec<Option<Meet>>>> {
    let groups = model_runners
        .iter()
        .map(meeting_groups)
        .collect::<Result<Vec<_>>>()?;

    let mut meetings: Vec<Vec<Option<Meet>>> =
        groups.iter().map(|own| vec![None; own.len()]).collect();
    for (index, own) in groups.iter().enumerate() {
        for (kind, group) in own.iter().enumerate() {
            // A group whose meeting an earlier rank of it formed already, or of no kind here.
            if group.is_none() || meetings[index][kind].is_some() {
                continue;
            }
            let local: Vec<usize> = (0..groups.len())
                .filter(|other| groups[*other].get(kind) == Some(group))
                .collect();
            if local.len() <= 1 {
                continue;
            }

            let barrier = Arc::new(Barrier::new(local.len()));
            let meet: Meet = Arc::new(move || {
                barrier.wait();
                Ok(())
            });
            for member in local {
                meetings[member][kind] = Some(Arc::clone(&meet));
            }
        }
    }
    Ok(meetings)
}

/// The collective groups of `model_runner`'s rank that meet on the host ([`meetings`]), in the
/// order the rank forms them, each by its index among the deployment's groups of its kind:
///
/// - for a text rank, its worker group when it is a pipeline's (`ModelRunner::parallel_groups`),
///   whose stages are ranks of one process (`ModelRunner::placed`);
/// - for a media rank, its group of every kind the pipeline's blocks form along an axis of
///   their partitions, in the order of `ModelRunner::media_collectives`; a carry communicator
///   meets no one.
///
/// `None` for a kind the rank is in no group of, or whose group does not meet.
///
/// # Errors
///
/// A deployment whose groups the rank cannot place itself in.
fn meeting_groups(model_runner: &ModelRunner) -> Result<Vec<Option<usize>>> {
    if model_runner.is_video() {
        return Ok(model_runner
            .media_collectives()?
            .into_iter()
            .map(|formed| {
                formed
                    .axis
                    .and(formed.collective.member)
                    .map(|(group, _)| group)
            })
            .collect());
    }

    let pipeline = match model_runner.pipeline_stages() > 1 {
        true => model_runner.parallel_groups()?,
        false => None,
    };
    Ok(vec![pipeline.and_then(|collective| {
        collective.member.map(|(group, _)| group)
    })])
}

/// The communicator of the collective group of `collective` this rank is a member of, absent for
/// a group of one and for a start that `communicates` none.
///
/// A group that communicates forms its NCCL communicator: each group's first member draws the
/// group's id and the host group carries it, one broadcast per group of more than one member,
/// which every member of the host group takes part in, in the order the groups are stated;
/// `Communicator::init` then blocks until every member of the rank's own group joined.
fn communicator_over(
    host: &HostGroup,
    device: DeviceId,
    collective: &Collective,
    communicates: bool,
) -> Result<Option<platform::Communicator>> {
    let members = host.size();
    for group in &collective.groups {
        if group.len() > 1 && group.iter().any(|member| *member >= members) {
            bail!(
                "a parallel group of members {group:?} in a host group of {members}: a group's \
                 ranks are members of the host group"
            );
        }
    }
    let mine = collective.member.filter(|(index, _)| {
        collective
            .groups
            .get(*index)
            .is_some_and(|group| group.len() > 1)
    });
    if !communicates {
        return Ok(None);
    }

    let token = process_token();
    let mut processes = vec![0u8; members * token.len()];
    host.all_gather_fixed(&token, &mut processes)?;

    let mut own = None;
    for (index, group) in collective.groups.iter().enumerate() {
        let Some(&root) = group.first().filter(|_| group.len() > 1) else {
            continue;
        };
        let id = if host.rank() == root {
            Some(platform::UniqueId::new()?)
        } else {
            None
        };
        let bytes = host.broadcast_bytes(id.as_ref().map(|id| &id.0[..]), root)?;
        if mine.is_some_and(|(held, _)| held == index) {
            own = Some(platform::UniqueId(bytes.try_into().map_err(
                |bytes: Vec<u8>| {
                    anyhow::anyhow!("a communicator's id is 128 bytes, not {}", bytes.len())
                },
            )?));
        }
    }
    let (Some((index, rank)), Some(id)) = (mine, own) else {
        return Ok(None);
    };
    let group = &collective.groups[index];
    let all_local = group
        .iter()
        .all(|&m| &processes[m * token.len()..(m + 1) * token.len()] == token.as_slice());
    let size = group.len();
    let size = i32::try_from(size).context("a group wider than NCCL addresses")?;
    let member = i32::try_from(rank).context("a rank past what NCCL addresses")?;
    let communicator = if all_local {
        platform::Communicator::init_local(device, size, member, &id)
    } else {
        platform::Communicator::init(device, size, member, &id)
    }
    .context("joining a communicator")?;
    let timing = communicator.init_timing();
    tracing::info!(
        device = device.0,
        rank = member,
        size,
        all_local,
        multicast = communicator.multicast().is_some(),
        primary_ctx_ms = timing.primary_ctx_ms,
        nccl_init_ms = timing.nccl_init_ms,
        multicast_ms = timing.multicast_ms,
        "communicator initialized"
    );
    Ok(Some(communicator))
}

/// Process-unique 16-byte identity used to detect whether every member of a
/// collective group resides in this process (enabling intra-process NVSwitch
/// multicast acceleration without risking cross-process rendezvous stalls).
fn process_token() -> [u8; 16] {
    static TOKEN: std::sync::OnceLock<[u8; 16]> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;
        let state = RandomState::new();
        let lo = state.hash_one((std::process::id(), 0u64)).to_le_bytes();
        let hi = state.hash_one((std::process::id(), 1u64)).to_le_bytes();
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo);
        out[8..].copy_from_slice(&hi);
        out
    })
}

/// The rank of `ranks` that sizes a media deployment's products and trajectories, the first that
/// denoises, with its model runner.
pub(super) fn sizing(ranks: &[LoadedRank]) -> Result<(&ModelRunner, &VideoRank)> {
    ranks
        .iter()
        .find_map(|rank| match &rank.loaded {
            Loaded::Video(video) if video.trajectory.is_some() => {
                Some((&rank.model_runner, &**video))
            }
            _ => None,
        })
        .context(
            "no rank of this process denoises, and a media deployment's products and \
             trajectories are sized by the group that does",
        )
}

/// The bytes of the largest block of product kind `kind` that the denoising rank `sizing` states.
pub(super) fn largest_block(sizing: &VideoRank, kind: usize) -> u64 {
    sizing
        .capacity
        .media_bytes
        .iter()
        .filter_map(|(_, _, bytes)| bytes.get(kind).copied())
        .max()
        .unwrap_or(0)
}

/// The product buffer units one request's blocks of each kind of `pipeline` take.
pub(super) fn request_units(pipeline: &uniserve::video::Pipeline, sizing: &VideoRank) -> Vec<u64> {
    pipeline
        .products
        .iter()
        .enumerate()
        .map(|(kind, spec)| {
            let blocks = match spec.extent {
                uniserve::video::Extent::Unit => u64::from(sizing.units),
                uniserve::video::Extent::Request => 1,
            };
            largest_block(sizing, kind).div_ceil(UNIT_BYTES).max(1) * blocks
        })
        .collect()
}

/// The units of a rank's product buffer that one request slot's part takes.
pub(super) fn slot_units(request_units: &[u64], held: &[usize], granularity: u64) -> u64 {
    let request: u64 = held.iter().map(|kind| request_units[*kind]).sum();
    match request {
        0 => 0,
        request => BufferMemory::slot_units(request, granularity),
    }
}

/// Decides the request slots of every media group of the deployment of `ranks`.
pub(super) fn fit_media_slots(
    ranks: &mut [LoadedRank],
    left: impl Fn(&LoadedRank) -> Result<Option<u64>>,
    agree: impl FnOnce(&[u32]) -> Result<Vec<u32>>,
) -> Result<()> {
    let Some(first) = ranks.first() else {
        return Ok(());
    };
    let config = first.model_runner.engine_config().clone();
    let stated = u32::try_from(config.max_running_requests.get())
        .context("more request slots than the protocol addresses")?;
    let groups = &config.parallel.worker_groups;
    let (sizer, sized) = sizing(ranks)?;
    let pipeline = sizer.pipeline()?;
    let request_units = request_units(pipeline, sized);
    let places = product_ranks(pipeline, groups, config.parallel.data_parallel_size.get())?;

    let indices = ranks
        .iter()
        .map(|rank| {
            let runner = &rank.model_runner;
            groups
                .iter()
                .position(|group| group.id.0 == runner.group())
                .with_context(|| {
                    format!("the deployment states no worker group {}", runner.group())
                })
        })
        .collect::<Result<Vec<usize>>>()?;

    for (rank, &index) in ranks.iter_mut().zip(&indices) {
        let position = rank.model_runner.position()?;
        let Loaded::Video(video) = &mut rank.loaded else {
            bail!("rank {} is a text rank", rank.model_runner.rank());
        };
        let held = held_kinds(&places, (index, position));
        video.slot_units = slot_units(&request_units, &held, video.granularity);
    }

    let mut fewest = vec![stated; groups.len()];
    for (rank, &index) in ranks.iter().zip(&indices) {
        let Some(left) = left(rank)? else {
            continue;
        };
        let video = rank.video()?;
        let runner = &rank.model_runner;
        let storage = |slots: u32| -> Result<u64> {
            Ok(BufferMemory::device_bytes(
                video.product_units(slots)?,
                slots,
                video.row,
                video.granularity,
            ))
        };
        let slots = division::request_slots(stated, left, storage)
            .with_context(|| format!("sizing the request slots of rank {}", runner.rank()))?;
        tracing::info!(
            rank = runner.rank(),
            left,
            buffers = video.buffers,
            slot = storage(1)?,
            slots,
            "the media rank's share holds its request slots"
        );
        fewest[index] = fewest[index].min(slots);
    }

    let count = groups.len();
    let agreed = agree(&fewest)?;
    if agreed.len() != count {
        bail!(
            "the ranks agreed the request slots of {} worker groups, and the deployment states \
             {count}",
            agreed.len()
        );
    }
    for (rank, index) in ranks.iter_mut().zip(indices) {
        let slots = agreed[index];
        if slots != rank.model_runner.slots() {
            reslot(rank, slots)?;
        }
        let Loaded::Video(video) = &mut rank.loaded else {
            bail!("rank {} is a text rank", rank.model_runner.rank());
        };
        video.group_slots.clone_from(&agreed);
    }
    Ok(())
}

/// Makes media rank `rank` hold `slots` request slots.
pub(super) fn reslot(rank: &mut LoadedRank, slots: u32) -> Result<()> {
    let Loaded::Video(video) = &mut rank.loaded else {
        bail!("rank {} is a text rank", rank.model_runner.rank());
    };
    video.hold(slots);
    rank.model_runner = rank.model_runner.with_slots(slots);

    tracing::info!(
        rank = rank.model_runner.rank(),
        group = rank.model_runner.group(),
        slots,
        "the media rank holds fewer request slots than the deployment runs"
    );
    Ok(())
}
