//! Rank loading, collective setup, and `ModelRunner` construction.

use std::collections::BTreeMap;
use std::sync::{Arc, Barrier, Mutex, OnceLock, Weak};

use anyhow::{Context as _, Result, bail};
use nn::WeightKey;
use nn::family::{Family, Model};
use ops::Generation;
use ops::collective::Meet;
use platform::{DeviceId, Stream};
use proto::config::{DEFAULT_BLOCK, EngineArgs, HostBlock, Partition, WorkerGroupConfig};
use strum::IntoEnumIterator as _;
use uniserve::video::Pipeline;

use super::memory::{Peaks, fewest_units, granularity, replaces};
use super::model::{Collective, Mapping, ModelRunner, graph_buckets, placed_ranks};
use super::text::{Keys, encoder_class, keys, profile, vision_runner};
use super::video::{DenoiserGroups, VideoRank, held_kinds, product_ranks};
use crate::batch::{Batch, Phase};
use crate::memory::buffers::{BufferMemory, UNIT_BYTES};
use crate::memory::cache::{CacheLayout, KvCacheMemory};
use crate::memory::client::StorageClient;
use crate::memory::division;
use crate::memory::graph_pool::GraphPool;
use crate::memory::reload::MetaWeights;
use crate::memory::room::RoomAsk;
use crate::memory::weights::WeightStore;
use crate::parallel::{HostGroup, Rendezvous};
use crate::process::binding;
use crate::runner::causal_lm::experts::JoinHook;
use crate::runner::causal_lm::{CausalLmConfig, CausalLmRunner};
use crate::runner::graphs::Graphs;
use crate::runner::model::TextModel;
use crate::runner::vision::VisionRunner;
use crate::worker::Worker;

/// Checks the blocks every media group of `groups` places against their owners' declarations,
/// since the owner of a block states the forms it admits: each block is the whole model, a host
/// block or a block the pipeline declares, and the ranks and distribution the deployment gives it
/// satisfy that block's partition.
///
/// # Errors
///
/// A block the pipeline and the host blocks do not declare, or one whose form its owner refuses.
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
                            .chain(HostBlock::iter().map(|host| -> &str { host.name() }))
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
    ///
    /// A video rank's family carries the deployment module that opened the checkpoint, so a change
    /// of `target.package` resolves the checkpoint's family against the next module.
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
        let loaded = match model_runner.family.model {
            Model::Text => model_runner
                .load_text(weights, &target.experts)
                .map(crate::runner::model::Model::Text),
            Model::Video(_) => model_runner
                .load_video(weights)
                .map(crate::runner::model::Model::Video),
        };
        loaded.map_err(|error| format!("{error:#}"))
    }

    fn expert_layers(&self) -> BTreeMap<String, u32> {
        self.model_runner.expert_layers()
    }
}

impl ModelRunner {
    /// The epoch `launch` builds, with this node's arguments resolved against it.
    ///
    /// The devices are the node's, not the epoch's: the daemon
    /// starts every rank of a node with the ordinals that rank serves, and a main process that
    /// guessed its devices from the epoch's parallelism would capture graphs on another rank's
    /// device.
    pub(crate) fn of(launch: &EngineArgs, family: Family) -> Result<Self> {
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
            family,
            launch: Arc::new(launch.clone()),
            devices,
            slots: rows_bound,
            buckets,
            rank: launch.rank,
            group: launch.group.clone(),
            world_size: launch.world_size as usize,
            mapping,
            union: None,
            pipeline: None,
            condition_rows: None,
        };

        // A media checkpoint's pipeline, read once from its family: what every rank of it serves
        // a part of, and what every block the deployment places must be a part of, of a form the
        // block's owner admits.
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
    ///
    /// Each rank is a rank of the deployment's worker group that places it, or a member of the
    /// node's expert union when the deployment's schedulers or dedicated expert workers share
    /// their experts in one ([`proto::config::EngineConfig::expert_union`]). Expert parallelism
    /// outside a union shards each group's experts over its tensor-parallel ranks
    /// ([`Self::text_placement`]).
    pub(crate) fn ranks(&self) -> Result<Vec<Self>> {
        let text = matches!(self.family.model, Model::Text);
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
        // Each rank is a rank of the deployment's worker group that places it: its prefill or
        // decode group, a data-parallel replica, or the one group of a parallel deployment. A
        // group's ranks split one model over the group's devices along one axis: every layer's
        // heads (tensor), the decoder stack's layers (pipeline) or every layer's rows (Ulysses
        // sequence); each loads its part of the model on its own device and joins the group's
        // collectives, and every batch of the group is passed to all of them
        // (`crate::executor::Route`), those of another host's process through its peer link.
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
        // A media deployment's ranks are every rank of its worker groups, each on the device
        // that places it, which may hold ranks of several groups.
        if !text {
            return self.media_ranks();
        }
        // The schedulers of an expert-parallel deployment each hold one rank: its own cache and
        // attention, its share of the experts, and a member of the union that runs their steps. A
        // deployment of dedicated expert ranks puts its attention ranks first in the union.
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
                // Each scheduler of the union drives its rank's own group.
                rank_runner.group.clone_from(&groups[group].id.0);
                // An attention rank holds the first rank's window and computes nothing with
                // it; `DispatchViews::source_only` keeps it out of its forward.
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
/// A start is not an update (`specs/updates.md` §2): nothing is kept beside it.
pub(crate) const FIRST_GENERATION: u64 = 1;

/// What resolves the kernels a rank launches into modules loaded on its device: the modules
/// every call of a launch table names, compiled through the compile cache. A rank's start
/// resolves the kernels its profile run names into the generation it serves (step 9), and once
/// the session numbered its cache the kernels its cache and recurrent state launch over that
/// numbering that the generation lacks, into the same generation ([`open_ranks`]).
pub(crate) type Resolve<'a> = dyn Fn(DeviceId, &Keys) -> Result<Resolved> + Sync + 'a;

/// What a rank's profiled keys resolve to: the modules their calls reached, loaded on the rank's
/// device, by key.
pub(crate) type Resolved = Vec<(compile::Key, Arc<ops::Image>)>;

/// The workers of the members of the node's expert union, in member order, once they are
/// spawned: what each member's join hook submits join batches to. Weak, because each member's
/// runner holds its hook and its worker holds its runner: the epoch's close owns the workers.
pub(super) type Members = Arc<OnceLock<Vec<Weak<Worker>>>>;

/// What the layout states of a sample a trajectory holds on a rank of a denoising group: the
/// whole video and audio latents on every rank, since a step gathers the velocity to every rank
/// of its sequence group before the solver's update. Two ranks of one statement lay every
/// trajectory out alike (`crate::memory::latent::host::share`).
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
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "a served start resolves the keys before the rank is built"
        )
    )]
    pub(crate) keys: Keys,
    /// The generation the rank serves.
    pub(crate) kernels: Arc<Generation>,
    /// What the rank computes with.
    pub(crate) loaded: Loaded,
}

/// What a rank computes with, by the kind of model its deployment serves.
pub(crate) enum Loaded {
    /// A rank of a text deployment: its causal runner over its cache.
    Text(Box<TextRank>),
    /// A rank of a media deployment: its media runners over its media memory.
    Video(Box<VideoRank>),
}

/// A rank of a text deployment as its start holds it.
pub(crate) struct TextRank {
    /// The rank's partition of the model.
    pub(crate) model: Arc<dyn TextModel>,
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
    /// The communicator of the rank's worker group, over the group's one parallel axis (its
    /// tensor, pipeline or sequence ranks); `None` for a group of one and on the meta device.
    pub(crate) group: Option<Arc<ops::Group>>,
    /// The config of the rank's runner: the profiled runner's until the rank is opened, the
    /// serving runner's after.
    pub(crate) config: CausalLmConfig,
    /// The rank's cache, its recurrent state's blocks included, which its runner reads and the
    /// weight binding operates: the profile run's owner, which holds no device, until the rank is
    /// opened over the session's memory.
    pub(crate) cache: Arc<Mutex<KvCacheMemory>>,
    /// The rank's serving runner, from its opening until its worker takes it ([`spawn`]).
    pub(crate) runner: Option<CausalLmRunner>,
    /// The serving vision runner of a rank that encodes images, from its opening until its worker
    /// takes it beside the causal runner.
    pub(crate) vision_runner: Option<VisionRunner>,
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
        let cache = match &self.loaded {
            Loaded::Text(text) => Some(Arc::clone(&text.cache)),
            Loaded::Video(_) => None,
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
    /// are mapped (`ModelRunner::media_left`); `None` for a rank backed by nothing, which holds
    /// no share of a device.
    ///
    /// # Errors
    ///
    /// A text rank; the Storage Server's or the driver's refusal, or a pool the quota cannot
    /// hold.
    pub(crate) fn media_left(&self) -> Result<Option<u64>> {
        let Some(client) = &self.client else {
            return Ok(None);
        };
        let video = self.video()?;
        self.model_runner
            .media_left(client, self.device()?, &video.peaks, video.buffers)
            .map(Some)
    }

    /// Whether the rank computes encoder outputs: it serves a text encoding, a chat image's
    /// vision encoding or a condition latent's encoding, whose outputs the encoder identity of
    /// its group keys (`Capacity::encoder_identity`). A text rank encodes chat images when it
    /// holds a vision runner.
    pub(crate) fn encodes(&self) -> bool {
        let serves = |phase: Phase| match &self.loaded {
            Loaded::Text(text) => {
                let images = phase == Phase::VisionEncode && text.vision.is_some();
                images || text.config.phases.contains(&phase)
            }
            Loaded::Video(video) => video.capacity.serves(phase),
        };
        [Phase::TextEncode, Phase::VisionEncode, Phase::LatentEncode]
            .into_iter()
            .any(serves)
    }

    /// The rank's one device.
    pub(super) fn device(&self) -> Result<DeviceId> {
        self.model_runner
            .device()
            .context("this rank serves no device")
    }

    /// The rank of a text deployment this rank is.
    ///
    /// # Errors
    ///
    /// A rank of a media deployment.
    pub(crate) fn text(&self) -> Result<&TextRank> {
        match &self.loaded {
            Loaded::Text(text) => Ok(text.as_ref()),
            Loaded::Video(_) => bail!("rank {} is a media rank", self.model_runner.rank()),
        }
    }

    /// The rank of a media deployment this rank is.
    ///
    /// # Errors
    ///
    /// A rank of a text deployment.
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

    let mut ranks = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(count);
        for (index, (model_runner, meets)) in model_runners.into_iter().zip(meetings).enumerate() {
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
            let handle = std::thread::Builder::new()
                .name(format!("rank-load-{index}"))
                .spawn_scoped(scope, move || {
                    load_rank(model_runner, host, union, meets, backing)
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

    // A media group's request slots are the fewest any of its ranks holds, on every host: this
    // process decides those of its own ranks once each is loaded, and the deployment's ranks agree
    // them over their host group, whose members the media ranks keep until then.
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
/// every other process of the deployment, over `hosts`, the members of the ranks' host group this
/// process holds: each takes part in one reduction, on a thread of its own as every member must
/// reach it together, and every member responds to the fewest of each group on every host.
///
/// # Errors
///
/// No member in this process, or a member lost or out of time.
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

    // Every member responds to the same reduction.
    let agreed = agreed
        .into_iter()
        .next()
        .context("this process holds no member of the ranks' host group")?;
    agreed
        .into_iter()
        .map(|slots| u32::try_from(slots).context("a negative count of request slots was agreed"))
        .collect()
}

/// Loads one rank onto `backing` to its division over `host`, its member of the deployment's host
/// group, and in an expert union `union`, its member of the union's host group with the union's
/// join targets: it runs steps 1-15 of the rank's start (module documentation); a rank of a media
/// deployment runs [`load_video_rank`]. `meets` holds the host meeting of each of the rank's
/// collective groups that meets ([`meetings`]).
fn load_rank(
    model_runner: ModelRunner,
    host: HostGroup,
    union: Option<(HostGroup, Members)>,
    meets: Vec<Option<Meet>>,
    backing: Backing<'_>,
) -> Result<LoadedRank> {
    let device = model_runner
        .device()
        .context("this rank serves no device")?;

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

    // Step 2: the host group the division agrees over, and the expert union's, which the start
    // formed for every rank of the process.
    if model_runner.is_video() {
        return load_video_rank(model_runner, device, client, host, meets, backing);
    }

    // Step 3: the worker group's communicator, opened before any device measurement because
    // NCCL keeps device buffers. A text rank's parallel group is its worker group's ranks in their
    // parallel order, members of the host group among the deployment's groups.
    let meet = meets.into_iter().next().flatten();
    let group = match model_runner.parallel_groups()? {
        Some(collective) => group_over(&host, device, &collective, client.is_some(), meet)
            .context("forming the worker group's communicator")?,
        None => None,
    };

    // Steps 4-8: the meta load, the cache's layout, the meta owners and the profiled runner.
    let experts = model_runner.experts();
    let meta = model_runner
        .load_text(&nn::MetaWeights::new(), &experts)
        .context("loading the epoch's model from its checkpoint's headers")?;
    let layout = Arc::new(model_runner.cache_layout(meta.as_ref())?);
    let least = fewest_units(&layout);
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
    let meta_member = match &union {
        Some((group, targets, place, multiprocessors)) => model_runner.union_member(
            (device, *multiprocessors),
            meta.as_ref(),
            Arc::clone(group),
            join_hook(Arc::clone(targets), *place),
        )?,
        None => None,
    };
    let inputs = CausalLmRunner::input_bytes(&meta_config, meta.as_ref())?;
    crate::modules::kernels::ensure_base();
    let unserved = Arc::new(crate::modules::kernels::generation(0));
    let mut profiled = model_runner.runner(
        Arc::clone(&meta),
        meta_config.clone(),
        Graphs::meta(Arc::clone(&unserved), inputs),
        None,
        &meta_cache,
        None,
        meta_member,
        &unserved,
    )?;

    // A rank that encodes images profiles its causal runner lent a feature buffer, whose
    // prefills place image rows, and its vision runner, over a media memory of no device: the
    // region numbers it states are none of a forward's concern.
    let class = encoder_class(&layout)?;
    let images = model_runner.image_rows(meta.as_ref());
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
    profile(&profiled)?;
    let mut keys = keys(&profiled)?;
    let graphs = crate::runner::Forward::graphs(&profiled);
    let peaks = Peaks {
        graph: graphs.peak(),
        shadow: graphs.shadow_peak(CausalLmRunner::cache_writes(&meta_config, &layout)),
        inputs: graphs.input_peak(),
    };
    drop(profiled);

    let vision = match media {
        Some(memory) => {
            let inputs = VisionRunner::input_bytes(meta.as_ref(), images)?;
            let graphs = Graphs::meta(Arc::clone(&unserved), inputs);
            let model = Arc::clone(&meta);
            let threads = model_runner.host_threads()?;
            let runner = vision_runner(model, graphs, None, memory, (class, images), threads)?;
            let graphs = crate::runner::Forward::graphs(&runner);
            keys.extend(graphs.keys());
            Some(Peaks {
                graph: graphs.peak(),
                shadow: 0,
                inputs: graphs.input_peak(),
            })
        }
        None => None,
    };
    tracing::info!(
        rank = model_runner.rank(),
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
            let units = crate::memory::cache::segments::segmented_units_above(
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
    let planned = MetaWeights::new();
    model_runner
        .load_text(&planned, &experts)
        .context("stating the weights the epoch's model loads")?;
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
    let model = model_runner
        .load_text(store.as_ref(), &experts)
        .context("loading the epoch's model")?;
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
        let features = CausalLmRunner::image_bytes(&meta_config, model.as_ref())?;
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
    model_runner.ask_division_room(
        &client,
        device,
        model.as_ref(),
        &layout,
        &regions,
        room.as_ref(),
    )?;
    let (slots, (units, first)) =
        model_runner.divide(&client, device, &host, model.as_ref(), &layout, &regions)?;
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
            group,
            config: meta_config,
            cache: meta_cache,
            runner: None,
            vision_runner: None,
            union,
        })),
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
    model: &dyn TextModel,
    layout: &Arc<CacheLayout>,
) -> Result<(CausalLmConfig, Arc<Mutex<KvCacheMemory>>)> {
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
pub(super) fn encoder_bytes(model: &dyn TextModel, rows: u32) -> Result<u64> {
    let units = VisionRunner::region_units(model, rows)?;
    Ok(BufferMemory::device_bytes(units, 0, 0, UNIT_BYTES))
}

/// Loads a rank of a media deployment onto `backing` (steps 3-10), over `client`, its Storage
/// Server client (`None` on the meta device), on `device`:
///
/// - the text encoders' tensor groups, the denoisers' groups along each axis of their partition
///   and the communicators of the video decoders' ranks over the process's host group `host`,
///   each of a block's ranks (`ModelRunner::media_collectives`), the text encoder's and the
///   denoiser's meeting this process's ranks of each on the host over `meets` ([`meetings`]);
/// - the meta load of the stages its group places, beside those whose declarations size what it
///   computes (`ModelRunner::load_profiled`), and its runners' profile run
///   (`ModelRunner::profile_media`), which states their peaks, buffers and kernels, a slot's
///   row, the layouts its decoders bucket by and on a denoising rank the products' sizes;
/// - on a device, the generation its kernels resolve to and its weights, retained.
///
/// A media rank keeps no cache, so its division waits for its opening, where the session states
/// its product buffer: it only checks that the rank's regions fit. It keeps its member of `host`
/// until its group's request slots are agreed ([`fit_media_slots`]).
fn load_video_rank(
    model_runner: ModelRunner,
    device: DeviceId,
    client: Option<Arc<StorageClient>>,
    host: HostGroup,
    meets: Vec<Option<Meet>>,
    backing: Backing<'_>,
) -> Result<LoadedRank> {
    // Step 3: the parallel groups' communicators, opened before any device measurement because
    // NCCL keeps device buffers. Every rank forms every kind the pipeline's blocks declare, in
    // their order, and takes its own groups by the phases their blocks serve: the tensor axis of
    // the block that encodes prompts, every axis of the block that denoises, and the carries of
    // the block that decodes video.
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
                let group = group_over(&host, device, &formed.collective, communicates, meet)
                    .with_context(what)?;
                if serves(&formed.block, Phase::Denoise) && group.is_some() {
                    denoiser[axis] = group;
                } else if serves(&formed.block, Phase::TextEncode)
                    && axis == nn::family::TENSOR_AXIS
                    && group.is_some()
                {
                    tensor = group;
                }
            }
            None => {
                let group = group_over(&host, device, &formed.collective, communicates, None)
                    .with_context(what)?;
                if serves(&formed.block, Phase::VideoDecode) && group.is_some() {
                    decoder = group;
                }
            }
        }
    }

    // Steps 4-8: the meta load and the runners' profile run.
    let meta = model_runner
        .load_profiled()
        .context("loading the epoch's pipeline from its checkpoint's headers")?;
    let tasks = u32::try_from(model_runner.media_tasks()?).unwrap_or(u32::MAX);
    let (mut video, keys) = model_runner.profile_media(meta, (tensor, denoiser), tasks)?;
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

    // Step 9: the generation the rank serves, every kernel it launches resolved.
    let modules = resolve(device, &keys).context("resolving the rank's kernels")?;
    let kernels =
        Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));
    video.granularity = granularity(device)?;

    // Step 10: the weights, retained at the Storage Server and mapped on the device.
    let store =
        Arc::new(WeightStore::new(Arc::clone(&client), device)?.with_room(Arc::clone(room)));
    video.model = model_runner
        .load_video(store.as_ref())
        .context("loading the epoch's pipeline")?;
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
) -> Result<Option<Arc<ops::Group>>> {
    let communicator = communicator_over(host, device, collective, communicates)?;

    communicator
        .map(|communicator| {
            let group = ops::Group::new(communicator)?;
            Ok(Arc::new(match meet {
                Some(meet) => group.with_meet(meet),
                None => group,
            }))
        })
        .transpose()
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
///
/// # Errors
///
/// No rank of `ranks` denoises.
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

/// The bytes of the largest block of product kind `kind` (an index into the pipeline's
/// products) that the denoising rank `sizing` states.
pub(super) fn largest_block(sizing: &VideoRank, kind: usize) -> u64 {
    sizing
        .capacity
        .media_bytes
        .iter()
        .filter_map(|(_, _, bytes)| bytes.get(kind).copied())
        .max()
        .unwrap_or(0)
}

/// The product buffer units one request's blocks of each kind of `pipeline` take, in the order
/// of its products, at the sizes the denoising rank `sizing` states: a block at the largest size,
/// as many blocks as the request declares (one per unit of the longest timeline for a product of
/// units, `uniserve::video::Extent::Unit`).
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

/// The units of a rank's product buffer that one request slot's part takes, for a rank that
/// holds the blocks of the product kinds `held` ([`held_kinds`], indices into the pipeline's
/// products): the units one request's blocks take of each
/// ([`request_units`], `request_units` in that order), in multiples of the allocation granularity `granularity`
/// bytes (`BufferMemory::slot_units`); 0 for a rank that holds no kind.
pub(super) fn slot_units(request_units: &[u64], held: &[usize], granularity: u64) -> u64 {
    let request: u64 = held.iter().map(|kind| request_units[*kind]).sum();
    match request {
        0 => 0,
        request => BufferMemory::slot_units(request, granularity),
    }
}

/// Decides the request slots of every media group of the deployment of `ranks`, this process's
/// ranks of it loaded to their division (`specs/engine-worker-port.md` §1, `request_slots`): the
/// deployment's `max_running_requests`, or the fewest any rank of the group holds when fewer
/// fit. `left(rank)` is the bytes the rank's share of its GPU leaves once its weights, its graph
/// and scratch pools and its runners' buffers are taken out
/// (`ModelRunner::media_left`), `None` for a rank backed by nothing, which holds the stated
/// slots. A rank's slot holds what one request holds on it: its trajectory row
/// (`DenoiserRunner::row_bytes`) on a denoising rank, and on any rank the blocks one request
/// takes of each product kind it backs or receives, at the largest sizes the denoising rank states
/// ([`request_units`]), in multiples of the allocation granularity of its device ([`slot_units`], which this states of
/// every rank): its media memory of that many slots (`BufferMemory::device_bytes`).
///
/// A rank whose group holds fewer slots than the deployment runs states them of its group and
/// sizes its host latent pages and its media memory by them; its buckets and its pools are the
/// deployment's, which the slots do not change. These are the slots the rank warms up with: once
/// warm it keeps those whose storages fit beside its process ([`keep_warm_slots`]).
///
/// `ranks` decide the fewest slots of their own groups, and `agree` takes them, per worker group
/// of the deployment in the order it states them (the deployment's slots for a group none of
/// `ranks` holds), to the fewest every host's ranks decided: the ranks of one group on two hosts
/// hold one count, and the session's layout states every group's (`VideoRank::group_slots`).
///
/// # Errors
///
/// A rank whose share holds no request slot, naming the bytes one needs, no denoising rank
/// among `ranks`, or the agreement's failure.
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

    // Each rank's group, by its index in the deployment.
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

    // Each rank's part of its product buffer per slot: the units one request's products take of
    // the kinds it backs or receives, in multiples of the allocation granularity of its device.
    for (rank, &index) in ranks.iter_mut().zip(&indices) {
        let position = rank.model_runner.position()?;
        let Loaded::Video(video) = &mut rank.loaded else {
            bail!("rank {} is a text rank", rank.model_runner.rank());
        };
        let held = held_kinds(&places, (index, position));
        video.slot_units = slot_units(&request_units, &held, video.granularity);
    }

    // Per group, the fewest slots any of its ranks here holds.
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

    // The fewest of every host's ranks, which each rank holds and states.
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

/// Makes media rank `rank` hold `slots` request slots: its model runner's, and what it states per
/// slot (`VideoRank::hold`). Its buckets, its pools and its kernels are the deployment's, which
/// the slots do not change.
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
