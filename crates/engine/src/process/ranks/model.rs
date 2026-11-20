//! Core per-rank model runner configuration, parallel mapping, and graph bucket resolution.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use nn::Split;
use nn::family::{ExpertOrder, Family, Model, SequenceSplit, TextPlacement, VideoCheckpoint};
use platform::DeviceId;
use proto::config::{EngineArgs, WorkerGroupConfig, WorkerGroupRole};
use uniserve::video::Pipeline;

use crate::parallel::HostGroup;
use crate::runner::buckets::Buckets;
use crate::runner::causal_lm::experts::{JoinHook, Member};
use crate::runner::model::TextModel;
use crate::runner::thread_pool::ThreadPool;

/// One rank's model runner: it loads the rank's model on its device, divides what the device's
/// quota leaves among the rank's storages and builds the rank's runner. The ranks of a process
/// share the process's launch arguments; the rest is each rank's own.
#[derive(Clone)]
pub(crate) struct ModelRunner {
    /// The family the checkpoint's declared class resolved to.
    pub(super) family: Family,
    /// The process's arguments, which every rank of it shares: the epoch's engine configuration,
    /// the checkpoint, the epoch and the node's interfaces.
    pub(super) launch: Arc<EngineArgs>,
    /// This rank's devices, as the worker's names for them.
    pub(super) devices: Vec<DeviceId>,
    /// The request slots this rank holds: the deployment's `max_running_requests`, or the fewer
    /// the division of its GPU's share decides ([`ModelRunner::with_slots`]).
    pub(super) slots: u32,
    /// The buckets every device of this rank captures: the build config's sizes within the
    /// batch bound, with a speculating deployment's verification and drafter buckets. The bound is
    /// the deployment's running requests whatever slots the division decides: the scheduling
    /// policy's limits are stated against those buckets, and a batch holds at most the group's
    /// slots whatever its buckets hold (`Capacity::holds`).
    pub(super) buckets: Buckets,
    /// This rank's ordinal among the deployment's ranks (every worker group's, in the order the
    /// deployment states them), which the storage claims are keyed by.
    pub(super) rank: u32,
    /// The worker group this rank serves in: a text rank's group of the deployment (its prefill or
    /// decode group, or one data-parallel replica).
    pub(super) group: String,
    /// Ranks in this rank's worker group on every host.
    pub(super) world_size: usize,
    /// This rank's part of the epoch's parallel shape, resolved with the model runner.
    pub(super) mapping: Mapping,
    /// The members of the expert union of this node's ranks, on a deployment whose experts are
    /// split; `None` outside a union.
    pub(super) union: Option<u32>,
    /// The media pipeline the checkpoint serves, as its family declares it (`uniserve::video`),
    /// checked once against the deployment's blocks; `None` for a text deployment.
    pub(super) pipeline: Option<Arc<uniserve::video::Pipeline>>,
    /// The condition rows the denoiser's layouts hold, resolved once against the checkpoint
    /// (`ModelRunner::condition_capacity`); `None` for a text deployment.
    pub(super) condition_rows: Option<u32>,
}

/// The buckets every rank of a deployment of `config` captures under the sizes of
/// `cuda_graph`, before a speculating deployment's drafts make its decode buckets verifications
/// (`Buckets::with_drafts`): the sizes within the bounds a batch may reach, the requests in
/// flight and the context a prefill chunk cannot exceed, since a bucket above either would be
/// captured and never filled. What the epoch's ranks start with, and what a kernel generation of
/// other sizes captures the ranks' graphs for.
///
/// # Errors
///
/// A configuration whose context length was not resolved, a stated token tier above the bound
/// that admits it ([`tier_refusal`]), or sizes of which no bucket fits.
pub(crate) fn graph_buckets(
    config: &proto::config::EngineConfig,
    cuda_graph: &proto::config::CudaGraphConfig,
) -> Result<Buckets> {
    let rows: Option<Vec<u32>> = cuda_graph
        .decode_batch_sizes
        .as_ref()
        .map(|sizes| sizes.iter().map(|size| size.get()).collect());
    let tokens: Option<Vec<u32>> = cuda_graph
        .prefill_token_sizes
        .as_ref()
        .map(|sizes| sizes.iter().map(|size| size.get()).collect());
    let rows_bound = u32::try_from(config.max_running_requests.get())
        .context("more request slots than the protocol addresses")?;
    // The leader resolved the context length from the checkpoint before it launched this
    // process; a configuration that states none was not resolved.
    if config.model.max_model_len == 0 {
        bail!("the engine configuration states no resolved `max_model_len`");
    }
    let tokens_bound = config.model.max_model_len;
    // A stated token tier above the bound that admits it is refused here, before the
    // buckets are built and long before any weight is mapped; a stated decode tier above the
    // request bound only sizes a batch. `tier_refusal` is where that asymmetry is stated and
    // argued.
    if let Some(sizes) = &tokens
        && let Some(refusal) = tier_refusal(rows.as_deref(), rows_bound, sizes, tokens_bound)
    {
        bail!("{refusal}");
    }

    let buckets = Buckets::for_batch(
        rows.as_deref(),
        tokens.as_deref(),
        rows_bound,
        tokens_bound,
        true,
    )?;
    if buckets.is_empty() {
        bail!("the build config captures no graph bucket");
    }
    Ok(buckets)
}

/// The collective groups one kind of a deployment's parallel groups forms over the host group, and
/// this rank's place among them.
pub(crate) struct Collective {
    /// Each group's members, as members of the host group in the group's rank order: a block's
    /// ranks are any positions of its worker group, in the order the deployment states them.
    pub(crate) groups: Vec<Vec<usize>>,
    /// The group this rank is a member of and its rank in it, absent when it is in none.
    pub(crate) member: Option<(usize, usize)>,
}

impl ModelRunner {
    /// This rank holding `slots` request slots, as the division of its GPU's share decides
    /// (`crate::memory::division::request_slots`): the storages its slots take are sized by them,
    /// and its buckets are the deployment's.
    pub(crate) fn with_slots(&self, slots: u32) -> Self {
        Self {
            slots,
            ..self.clone()
        }
    }

    /// The epoch's engine configuration.
    pub(crate) fn engine_config(&self) -> &proto::config::EngineConfig {
        &self.launch.engine_config
    }

    /// The epoch number this rank starts for.
    pub(super) fn epoch(&self) -> u64 {
        self.launch.epoch
    }

    /// This process's engine launch id.
    pub(super) fn engine_id(&self) -> u64 {
        self.launch.engine
    }

    /// Whether this rank starts as a standby of its epoch's serving engine.
    pub(super) fn is_standby(&self) -> bool {
        standby(&self.launch)
    }

    /// The launch generation of the engine whose session this rank serves in.
    pub(super) fn session_engine(&self) -> u64 {
        self.launch
            .world
            .as_ref()
            .map_or(self.launch.engine, |world| world.scheduler)
    }

    /// This rank's model runner pointed at `target`'s checkpoint, drafts, and deployment module.
    pub(super) fn aimed(&self, target: &crate::process::binding::Target) -> Result<Self> {
        let mut model_runner = self.clone();
        let config = &mut Arc::make_mut(&mut model_runner.launch).engine_config;
        config.model.model = target.checkpoint.to_string_lossy().into_owned();
        config.speculative.num_draft_tokens = target.drafts;
        config.package.clone_from(&target.package);
        if model_runner.is_video()
            && let Some(package) = &target.package
            && let Some(family) =
                crate::package::pipeline::family(package, model_runner.checkpoint())?
        {
            model_runner.family = family;
        }
        Ok(model_runner)
    }

    /// The checkpoint this rank serves.
    pub(super) fn checkpoint(&self) -> &Path {
        Path::new(&self.launch.engine_config.model.model)
    }

    /// The stages of this rank's pipeline, one for a rank of no pipeline.
    pub(crate) fn pipeline_stages(&self) -> u32 {
        self.mapping.pipeline_parallel
    }

    /// The worker group this rank serves in.
    pub(crate) fn group(&self) -> &str {
        &self.group
    }

    /// The rows one rank's exchange carries at most: the largest batch its buckets hold.
    fn exchange_capacity(&self) -> u64 {
        self.buckets
            .iter()
            .map(|bucket| u64::from(bucket.tokens))
            .max()
            .unwrap_or(1)
    }

    /// Leading ranks of a deployment whose experts live on dedicated ranks, from its worker groups:
    /// the ranks of every group that is not an expert group, and zero without one.
    pub(super) fn attention_ranks(&self) -> Result<u32> {
        let groups = &self.engine_config().parallel.worker_groups;
        let experts = |group: &&WorkerGroupConfig| group.role == WorkerGroupRole::Experts;
        if !groups.iter().any(|group| experts(&group)) {
            return Ok(0);
        }
        let attention = groups.iter().filter(|group| !experts(group));
        u32::try_from(attention.map(|group| group.ranks.len()).sum::<usize>())
            .context("more attention ranks than the exchange addresses")
    }

    /// The member of the node's expert union this rank is on `device` of `multiprocessors`
    /// multiprocessors, over the union's host group `group`, asking the other members to join
    /// its steps through `join`; `None` for a rank of no union.
    pub(crate) fn union_member(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        model: &dyn TextModel,
        group: Arc<HostGroup>,
        join: JoinHook,
    ) -> Result<Option<Member>> {
        if self.union.is_none() {
            return Ok(None);
        }
        let (shape, mode) = self.transport_shape((device, multiprocessors), model)?;
        let beside = self.engine_config().moe.beside_rows.get();
        Ok(Some(Member::new(group, shape, mode, join, beside)?))
    }

    /// The shape of the transport a member of an expert union creates on `device`, whose
    /// `multiprocessors` its exchange is compiled for, and the mode of the module that creates
    /// it: an encoded block runs in the exchange's one fused launch.
    ///
    /// The count is the start's statement of the rank's device (`crate::process::ranks::Backing`):
    /// the device's own on a start that holds it, what a meta start states of the device the rank
    /// stands in for. It is a dimension of the exchange's key.
    fn transport_shape(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        model: &dyn TextModel,
    ) -> Result<(ops::moe::exchange::TransportShape, ops::moe::exchange::Mode)> {
        let experts = model
            .experts()
            .context("an expert union exchanges routed experts, and this model has none")?;
        let shape = ops::moe::exchange::TransportShape {
            ranks: self.mapping.expert_parallel + self.mapping.attention_ranks,
            rank: self.mapping.union_rank,
            experts: experts.experts,
            hidden: model.hidden(),
            intermediate: experts.intermediate,
            max_tokens: u32::try_from(self.exchange_capacity())
                .context("more rows per rank than the exchange addresses")?,
            top: experts.top,
            dtype: model.dtype(),
            device: device.0,
            multiprocessors,
            attention_ranks: self.mapping.attention_ranks,
        };
        let mode = if experts.encoded {
            ops::moe::exchange::Mode::Fused
        } else {
            ops::moe::exchange::Mode::Dispatch
        };
        Ok((shape, mode))
    }

    /// What the expert transport of this member of an expert union takes of `device` of
    /// `multiprocessors` multiprocessors, for the division: what the exchange package of
    /// `kernels` states for the transport's shape.
    pub(crate) fn transport_bytes(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        model: &dyn TextModel,
        kernels: &ops::Generation,
    ) -> Result<u64> {
        let (shape, mode) = self.transport_shape((device, multiprocessors), model)?;
        let module = ops::moe::exchange::Transport::module(kernels, &shape, mode)
            .context("the expert exchange's module")?;
        ops::moe::exchange::Transport::footprint(&module, &shape)
            .context("the expert transport's footprint")
    }

    /// The expert union this rank is a member of: its members and this rank's place among them;
    /// `None` outside a union.
    pub(crate) fn union(&self) -> Option<(u32, u32)> {
        self.union.map(|members| (members, self.mapping.union_rank))
    }

    /// This rank's ordinal among the deployment's ranks.
    pub(crate) fn rank(&self) -> u32 {
        self.rank
    }

    /// This rank's primary device, if any.
    pub(super) fn device(&self) -> Option<DeviceId> {
        self.devices.first().copied()
    }

    /// Compiles range-marker kernels for every device this runner serves, returning `None` when
    /// it holds no device.
    pub(crate) fn compile_range_markers(
        &self,
        compiler: &crate::modules::kernels::Compiler,
    ) -> Result<Option<Vec<(DeviceId, crate::profiling::markers::Kernels)>>> {
        if self.devices.is_empty() {
            return Ok(None);
        }
        let sources = [
            (
                kernels::range_marker::SOURCE,
                kernels::range_marker::stamp(),
            ),
            (
                kernels::range_marker::SOURCE,
                kernels::range_marker::clock(),
            ),
        ];
        let compiled = self
            .devices
            .iter()
            .map(|&device| {
                let images = compiler.images(device, &sources)?;
                let kernels = crate::profiling::markers::Kernels {
                    stamp: Arc::clone(&images[0]),
                    clock: Arc::clone(&images[1]),
                };
                Ok((device, kernels))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(compiled))
    }

    /// The number of buckets this rank captures.
    pub(super) fn bucket_count(&self) -> u64 {
        self.buckets.iter().len() as u64
    }

    #[cfg(test)]
    pub(super) fn bucket_bounds(&self) -> (u32, u32) {
        self.buckets.bounds()
    }

    #[cfg(test)]
    pub(super) fn has_single_device(&self, device: DeviceId) -> bool {
        self.devices.as_slice() == [device]
    }

    /// Batches the rank's worker group keeps in flight: the group's `queue_depth`, which the
    /// rank-layout shorthand takes from `device_config.queue_depth`. A change of it reaches the
    /// schedulers at their next step (`proto::config::Tuning::queue_depths`).
    ///
    /// # Errors
    ///
    /// The rank's group is none the configuration places.
    pub(crate) fn queue_depth(&self) -> Result<usize> {
        self.engine_config()
            .parallel
            .worker_groups
            .iter()
            .find(|group| group.id.0 == self.group)
            .map(|group| group.queue_depth)
            .with_context(|| format!("the configuration places no worker group {}", self.group))
    }

    /// The rank's position in its worker group's parallel order, which names its part of the
    /// units of the session's regions at the Storage Server: the ranks of one position, in every
    /// group and replica, hold the same share of every unit.
    pub(crate) fn part(&self) -> u32 {
        self.mapping.position
    }

    /// The ranks of this rank's worker group on every host.
    pub(crate) fn world_size(&self) -> usize {
        self.world_size
    }

    /// The routed experts' distribution this epoch loads: the order its configuration states
    /// (`moe_config.expert_order`), which an in-place change of the order also writes into the
    /// launch a relaunch and a standby load again; empty for the checkpoint's own order.
    pub(crate) fn experts(&self) -> ExpertOrder {
        self.launch
            .engine_config
            .moe
            .expert_order
            .iter()
            .map(|(module, experts)| (module.clone(), experts.clone()))
            .collect()
    }

    /// Whether this rank serves a media deployment: its family's model is a video pipeline.
    pub(crate) fn is_video(&self) -> bool {
        matches!(self.family.model, Model::Video(_))
    }

    /// The causal language model this rank's checkpoint holds, its weights reached through
    /// `weights` in the order the model's load asks for them. An update runs the same code, so
    /// what this function reads is exactly what a load of another checkpoint or another expert
    /// order would, and a meta load responds to the same weights' element types and extents without
    /// reading them. A media rank's pipeline is [`ModelRunner::load_video`]'s.
    ///
    /// # Errors
    ///
    /// The checkpoint's or the family's refusal, and a checkpoint of a media family.
    pub(crate) fn load_text(
        &self,
        weights: &dyn nn::RetainedWeights,
        experts: &ExpertOrder,
    ) -> Result<Arc<dyn TextModel>> {
        let drafts = self.engine_config().speculative.num_draft_tokens;
        self.load_drafting(weights, experts, drafts)
    }

    /// [`ModelRunner::load_text`] for a deployment that drafts `drafts` tokens a step: the model
    /// with its drafter for drafts above zero, and its state sized by them
    /// ([`ModelRunner::text_placement`]). What a kernel generation of other drafts loads beside
    /// the serving model.
    ///
    /// # Errors
    ///
    /// As [`ModelRunner::load_text`].
    pub(crate) fn load_drafting(
        &self,
        weights: &dyn nn::RetainedWeights,
        experts: &ExpertOrder,
        drafts: u32,
    ) -> Result<Arc<dyn TextModel>> {
        if !matches!(self.family.model, Model::Text) {
            bail!(
                "{} is a media model, which a text rank does not load",
                self.checkpoint().display()
            );
        }
        let opened = nn::Checkpoint::open(self.checkpoint())?;

        // The model the deployment's module or a built-in package registers for the
        // checkpoint's architecture (`specs/design.md` §3.4), opened at the rank's place in the
        // mesh. A model package serves the checkpoint as its export declares it stored, and no
        // other precision policy.
        let architecture = crate::package::architecture(opened.root())?;
        nn::quantization::own_representation(
            &architecture,
            &self.engine_config().model.quantization,
        )?;
        let placement = self.mapping.text_placement(drafts)?;
        let package = self.engine_config().package.as_ref();
        let module = package.map(crate::package::module).transpose()?;
        if !crate::package::serves(module.as_ref(), &opened, &architecture)? {
            bail!("no model package registers a model for {architecture}");
        }
        let loader = crate::package::loader(&opened, weights)?;
        Ok(crate::package::load(
            module.as_ref(),
            (&architecture, &self.family.request),
            (
                &opened,
                crate::package::mesh(&placement, self.union.is_some()),
                experts,
            ),
            &loader,
            &crate::probes::module_functions(package),
        )?)
    }

    /// The context of the drafter this rank's checkpoint carries, as a placement that loads it
    /// holds it ([`crate::memory::context::draft_pages`]), `(layers, kv_heads, head_dim,
    /// index_keys)`: what the rank's cache lays out whether or not the deployment speculates, so
    /// a kernel generation of other drafts verifies over it in place.
    /// `None` for a checkpoint that carries no drafter, and for one whose drafter this rank's
    /// placement does not load, which no generation speculates with either.
    ///
    /// # Errors
    ///
    /// A checkpoint that cannot be read, or a media checkpoint.
    pub(crate) fn drafter_cache(&self) -> Result<Option<crate::memory::context::KeyValues>> {
        if !matches!(self.family.model, Model::Text) {
            bail!(
                "{} is a media model, which keeps no draft cache",
                self.checkpoint().display()
            );
        }

        // The placement of one draft states the drafter's layers as any count of drafts does; a
        // model that computes no draft function states none.
        let drafts = self.engine_config().speculative.num_draft_tokens.max(1);
        match self.load_drafting(&nn::MetaWeights::new(), &self.experts(), drafts) {
            Ok(model) => Ok(crate::memory::context::draft_pages(&model.contexts())),
            Err(why) => {
                tracing::info!(
                    why = format!("{why:#}"),
                    "the rank's placement loads no drafter: its cache lays out no draft cache"
                );
                Ok(None)
            }
        }
    }

    /// The routed expert layers of this rank's checkpoint, by module path, each with the experts
    /// its router names; none for a dense model, a media model or a checkpoint whose
    /// configuration cannot be read.
    pub(crate) fn expert_layers(&self) -> BTreeMap<String, u32> {
        if !matches!(self.family.model, Model::Text) {
            return BTreeMap::new();
        }
        // The model over extents states its routed blocks as it routes them.
        self.load_drafting(&nn::MetaWeights::new(), &ExpertOrder::new(), 0)
            .map(|model| model.expert_layers())
            .unwrap_or_default()
    }

    /// The placement this rank's causal language model loads at: its splits of the model and
    /// its share of the routed experts, as the deployment places the rank.
    ///
    /// # Errors
    ///
    /// A split whose rank lies outside its degree.
    pub(crate) fn text_placement(&self) -> Result<TextPlacement> {
        self.mapping
            .text_placement(self.engine_config().speculative.num_draft_tokens)
    }
}

/// What the main process reads of a rank to run it: its thread pools and its devices' build
/// targets.
impl ModelRunner {
    /// The thread pool media host work runs on, one per process: [`ModelRunner::host_threads`]
    /// threads holding [`ModelRunner::media_tasks`] tasks.
    pub(crate) fn media_pool(&self) -> Result<ThreadPool> {
        let threads = self.host_threads()?;
        Ok(ThreadPool::new(
            "media",
            self.media_tasks()?,
            threads.get(),
        )?)
    }

    /// The threads of the process's host work (`worker_config.host_threads`): the deployment's,
    /// or half the CPUs the process may run on, at least one, the other half left to its
    /// workers', schedulers' and communicators' threads. The CPUs are those its affinity mask
    /// holds within its cgroup's CPU quota, as `std::thread::available_parallelism` reads them.
    ///
    /// # Errors
    ///
    /// A host that states no CPUs the process may run on, when the deployment states no budget.
    pub(crate) fn host_threads(&self) -> Result<NonZeroUsize> {
        if let Some(threads) = self.engine_config().worker.host_threads {
            return Ok(threads);
        }
        let cpus = std::thread::available_parallelism()
            .context("reading the CPUs the process may run on for its host work")?;
        Ok(NonZeroUsize::new(cpus.get() / 2).unwrap_or(NonZeroUsize::MIN))
    }

    /// The tasks the process's media pool holds at once, the requests a host phase's stage holds
    /// (`Capacity::rows`): each of its [`ModelRunner::host_threads`] threads with
    /// `worker_config.host_queue_depth` tasks of room.
    ///
    /// # Errors
    ///
    /// As [`ModelRunner::host_threads`].
    pub(crate) fn media_tasks(&self) -> Result<usize> {
        let depth = self.engine_config().worker.host_queue_depth.get();
        Ok(self.host_threads()?.get().saturating_mul(depth))
    }
}

/// The deployment's ranks the main process of `launch` holds, in rank order, each as its number in
/// the deployment, the index of its worker group there, its position in the group and the device
/// that places it: every rank of every worker group the deployment places on the process's host
/// (`EngineArgs::host`). A rank's number is its place among the ranks of the deployment's groups
/// in their order (`WorkerGroupConfig::first_ranks`), whatever order the hosts hold them in, so
/// the ranks of one host need not be consecutive; it is what the rank meets the deployment's host
/// group under and what its storage scope names. The one rule of a text and a media deployment,
/// and of the scopes the process claims at its host's Storage Server.
///
/// # Errors
///
/// A rank on this host placed on a device that is not a CUDA device the process serves
/// (`EngineArgs::devices`), or a rank past what the protocol numbers.
pub(crate) fn placed_ranks(launch: &EngineArgs) -> Result<Vec<(u32, usize, usize, DeviceId)>> {
    let groups = &launch.engine_config.parallel.worker_groups;
    let firsts = WorkerGroupConfig::first_ranks(groups);

    let mut placed = Vec::new();
    for (index, (first, group)) in firsts.iter().zip(groups).enumerate() {
        for (position, rank) in group.ranks.iter().enumerate() {
            if rank.host != launch.host {
                continue;
            }
            let number =
                u32::try_from(first + position).context("a rank past what the protocol numbers")?;
            let device = rank
                .device
                .cuda_ordinal()
                .filter(|ordinal| launch.devices.contains(ordinal))
                .and_then(|ordinal| i32::try_from(ordinal).ok());
            let Some(device) = device else {
                bail!(
                    "the deployment places rank {number} (rank {position} of worker group {}) on \
                     {}, which this process does not serve: it serves devices {:?}",
                    group.id,
                    rank.device,
                    launch.devices
                );
            };
            placed.push((number, index, position, DeviceId(device)));
        }
    }
    placed.sort_unstable_by_key(|(number, ..)| *number);
    Ok(placed)
}

/// The ranks of `group` in its parallel order, as indices into its rank list: the order its
/// `model` block lists them in, which assigns each its position along the group's axis and its
/// part of every unit (`docs/configuration.md`, the block table), or the group's own order for a
/// group that places no `model` block.
pub(crate) fn parallel_order(group: &WorkerGroupConfig) -> Vec<usize> {
    match group.blocks.get(proto::config::DEFAULT_BLOCK) {
        Some(block) if !block.ranks.is_empty() => block.ranks.clone(),
        _ => (0..group.ranks.len()).collect(),
    }
}

/// The split a runner's graphs state for this rank, member `rank` of a parallel group of `ranks`
/// (`crate::runner::graphs::Graphs::set_group`): a group of one rank is no partition
/// (`nn::collective::Split::WHOLE`) and forms no communicator (`process::ranks::group_over`), so
/// its forwards state none, `(0, 0)`; a context that launches refuses a split without a
/// communicator.
pub(crate) fn split(rank: usize, ranks: usize) -> (u64, u64) {
    if ranks > 1 {
        (rank as u64, ranks as u64)
    } else {
        (0, 0)
    }
}

impl ModelRunner {
    /// The checkpoint the deployment's family reads, which the model the executors compute opens
    /// over: a causal model's shards, or a video pipeline composed from the deployment's sources
    /// ([`Self::open_video_checkpoint`]).
    ///
    /// # Errors
    ///
    /// A checkpoint whose headers do not read, or sources that do not compose.
    pub(crate) fn checkpoint_read(&self) -> Result<nn::Checkpoint> {
        match self.family.model {
            Model::Video(_) => Ok(self.open_video_checkpoint()?.0),
            Model::Text => nn::Checkpoint::open(self.checkpoint())
                .with_context(|| format!("opening the checkpoint {}", self.checkpoint().display())),
        }
    }

    /// This rank's video checkpoint as its family composes it from the deployment's sources (the
    /// checkpoint the launch names, the base release it continues and the adapter fused into
    /// it), with the family's reading of it under the epoch's precision policy.
    ///
    /// The launch carries the deployment's local paths, so each is a local source, whose files
    /// are identified by their status.
    pub(super) fn open_video_checkpoint(
        &self,
    ) -> Result<(nn::Checkpoint, Box<dyn VideoCheckpoint>)> {
        let Model::Video(family) = &self.family.model else {
            bail!("a causal language model holds no video pipeline");
        };
        let model = &self.engine_config().model;
        let local = |path: &String| nn::Source::Local(PathBuf::from(path));
        let sources = nn::Sources {
            checkpoint: nn::Source::Local(self.checkpoint().to_path_buf()),
            base: model.base.as_ref().map(local),
            adapter: model.lora_path.as_ref().map(local),
        };

        family
            .open(&sources, &model.quantization)
            .with_context(|| format!("opening the checkpoint {}", self.checkpoint().display()))
    }

    /// The media pipeline the rank's checkpoint serves, as its family declares it (`uniserve::video`),
    /// which [`ModelRunner::of`](super::ModelRunner::of) read and checked once.
    ///
    /// # Errors
    ///
    /// A rank of a text deployment, which serves no pipeline.
    pub(crate) fn pipeline(&self) -> Result<&Pipeline> {
        self.pipeline
            .as_deref()
            .context("a rank of a text deployment serves no media pipeline")
    }

    /// The deployment's configuration of this rank's worker group.
    pub(super) fn worker_group(&self) -> Option<&WorkerGroupConfig> {
        self.engine_config()
            .parallel
            .worker_groups
            .iter()
            .find(|group| group.id.0 == self.group)
    }

    /// This rank's position in its worker group.
    ///
    /// # Errors
    ///
    /// A rank the deployment's groups do not place.
    pub(crate) fn position(&self) -> Result<usize> {
        let groups = &self.engine_config().parallel.worker_groups;
        WorkerGroupConfig::place_rank(groups, self.rank as usize)
            .map(|(_, position)| position)
            .with_context(|| format!("the deployment's worker groups place no rank {}", self.rank))
    }
}

/// How this rank takes part in the deployment's parallel shape, as the build config
/// fixes it and the daemon's launch places it.
#[derive(Clone)]
pub(crate) struct Mapping {
    pub(super) tensor_parallel: u32,
    pub(super) tensor_rank: u32,
    /// The stages of a text group's pipeline, and this rank's stage.
    pub(super) pipeline_parallel: u32,
    pub(super) pipeline_rank: u32,
    /// A text group's Ulysses sequence split and this rank's member of it.
    pub(super) sequence: SequenceSplit,
    /// This rank's position in its worker group's parallel order (`parallel_order`): its place
    /// along the group's one axis and its part of every unit of the session's regions.
    pub(super) position: u32,
    /// The ranks of the expert union that share the routed experts, and which share this rank
    /// keeps; one rank outside a union.
    pub(super) expert_parallel: u32,
    pub(super) expert_rank: u32,
    /// This rank's place in the expert union, attention ranks first.
    pub(super) union_rank: u32,
    /// Leading ranks of the union that hold no experts.
    pub(super) attention_ranks: u32,
    /// Whether expert parallelism shards the routed experts over this rank's own worker group
    /// rather than an expert union: each of the group's tensor-parallel ranks holds whole
    /// experts and runs them over every token of the group's batches
    /// ([`proto::config::EngineConfig::expert_union`]).
    pub(super) group_experts: bool,
}

impl Mapping {
    /// This rank's part of the epoch's parallel shape.
    ///
    /// Tensor parallelism splits every layer of the group's ranks. Expert parallelism splits the
    /// routed experts of the deployment's schedulers when they form an expert union, and
    /// otherwise those of each scheduler's group over its tensor-parallel ranks. A rank's
    /// ordinal places it in both: its tensor rank is its position inside its scheduler's group,
    /// and its expert rank in a union is which scheduler's share of the experts it keeps.
    pub(super) fn of(launch: &EngineArgs, build: &proto::config::EngineConfig) -> Result<Self> {
        let tensor_parallel = u32::try_from(build.parallel.tensor_parallel_size.get())
            .context("a tensor-parallel degree larger than u32::MAX")?;
        if tensor_parallel == 0 {
            bail!("a tensor-parallel degree of zero splits nothing");
        }
        let data_parallel = u32::try_from(build.parallel.data_parallel_size.get())
            .context("a data-parallel degree larger than u32::MAX")?;
        let union = build.expert_union();
        let expert_parallel = if union { data_parallel } else { 1 };
        let tensor_rank = launch.rank % tensor_parallel;
        Ok(Self {
            tensor_parallel,
            tensor_rank,
            pipeline_parallel: 1,
            pipeline_rank: 0,
            sequence: SequenceSplit::WHOLE,
            position: tensor_rank,
            expert_parallel,
            expert_rank: (launch.rank / tensor_parallel) % expert_parallel,
            union_rank: 0,
            attention_ranks: 0,
            group_experts: build.moe.expert_parallel && !union,
        })
    }

    /// The placement this rank's causal language model loads at, for a deployment that drafts
    /// `draft_tokens` tokens a step: its tensor, pipeline and sequence splits, its share of the
    /// expert union's experts, and, when expert parallelism shards its own group's experts,
    /// whole experts of its tensor-parallel group's slots (`docs/expert_parallelism.md`).
    ///
    /// # Errors
    ///
    /// A split whose rank lies outside its degree.
    pub(super) fn text_placement(&self, draft_tokens: u32) -> Result<TextPlacement> {
        Ok(TextPlacement {
            tensor: Split::new(self.tensor_parallel, self.tensor_rank)?,
            pipeline: Split::new(self.pipeline_parallel, self.pipeline_rank)?,
            sequence: self.sequence,
            experts: Split::new(self.expert_parallel, self.expert_rank)?,
            tensor_experts: self.group_experts,
            // The drafter's layers load when the deployment speculates with them, and a model
            // whose state keeps a window per request sizes it by the drafts.
            drafter: draft_tokens > 0,
            // No deployment option selects the tower: every tower a checkpoint declares is
            // served.
            vision: true,
            draft_tokens,
        })
    }
}

/// The refusal a stated graph tier earns, if any.
///
/// The two bounds are not the same kind of thing, and this is where that is decided:
///
/// - **The token bound is a limit a policy is checked against.** The scheduler holds its
///   policy's `max_num_batched_tokens` to the largest token count its groups' buckets hold
///   (`crate::scheduler::policy::ceilings`, from `Capacity::buckets`), and a policy that declares
///   more is refused. A token tier capture drops therefore changes what a deployment's policy may
///   declare, and the deployment would find that out while its update prepares - after weights, from a
///   sentence about two numbers its own file does not contain. It is refused here instead.
/// - **The row bound only sizes a batch.** A decode tier above the request bound changes no
///   policy's declaration: the scheduler forms batches of at most the group's slots
///   (`Capacity::holds`), whatever its buckets hold, which is what a deployment whose limits move
///   in place relies on - its tiers outlive one setting of the bound. It refuses nothing.
///
/// A zero states no size at all and is dropped, as it always was.
pub(super) fn tier_refusal(
    decode: Option<&[u32]>,
    rows: u32,
    prefill: &[u32],
    longest: u32,
) -> Option<String> {
    // Named for the reader, decided as below: rows within the bound or not, this is not a refusal.
    let _ = (decode, rows);
    let stated = prefill
        .iter()
        .copied()
        .find(|size| *size != 0 && *size > longest)?;
    Some(format!(
        "cuda_graph_config.prefill_token_sizes states {stated}, above the {longest} that \
         max_model_len admits: the bucket would be captured and never filled, and the buckets a \
         policy's token budget is checked against are the ones capture keeps - so this rank would \
         refuse a policy against a bound the deployment never named"
    ))
}

/// Whether `launch` starts a standby of its epoch's serving engine: it succeeds an engine of its
/// own epoch (a switch's target succeeds another epoch's), whose regions it maps and whose
/// reservations in the GPUs' quotas the Storage Server keeps for the process that replaces it.
/// It reserves its warm process and grows its regions once it is promoted.
pub(crate) fn standby(launch: &EngineArgs) -> bool {
    launch
        .predecessor
        .as_ref()
        .is_some_and(|predecessor| predecessor.epoch == launch.epoch)
}
