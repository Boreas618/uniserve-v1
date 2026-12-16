//! Core per-rank model runner configuration, worker-group membership, and graph bucket
//! resolution.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use hlse::mesh::Split;
use ops::family::{ExpertOrder, Parallelism, SequenceSplit};
use platform::DeviceId;
use proto::config::{EngineArgs, WorkerGroupConfig, WorkerGroupRole};

use crate::parallel::HostGroup;
use crate::runner::buckets::Buckets;
use crate::runner::step::plan::{self, JoinHook};
use platform::Background;

/// One rank's model runner: it loads the rank's model on its device, divides what the device's
/// quota leaves among the rank's storages and builds the rank's runner. The ranks of a process
/// share the process's launch arguments; the rest is each rank's own.
#[derive(Clone)]
pub(crate) struct ModelRunner {
    /// The process's arguments, which every rank of it shares: the epoch's engine configuration,
    /// the checkpoint, the epoch and the node's interfaces.
    pub(super) launch: Arc<EngineArgs>,
    /// This rank's devices, as the worker's names for them.
    pub(super) devices: Vec<DeviceId>,
    /// The request slots this rank holds: the deployment's `max_running_requests`, or the fewer
    /// the division of its GPU's share decides ([`ModelRunner::with_slots`]).
    pub(super) slots: u32,
    /// The device bytes one request slot's buffers take in a media runner's region, as its
    /// profile measured them (`crate::runner::media::Measured::buffers`): a slot's storage beside
    /// the rank's pools, which the division counts per slot ([`ModelRunner::slot_storage`]).
    /// Zero for a rank of token steps, and for a media rank until its profile ran
    /// ([`ModelRunner::with_request_buffers`]).
    pub(super) request_buffers: u64,
    /// The buckets every device of this rank captures: the build config's sizes within the
    /// batch bound, with a speculating deployment's verification and drafter buckets. The bound is
    /// the deployment's running requests whatever slots the division decides: the scheduling
    /// policy's limits are stated against those buckets, and a batch holds at most the group's
    /// slots whatever its buckets hold (`Capacity::holds`).
    pub(super) buckets: Buckets,
    /// The widest buckets the deployment's options allow ([`widest_buckets`]): what the runner's
    /// region and its standing planning region are sized for at the start, so that a generation
    /// of other buckets within those options computes in the region it serves in.
    pub(super) widest: Buckets,
    /// This rank's ordinal among the deployment's ranks (every worker group's, in the order the
    /// deployment states them), which the storage claims are keyed by.
    pub(super) rank: u32,
    /// The worker group this rank serves in: a text rank's group of the deployment (its prefill or
    /// decode group, or one data-parallel replica).
    pub(super) group: String,
    /// Ranks in this rank's worker group on every host.
    pub(super) world_size: usize,
    /// This rank's place as a member of its worker group, resolved with the model runner.
    pub(super) member: Member,
    /// The members of the expert union of this node's ranks, on a deployment whose experts are
    /// split; `None` outside a union.
    pub(super) union: Option<u32>,
    /// The blocks the model declares (`hlse::model::Model::blocks`) when it is placed by
    /// blocks of its own, which [`Member::blocks`] places this rank in; `None` for a model that
    /// is one whole block, placed along its group's one axis.
    pub(super) declared: Option<Arc<Vec<hlse::model::Submodel>>>,
}

/// Loads the built-in and optional deployment Wasm modules for runner bucket planning.
pub(super) fn runner_modules(
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
) -> Result<(registry::Module, Option<registry::Module>)> {
    let builtins_mod = if builtins.digest.is_empty() && builtins.directory.is_empty() {
        registry::tree_builtins()
            .context("building built-in packages for runner bucket planning")?
            .clone()
    } else {
        crate::modules::module(builtins)
            .map_err(|err| anyhow::anyhow!("loading built-ins for runner bucket planning: {err}"))?
    };
    let package_mod = match package {
        Some(pkg) if !pkg.digest.is_empty() || !pkg.directory.is_empty() => {
            Some(crate::modules::module(pkg).map_err(|err| {
                anyhow::anyhow!("loading deployment package for runner bucket planning: {err}")
            })?)
        }
        _ => None,
    };
    Ok((builtins_mod, package_mod))
}

/// The buckets every rank of a deployment of `config` captures under `cuda_graph`, `drafts`, and
/// the runner registered in `(builtins, package)`: queried from `Runner::buckets` within the
/// deployment's request bound and its token bound, the step's token budget
/// (`max_num_batched_tokens`) where it states one and the context length otherwise.
///
/// # Errors
///
/// A configuration whose context length was not resolved, a stated token tier above the bound
/// that admits it ([`tier_refusal`]), or a runner that plans no bucket.
pub(crate) fn graph_buckets(
    config: &proto::config::EngineConfig,
    cuda_graph: &proto::config::CudaGraphConfig,
    drafts: u32,
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
) -> Result<Buckets> {
    graph_buckets_with_modules(config, cuda_graph, drafts, builtins, package, None)
}

/// Same as [`graph_buckets`], reusing already-loaded `(builtins, package)` Wasm modules when
/// supplied by the caller so startup does not contend on or duplicate module loading.
pub(crate) fn graph_buckets_with_modules(
    config: &proto::config::EngineConfig,
    cuda_graph: &proto::config::CudaGraphConfig,
    drafts: u32,
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
    loaded: Option<(&registry::Module, Option<&registry::Module>)>,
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
    let longest = config.model.max_model_len;
    // A stated token tier above the bound that admits it is refused here, before the
    // buckets are built and long before any weight is mapped; a stated decode tier above the
    // request bound only sizes a batch. `tier_refusal` is where that asymmetry is stated and
    // argued.
    if let Some(sizes) = &tokens
        && let Some(refusal) = tier_refusal(sizes, longest)
    {
        bail!("{refusal}");
    }
    // No step admits more tokens than the deployment's budget, so no prefill tier above it is
    // ever filled: the planner drops those tiers (stated or default), and the shapes the ranks
    // prepare match what the scheduler can reach. When both `max_num_batched_tokens` and
    // `prefill_token_sizes` are omitted, cap the default prepared prefill ladder at
    // `DEFAULT_MAX_NUM_BATCHED_TOKENS` (8192) rather than `max_model_len` so eager prefill
    // scratch stays bounded without clamping chunks to 512 tokens. A wider budget is a new epoch
    // (`proto::config::budget_effect`), whose ranks plan for it.
    let tokens_bound = match config.max_num_batched_tokens {
        Some(budget) => u32::try_from(budget.get()).unwrap_or(u32::MAX).min(longest),
        None if tokens.is_none() => {
            let default_budget =
                u32::try_from(proto::config::DEFAULT_MAX_NUM_BATCHED_TOKENS).unwrap_or(u32::MAX);
            longest.min(default_budget)
        }
        None => longest,
    };

    let owned;
    let (builtins_mod, package_mod) = match loaded {
        Some(pair) => pair,
        None => {
            owned = runner_modules(builtins, package)?;
            (&owned.0, owned.1.as_ref())
        }
    };
    let prefill_budget = config
        .max_num_batched_tokens
        .map(|budget| u32::try_from(budget.get()).unwrap_or(u32::MAX).min(longest));
    let options = hlse::runner::RunnerOptions {
        decode_batch_sizes: rows,
        prefill_token_sizes: tokens,
        drafts,
        expert_capacity: 0,
        expert_beside: 0,
        prefill_budget,
    };
    let store = Arc::new(crate::stats::Store::new());
    let buckets = crate::runner::policy::WasmRunner::plan_buckets(
        (builtins_mod, package_mod),
        &[],
        (rows_bound, tokens_bound),
        &options,
        true,
        &store,
        Arc::new(registry::Unreachable),
    )?;
    if buckets.is_empty() {
        bail!("the deployment's runner plans no graph bucket");
    }
    Ok(buckets)
}

/// The widest buckets a runner of a deployment of `config` may capture in any kernel generation
/// of the epoch, whose serving buckets are `serving`: the buckets the deployment's runner plans
/// (`graph_buckets`) for one decode size, the deployment's running requests
/// (`max_running_requests`), and one prefill size, the step's token budget
/// (`max_num_batched_tokens`) where the deployment states one and the widest prefill tier of
/// `serving` where it does not (the scheduler then takes that tier as its budget), each
/// verification at the stride of `drafts`, the speculative width the epoch starts with.
///
/// A generation's graph options change the buckets within these bounds: the planner keeps no
/// decode size above the running requests and no prefill size above the token budget, and a
/// wider budget or more running requests take a new epoch. A generation that drafts more tokens
/// per step than `drafts` reaches past them.
///
/// # Errors
///
/// As [`graph_buckets`].
pub(crate) fn widest_buckets(
    config: &proto::config::EngineConfig,
    serving: &Buckets,
    drafts: u32,
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
    loaded: Option<(&registry::Module, Option<&registry::Module>)>,
) -> Result<Buckets> {
    let rows = u32::try_from(config.max_running_requests.get())
        .context("more request slots than the protocol addresses")?;
    // Unstated, the budget is the widest prefill tier the serving buckets capture, and the
    // default budget when they capture none (`proto::config::SchedulerConfig::of`).
    let tokens = match config.max_num_batched_tokens {
        Some(budget) => u32::try_from(budget.get())
            .unwrap_or(u32::MAX)
            .min(config.model.max_model_len),
        None => serving
            .iter()
            .filter(|bucket| bucket.is_prefill())
            .map(|bucket| bucket.tokens)
            .max()
            .unwrap_or_else(|| {
                u32::try_from(proto::config::DEFAULT_MAX_NUM_BATCHED_TOKENS).unwrap_or(u32::MAX)
            }),
    };
    let size = |value: u32| NonZeroU32::new(value).map(|size| vec![size]);
    let widest = proto::config::CudaGraphConfig {
        decode_batch_sizes: size(rows),
        prefill_token_sizes: size(tokens),
    };

    graph_buckets_with_modules(config, &widest, drafts, builtins, package, loaded)
}

pub(crate) use super::blocks::Collective;

/// Whether `model` computes token steps: it declares an appended context the arena keeps in
/// pages, which its steps write. A model that declares none computes calls of media requests.
pub(crate) fn computes_tokens(model: &crate::package::PackageModel) -> bool {
    crate::storage::context::pages(&model.contexts()).is_some()
}

impl ModelRunner {
    /// The checkpoint tensors this rank's blocks keep in host storage
    /// ([`super::blocks::offloaded`]); `None` for a rank that keeps every weight in device
    /// storage.
    ///
    /// # Errors
    ///
    /// A rank no group places, or a group `blocks::stated` refuses.
    pub(crate) fn offloaded(&self) -> Result<Option<crate::storage::offload::Scope>> {
        let group = self
            .worker_group()
            .with_context(|| format!("the deployment states no worker group {}", self.group))?;
        super::blocks::offloaded(
            self.declared.as_deref().map(Vec::as_slice),
            group,
            &self.member.blocks,
        )
    }

    /// This rank holding `slots` request slots, as the division of its GPU's share decides
    /// (`crate::storage::capacity::CapacityPlanner::request_slots`): the storages its slots take are sized by them,
    /// and its buckets are the deployment's.
    pub(crate) fn with_slots(&self, slots: u32) -> Self {
        Self {
            slots,
            ..self.clone()
        }
    }

    /// This rank, whose request slots each hold `bytes` of buffers in its media region, as its
    /// media profile measured them: what the division counts per slot.
    pub(crate) fn with_request_buffers(&self, bytes: u64) -> Self {
        Self {
            request_buffers: bytes,
            ..self.clone()
        }
    }

    /// This rank serving `buckets` in place of the deployment's: the resident shadow sandbox's
    /// probe buckets (`process::shadow`), whose steps its runner computes eagerly.
    pub(crate) fn with_buckets(&self, buckets: Buckets) -> Self {
        Self {
            buckets,
            ..self.clone()
        }
    }

    /// The buckets this rank serves.
    pub(crate) fn buckets(&self) -> &Buckets {
        &self.buckets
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

    /// This rank's model runner pointed at `target`'s checkpoint, drafts, acceptance rule,
    /// drafter, deployment module and built-in packages: the configuration the model it opens
    /// reads.
    pub(crate) fn aimed(&self, target: &crate::process::topology::binding::Target) -> Result<Self> {
        let mut model_runner = self.clone();
        let config = &mut Arc::make_mut(&mut model_runner.launch).engine_config;
        config.model.model = target.checkpoint.to_string_lossy().into_owned();
        config.model.base = target
            .base
            .as_ref()
            .map(|base| base.to_string_lossy().into_owned());
        config.speculative.num_speculative_tokens = Some(target.drafts);
        config.speculative.model = None;
        config.speculative.model_dir.clone_from(&target.drafter);
        (
            config.speculative.rejection_sample_method,
            config.speculative.draft_sample_method,
            config.speculative.synthetic_acceptance_length,
        ) = target.rejection_sampling;
        config.package.clone_from(&target.package);
        config.builtins.clone_from(&target.builtins);
        Ok(model_runner)
    }

    /// The checkpoint this rank serves.
    pub(crate) fn checkpoint(&self) -> &Path {
        Path::new(&self.launch.engine_config.model.model)
    }

    /// The snapshot of the base release the checkpoint continues, whose components it omits;
    /// `None` for a checkpoint that holds every component.
    pub(super) fn base(&self) -> Option<&Path> {
        self.launch
            .engine_config
            .model
            .base
            .as_deref()
            .map(Path::new)
    }

    /// The stages of this rank's pipeline, one for a rank of no pipeline.
    pub(crate) fn pipeline_stages(&self) -> u32 {
        self.member.pipeline_parallel
    }

    /// The worker group this rank serves in.
    pub(crate) fn group(&self) -> &str {
        &self.group
    }

    /// The rows one rank's exchange carries at most: the largest batch its buckets hold.
    pub(super) fn exchange_capacity(&self) -> u64 {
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
        model: &crate::package::PackageModel,
        group: Arc<HostGroup>,
        join: JoinHook,
    ) -> Result<Option<plan::Member>> {
        self.union_member_for(
            (device, multiprocessors),
            model.experts(),
            model.dtype(),
            group,
            join,
        )
    }

    /// Constructs this rank's expert-union member from the model's routed expert shape and
    /// activation dtype, sized to [`Self::exchange_capacity`].
    pub(super) fn union_member_for(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        experts: Option<ops::family::ExpertShape>,
        dtype: weights::DType,
        group: Arc<HostGroup>,
        join: JoinHook,
    ) -> Result<Option<plan::Member>> {
        if self.union.is_none() {
            return Ok(None);
        }
        let shape = self.transport_shape_for((device, multiprocessors), experts, dtype)?;
        let beside = self.engine_config().moe.beside_rows.get();
        Ok(Some(plan::Member::new(group, shape, join, beside)?))
    }

    /// The shape of the transport a member of an expert union creates on `device`, whose
    /// `multiprocessors` its exchange is compiled for.
    ///
    /// The count is the start's statement of the rank's device (`crate::process::ranks::Backing`):
    /// the device's own on a start that holds it, what a meta start states of the device the rank
    /// stands in for. It is a dimension of the exchange's key.
    fn transport_shape(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        model: &crate::package::PackageModel,
    ) -> Result<ops::moe::exchange::TransportShape> {
        self.transport_shape_for((device, multiprocessors), model.experts(), model.dtype())
    }

    fn transport_shape_for(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        experts: Option<ops::family::ExpertShape>,
        dtype: weights::DType,
    ) -> Result<ops::moe::exchange::TransportShape> {
        let experts =
            experts.context("an expert union exchanges routed experts, and this model has none")?;
        let shape = ops::moe::exchange::TransportShape {
            ranks: self.member.expert_parallel + self.member.attention_ranks,
            rank: self.member.union_rank,
            experts: experts.experts,
            // The rows the exchange moves are the routed tokens' hidden states, which a model
            // that returns several streams of them states apart from its forward's output.
            hidden: experts.hidden,
            max_tokens: u32::try_from(self.exchange_capacity())
                .context("more rows per rank than the exchange addresses")?,
            top: experts.top,
            dtype,
            device: device.0,
            multiprocessors,
            attention_ranks: self.member.attention_ranks,
        };
        Ok(shape)
    }

    /// What the expert transport of this member of an expert union takes of `device` of
    /// `multiprocessors` multiprocessors, for the division: what the exchange package of
    /// `kernels` states for the transport's shape, or `0` when the model's profile runs never
    /// loaded an `expert_exchange` module (for example, models using their own symmetric
    /// collectives instead of `collective::dispatch`/`combine`).
    pub(crate) fn transport_bytes(
        &self,
        (device, multiprocessors): (DeviceId, u32),
        model: &crate::package::PackageModel,
        kernels: &ops::Generation,
    ) -> Result<u64> {
        let shape = self.transport_shape((device, multiprocessors), model)?;
        let Some(module) = ops::moe::exchange::Transport::loaded_module(kernels, &shape)
            .context("the expert exchange's module")?
        else {
            return Ok(0);
        };
        ops::moe::exchange::Transport::footprint(&module, &shape)
            .context("the expert transport's footprint")
    }

    /// The expert union this rank is a member of: its members and this rank's place among them;
    /// `None` outside a union.
    pub(crate) fn union(&self) -> Option<(u32, u32)> {
        self.union.map(|members| (members, self.member.union_rank))
    }

    /// This rank's ordinal among the deployment's ranks.
    pub(crate) fn rank(&self) -> u32 {
        self.rank
    }

    /// This rank's primary device, if any.
    pub(crate) fn device(&self) -> Option<DeviceId> {
        self.devices.first().copied()
    }

    /// Compiles the range markers' stamp and clock modules for every device this runner serves
    /// from the kernel sources `sources` (`crate::profiling::markers::source`), returning `None`
    /// when it holds no device.
    ///
    /// # Errors
    ///
    /// Sources that hold no range markers, a compile job's failure, or a module the device does
    /// not load.
    pub(crate) fn compile_range_markers(
        &self,
        background: &Background,
        compiler: &crate::modules::kernels::Compiler,
        sources: &ops::compute::Sources,
    ) -> Result<Option<Vec<(DeviceId, crate::profiling::markers::Kernels)>>> {
        if self.devices.is_empty() {
            return Ok(None);
        }
        use crate::profiling::markers::{constants, source};

        let source = source(sources)?;
        let variants = [constants("stamp"), constants("clock")];
        let slot_ctx = crate::process::control::host::EpochContext::current();
        let compiled = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .devices
                .iter()
                .map(|&device| {
                    let source = &source;
                    let variants = &variants;
                    let slot_ctx = slot_ctx.clone();
                    background.spawn_scoped(std::thread::Builder::new(), scope, move |background| {
                        let _ctx = slot_ctx.enter();
                        let images = compiler.images(background, device, source, variants)?;
                        let kernels = crate::profiling::markers::Kernels {
                            stamp: Arc::clone(&images[0]),
                            clock: Arc::clone(&images[1]),
                        };
                        Ok::<_, anyhow::Error>((device, kernels))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .map_err(|error| anyhow::anyhow!("starting a range markers load: {error}"))?
                        .join()
                        .map_err(|_| anyhow::anyhow!("loading range markers panicked"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(Some(compiled))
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

    /// The rank's position in its worker group's member order (`member_order`), which names its
    /// part of the units of the session's regions at the Storage Server: the members of one
    /// position, in every group and replica, hold the same share of every unit.
    pub(crate) fn part(&self) -> u32 {
        self.member.position
    }

    /// Whether the rank is a member of a sequence split (Ulysses), of its whole model or of a
    /// block of it: such a member computes its share of a batch's rows, which its place decides
    /// (`layers::weights::ulysses::share`: a member past the batch's last row pads its share with
    /// zero rows), so its forward launches other kernels than another member's.
    /// The blocks of its model's declaration this rank holds, by name, each at its place: empty
    /// for a model that is one whole block.
    pub(crate) fn placed_blocks(&self) -> &BTreeMap<String, hlse::mesh::DeviceMesh> {
        &self.member.blocks
    }

    pub(crate) fn sequence_parallel(&self) -> bool {
        let splits =
            |mesh: &hlse::mesh::DeviceMesh| mesh.sequence.parts > 1 || mesh.gather.parts > 1;
        self.member.sequence.split.parts > 1 || self.member.blocks.values().any(splits)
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

    /// The model this rank's checkpoint holds, its weights reached through `weights` in the
    /// order the model's load asks for them. An update runs the same code, so what this function
    /// reads is exactly what a load of another checkpoint or another expert order would, and a
    /// meta load responds to the same weights' element types and extents without reading them.
    pub(crate) fn load_text(
        &self,
        background: &Background,
        weights: &dyn weights::RetainedWeights,
        experts: &ExpertOrder,
    ) -> Result<Arc<crate::package::PackageModel>> {
        let drafts = self.engine_config().speculative.num_speculative_tokens();
        self.load_drafting(background, weights, experts, drafts)
    }

    /// [`ModelRunner::load_text`] for a deployment that drafts `drafts` tokens a step: the model
    /// with its drafter for drafts above zero, and its state sized by them
    /// ([`ModelRunner::text_split`]). What a kernel generation of other drafts loads beside
    /// the serving model.
    pub(crate) fn load_drafting(
        &self,
        background: &Background,
        weights: &dyn weights::RetainedWeights,
        experts: &ExpertOrder,
        drafts: u32,
    ) -> Result<Arc<crate::package::PackageModel>> {
        self.opening(
            weights,
            experts,
            drafts,
            |modules, architecture, placement, loader, bracketed, drafts| {
                crate::package::load_with_format(
                    background,
                    modules,
                    architecture,
                    placement,
                    loader,
                    bracketed,
                    drafts,
                )
            },
        )
    }

    /// This rank's model opened over `weights` as [`ModelRunner::load_text`] opens it, without
    /// the probe of its shapes ([`crate::package::open_with_format`]): `weights` is asked for
    /// each weight the load asks for, in its order, at the cost of the model's open alone. What
    /// a plan of the rank's weights reads.
    pub(crate) fn open_text(
        &self,
        background: &Background,
        weights: &dyn weights::RetainedWeights,
        experts: &ExpertOrder,
    ) -> Result<crate::package::Opened> {
        let drafts = self.engine_config().speculative.num_speculative_tokens();
        self.opening(
            weights,
            experts,
            drafts,
            |modules, architecture, placement, loader, bracketed, drafts| {
                crate::package::open_with_format(
                    background,
                    modules,
                    architecture,
                    placement,
                    loader,
                    bracketed,
                    drafts,
                )
            },
        )
    }

    /// Calls `open` (a load or an open of the model) with this rank's modules, architecture,
    /// place, weight loader and speculation, as the rank's configuration states them.
    fn opening<T>(
        &self,
        weights: &dyn weights::RetainedWeights,
        experts: &ExpertOrder,
        drafts: u32,
        open: impl FnOnce(
            (&registry::Module, Option<&registry::Module>),
            &str,
            crate::package::Placement<'_>,
            &weights::CheckpointLoader<'_>,
            &[String],
            (u32, &hlse::progress::Acceptance),
        ) -> weights::Result<T>,
    ) -> Result<T> {
        let load = &self.engine_config().load;
        let load_format = load.format.as_str();
        let opened = Arc::new(self.checkpoint_read()?);

        // The model the deployment's module or a built-in package registers for the
        // checkpoint's architecture, opened at the rank's place in the
        // mesh. A model package serves the checkpoint as its export declares it stored, and no
        // other precision policy.
        let architecture = crate::package::architecture(opened.root())?;
        let split = self.member.text_split(drafts)?;
        // A model placed by its blocks opens at no place of its own and reads its place in each
        // block that holds the rank; a whole model opens at the rank's place along its group's
        // axis.
        let (mesh, unread) = match &self.declared {
            Some(declared) => (
                hlse::mesh::DeviceMesh::WHOLE,
                super::blocks::unread(declared, &self.engine_config().parallel.worker_groups)?,
            ),
            None => (
                crate::package::mesh(&split, self.union.is_some()),
                Vec::new(),
            ),
        };
        // The deployment's module and the built-in packages' module of the configuration's
        // generation, which the model's registries layer one over the other.
        let (builtins, package) = (
            &self.engine_config().builtins,
            self.engine_config().package.as_deref(),
        );
        let built = crate::package::module(builtins)?;
        let module = package.map(crate::package::module).transpose()?;
        if !crate::package::serves(&built, module.as_ref(), &opened, &architecture)? {
            bail!("no model package registers a model for {architecture}");
        }
        let loader = if load_format == "dummy" {
            weights::CheckpointLoader::new(&opened, weights, None)
        } else {
            crate::package::loader(&opened, weights)?
        };
        // How the model's verifications accept its drafts, with the synthetic rule's rate at
        // each depth of the drafts it loads for: the rule of the configuration this rank is
        // aimed at.
        let speculative = proto::config::SpeculativeConfig {
            num_speculative_tokens: Some(drafts),
            ..self.engine_config().speculative.clone()
        };
        let acceptance = crate::package::acceptance(&speculative);
        Ok(open(
            (&built, module.as_ref()),
            &architecture,
            (
                (&opened, load),
                mesh,
                (&self.member.blocks, &unread),
                (experts, self.engine_config().moe.redundant_experts),
            ),
            &loader,
            &crate::probes::Probing::module_functions_for(
                builtins,
                package,
                &Arc::new(crate::stats::Store::new()),
                &(Arc::new(registry::Unreachable) as Arc<dyn registry::Egress>),
            ),
            (drafts, &acceptance),
        )?)
    }

    /// The split this rank's causal language model loads at: its splits of the model and
    /// its share of the routed experts, as the deployment places the rank.
    ///
    /// # Errors
    ///
    /// A split whose rank lies outside its degree.
    pub(crate) fn text_split(&self) -> Result<Parallelism> {
        self.member
            .text_split(self.engine_config().speculative.num_speculative_tokens())
    }
}

/// What the main process reads of a rank to run it: its thread pools and its devices' build
/// targets.
impl ModelRunner {
    /// The threads of the process's host work (`worker_config.host_threads`): the deployment's,
    /// or half the CPUs the process may run on, at least one, the other half left to its
    /// workers', schedulers' and communicators' threads. The CPUs are those its affinity mask
    /// holds within its cgroup's CPU quota, as `std::thread::available_parallelism` reads them.
    ///
    /// # Errors
    ///
    /// A host that states no CPUs the process may run on, when the deployment states no budget.
    pub(crate) fn host_threads(&self) -> Result<NonZeroUsize> {
        host_threads(self.engine_config().worker.host_threads)
    }
}

/// The threads of the process's host work: `stated` (`worker_config.host_threads`), or half the
/// CPUs the process may run on, at least one ([`ModelRunner::host_threads`]).
///
/// # Errors
///
/// A host that states no CPUs the process may run on, when `stated` is none.
pub(crate) fn host_threads(stated: Option<NonZeroUsize>) -> Result<NonZeroUsize> {
    if let Some(threads) = stated {
        return Ok(threads);
    }
    let cpus = std::thread::available_parallelism()
        .context("reading the CPUs the process may run on for its host work")?;
    Ok(NonZeroUsize::new(cpus.get() / 2).unwrap_or(NonZeroUsize::MIN))
}

/// The members of the deployment's worker groups the main process of `launch` holds, in rank
/// order, each as its rank number in the deployment, the index of its worker group there, its
/// position in the group's rank list and the device that places it: every member of every worker
/// group the deployment places on the process's host (`EngineArgs::host`). A rank's number is its
/// place among the ranks of the deployment's groups in their order
/// (`WorkerGroupConfig::first_ranks`), whatever order the hosts hold them in, so the ranks of one
/// host need not be consecutive; it is what the rank meets the deployment's host group under and
/// what its storage scope names. The one rule of a text and a media deployment, and of the scopes
/// the process claims at its host's Storage Server.
///
/// # Errors
///
/// A rank on this host placed on a device that is not a CUDA device the process serves
/// (`EngineArgs::devices`), or a rank past what the protocol numbers.
pub(crate) fn members(launch: &EngineArgs) -> Result<Vec<(u32, usize, usize, DeviceId)>> {
    let groups = &launch.engine_config.parallel.worker_groups;
    let firsts = WorkerGroupConfig::first_ranks(groups);

    let mut members = Vec::new();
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
            members.push((number, index, position, DeviceId(device)));
        }
    }
    members.sort_unstable_by_key(|(number, ..)| *number);
    Ok(members)
}

/// The members of `group` in its member order, as indices into its rank list: the order its
/// `model` block lists them in, which assigns each its position along the group's axis and its
/// part of every unit (`docs/configuration.md`, the block table), or the group's own order for a
/// group that places no `model` block.
pub(crate) fn member_order(group: &WorkerGroupConfig) -> Vec<usize> {
    match group.blocks.get(proto::config::DEFAULT_BLOCK) {
        Some(block) if !block.ranks.is_empty() => block.ranks.clone(),
        _ => (0..group.ranks.len()).collect(),
    }
}

/// The member a runner's graphs state for member `rank` of a worker group of `ranks` members, as
/// `(rank, ranks)` (`crate::runner::graphs::Graphs::set_group`). A group of one member is no
/// partition (`hlse::mesh::Split::WHOLE`) and forms no communicator
/// (`process::ranks::group_over`), so its forwards state none, `(0, 0)`; a context that launches
/// refuses a split without a communicator.
pub(crate) fn member(rank: usize, ranks: usize) -> (u64, u64) {
    if ranks > 1 {
        (rank as u64, ranks as u64)
    } else {
        (0, 0)
    }
}

/// The weights identity of the separate drafter checkpoint (`speculative.model_dir`) when the
/// deployment speculates (`drafts > 0`), or `None` when no separate drafter is active (no drafts
/// or a model that drafts with its own checkpoint's drafter).
///
/// The digest covers the drafter directory's root configuration sidecars and every shard file's
/// [`weights::FileIdentity`] (`weights::Checkpoint::fingerprint`), reading only shard headers under normal
/// load formats and `config.json` alone under `load_format = "dummy"`. Binding it into
/// [`crate::batch::Numerics`] keeps cached draft blocks isolated when a generation update replaces
/// only `speculative.model` / `speculative.model_dir`, in both forward and rollback directions.
///
/// # Errors
///
/// A separate drafter checkpoint that does not open.
pub(crate) fn drafter_identity(
    drafts: u32,
    drafter: Option<&Path>,
    load_format: &str,
) -> Result<Option<storage::Key>> {
    let Some(directory) = drafter.filter(|_| drafts > 0) else {
        return Ok(None);
    };
    let checkpoint = if load_format == "dummy" {
        weights::Checkpoint::config_only(directory)
    } else {
        weights::Checkpoint::open(directory)
            .with_context(|| format!("opening the drafter checkpoint {}", directory.display()))?
    };
    Ok(Some(storage::Key(checkpoint.fingerprint()?)))
}

/// The checkpoint the model of a deployment of `config` reads: its model's checkpoint
/// (`model.model`, continuing `model.base` where it states one), with the drafter
/// `speculative.model_dir` states as a checkpoint of its own composed as its `drafter` component
/// and the weight adapter `model.lora_path` states fused into it ([`adapted`]); its configuration
/// alone under `load_format = "dummy"`, which reads no weight to fuse an adapter into. A rank
/// opens its model over it, the schedulers ask theirs what each request computes next, and the
/// request processors (`package::processor::Processors`) lower requests and state the
/// deployment's capabilities over it, so all three read the adapter's files (its student's
/// contract) beside the checkpoint's.
///
/// # Errors
///
/// A checkpoint or drafter that does not open or compose, or an adapter [`adapted`] refuses.
pub(crate) fn read_checkpoint(config: &proto::config::EngineConfig) -> Result<weights::Checkpoint> {
    let root = Path::new(&config.model.model);
    let base = config.model.base.as_deref().map(Path::new);
    let drafter = config.speculative.drafter();
    if config.load.format == "dummy" {
        return crate::package::config_checkpoint(root, drafter)
            .with_context(|| format!("opening the checkpoint {}", root.display()));
    }

    let opened = crate::package::open_checkpoint(root, base, drafter)
        .with_context(|| format!("opening the checkpoint {}", root.display()))?;
    match config.model.lora_path.as_deref() {
        None => Ok(opened),
        Some(directory) => adapted(opened, Path::new(directory), config).with_context(|| {
            format!(
                "fusing the weight adapter lora_path = {directory} into {}",
                root.display()
            )
        }),
    }
}

/// `checkpoint` with the weight adapter in `directory` (`model.lora_path`), opened using the
/// declarative [`hlse::model::AdapterFormat`] declared by the checkpoint's registered model
/// (`Model::adapter_format`), fused into the weights it edits so every read of an edited tensor
/// returns the adapted value (`weights::Checkpoint::attach`): a flat checkpoint's own shards, or
/// the one stage of a pipeline that holds every parameter the adapter edits. Where several stages
/// hold them (a release's networks of one architecture), the stage is the one the deployment's
/// worker groups read: a deployment places one of them.
///
/// The adapter's directory is presented beside the checkpoint's own (`package::host::Files`),
/// which is how the model reads the contract of the student the adapter is; a checkpoint that
/// states one of the adapter directory's files itself (a student export's contract) would be
/// served the adapter's in its place, and is refused.
///
/// # Errors
///
/// A model that declares no adapter format, an adapter that does not open or whose directory holds
/// no contract of the student it is (`AdapterFormat::contract`), a checkpoint that states a file
/// of the adapter's directory, no stage or several the deployment reads that hold what the adapter edits,
/// or a fusion the stage refuses (a delta of other extents, an assignment of a tensor it holds).
fn adapted(
    checkpoint: weights::Checkpoint,
    directory: &Path,
    config: &proto::config::EngineConfig,
) -> Result<weights::Checkpoint> {
    let built = crate::package::module(&config.builtins)?;
    let module = config
        .package
        .as_deref()
        .map(crate::package::module)
        .transpose()?;
    let format = crate::package::adapter_format((&built, module.as_ref()), &checkpoint)?
        .ok_or_else(|| {
            anyhow::anyhow!(
                "the registered model for {} declares no weight adapter format for lora_path",
                checkpoint.root().display()
            )
        })?;
    adapted_with_format(checkpoint, directory, &format, config)
}

/// Fuses the adapter in `directory` under a resolved `format` into `checkpoint`.
fn adapted_with_format(
    checkpoint: weights::Checkpoint,
    directory: &Path,
    format: &hlse::model::AdapterFormat,
    config: &proto::config::EngineConfig,
) -> Result<weights::Checkpoint> {
    let adapter = weights::Adapter::open(&weights::Source::Local(directory.to_path_buf()), format)?;

    // An adapter states the student it is (its contract, in the file its format names) beside
    // its container; without one the model would find no contract over the release and run the
    // student's weights on the release's own schedule.
    if !directory.join(&format.contract).is_file() {
        bail!(
            "the adapter's directory holds no {}, the contract of the student it is",
            format.contract
        );
    }

    // The files the adapter's directory presents over the checkpoint's root: its container is
    // read as the adapter, every other visible file in place of the checkpoint's own.
    let listed =
        std::fs::read_dir(directory).with_context(|| format!("listing {}", directory.display()))?;
    for entry in listed {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == format.file {
            continue;
        }
        if !entry.path().is_file() {
            continue;
        }
        if checkpoint.root().join(&name).exists() {
            bail!(
                "the checkpoint states {name} itself, which the adapter's directory states for \
                 the student it is: an adapter is fused into a release, not into an export"
            );
        }
    }

    if !checkpoint.is_pipeline() {
        return Ok(checkpoint.attach(adapter)?);
    }

    let holds = |stage: &str| {
        checkpoint
            .stage(stage)
            .is_ok_and(|stage| adapter.edited().all(|name| stage.tensor(name).is_some()))
    };
    let mut fits: Vec<String> = checkpoint
        .stages()
        .filter(|stage| holds(stage))
        .map(str::to_owned)
        .collect();
    if fits.len() > 1 {
        let unread = deployment_unread(config, checkpoint.root())?;
        fits.retain(|stage| !unread.contains(stage));
    }

    match fits.as_slice() {
        [stage] => Ok(checkpoint.attach_stage(stage, adapter)?),
        [] => bail!(
            "no stage of the checkpoint the deployment reads holds every parameter the adapter \
             edits (stages {:?})",
            checkpoint.stages().collect::<Vec<_>>()
        ),
        several => bail!(
            "the stages {several:?} the deployment reads each hold every parameter the adapter \
             edits; a deployment that fuses an adapter places one of them"
        ),
    }
}

/// The checkpoint components at `root` that no worker group of the deployment of `config` reads
/// (`super::blocks::unread`), by the blocks its model declares.
fn deployment_unread(config: &proto::config::EngineConfig, root: &Path) -> Result<Vec<String>> {
    let built = crate::package::module(&config.builtins)?;
    let module = config
        .package
        .as_deref()
        .map(crate::package::module)
        .transpose()?;
    let declared = crate::package::blocks(
        (&built, module.as_ref()),
        &weights::Checkpoint::config_only(root),
    )?;

    super::blocks::unread(&declared, &config.parallel.worker_groups)
}

impl ModelRunner {
    /// The checkpoint the deployment's model reads, with the drafter it states as a checkpoint
    /// of its own composed as its `drafter` component; its configuration alone under
    /// `load_format = "dummy"`.
    pub(crate) fn checkpoint_read(&self) -> Result<weights::Checkpoint> {
        read_checkpoint(self.engine_config())
    }

    /// The deployment's configuration of this rank's worker group.
    pub(super) fn worker_group(&self) -> Option<&WorkerGroupConfig> {
        self.engine_config()
            .parallel
            .worker_groups
            .iter()
            .find(|group| group.id.0 == self.group)
    }
}

/// This rank as a member of its worker group, the GPUs that hold one complete copy of the model,
/// one rank on each: its place along the group's tensor, pipeline and sequence degrees, its share
/// of the routed experts and its place in the node's expert union, as the build config fixes it
/// and the daemon's launch places it.
#[derive(Clone, Debug)]
pub(crate) struct Member {
    pub(super) tensor_parallel: u32,
    pub(super) tensor_rank: u32,
    /// The stages of a text group's pipeline, and this rank's stage.
    pub(super) pipeline_parallel: u32,
    pub(super) pipeline_rank: u32,
    /// A text group's Ulysses sequence split and this rank's member of it.
    pub(super) sequence: SequenceSplit,
    /// This rank's position in its worker group's member order (`member_order`): its place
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
    /// This rank's place in each block of its worker group that holds it, by the block's name,
    /// for a model placed by its blocks (`super::blocks::place`); empty for a model that is one
    /// whole block.
    pub(super) blocks: BTreeMap<String, hlse::mesh::DeviceMesh>,
}

impl Member {
    /// This rank as a member of its worker group as the build config fixes it, before
    /// `ModelRunner::ranks` places it in its worker group or the node's expert union.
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
            blocks: BTreeMap::new(),
        })
    }

    /// The split this rank's causal language model loads at, for a deployment that drafts
    /// `draft_tokens` tokens a step: its tensor, pipeline and sequence splits, its share of the
    /// expert union's experts, and, when expert parallelism shards its own group's experts,
    /// whole experts of its tensor-parallel group's slots.
    ///
    /// # Errors
    ///
    /// A split whose rank lies outside its degree.
    pub(super) fn text_split(&self, draft_tokens: u32) -> Result<Parallelism> {
        Ok(Parallelism {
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
pub(super) fn tier_refusal(prefill: &[u32], longest: u32) -> Option<String> {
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

/// The epoch of the engine `launch` starts beside when it starts an epoch update's target: one
/// that succeeds an engine of another epoch, which serves until the switch and exits once it
/// drained. Such a target loads, warms and settles its memory beside its predecessor before it
/// reports `Parked` (`crate::process::epoch::settle_warm`). `None` for a start of no predecessor
/// and for a standby ([`standby`]).
pub(crate) fn beside(launch: &EngineArgs) -> Option<u64> {
    launch
        .predecessor
        .as_ref()
        .filter(|predecessor| predecessor.epoch != launch.epoch)
        .map(|predecessor| predecessor.epoch)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hlse::model::{AdapterFormat, AdapterRole, AdapterRule};
    use nn_testing::{encode, write_file};
    use weights::DType;

    use super::adapted_with_format;

    /// A declarative test adapter container format.
    fn test_adapter_format() -> AdapterFormat {
        let rule = |suffix: &str, leaf: &str, role: AdapterRole| AdapterRule {
            suffix: suffix.to_owned(),
            leaf: leaf.to_owned(),
            role,
        };
        AdapterFormat {
            format: "test-lora-v1".to_owned(),
            file: "adapter_model.safetensors".to_owned(),
            contract: "contract.json".to_owned(),
            rules: vec![
                rule(".lora_A.weight", "weight", AdapterRole::Down),
                rule(".lora_B.weight", "weight", AdapterRole::Up),
                rule(".diff_b", "bias", AdapterRole::Diff),
                rule(".diff", "weight", AdapterRole::Diff),
                rule(".set_weight", "weight", AdapterRole::Assign),
            ],
            low_rank_key: "low_rank_tensors".to_owned(),
            diff_key: "diff_tensors".to_owned(),
            assigned_key: "set_weight_tensors".to_owned(),
            rank_key: Some("rank".to_owned()),
        }
    }

    /// A deployment whose checkpoint is the one at `model` and whose weight adapter
    /// (`lora_path`) is the one in `adapter`.
    fn deployment(model: &Path, adapter: &Path) -> proto::config::EngineConfig {
        let mut config = testkit::serving::launch().engine_config;
        config.model.model = model.to_string_lossy().into_owned();
        config.model.lora_path = Some(adapter.to_string_lossy().into_owned());
        config.load.format = "safetensors".to_owned();
        config
    }

    /// Writes the BF16 safetensors file `path` of `tensors`, stating `metadata`.
    fn shard(path: &Path, metadata: &[(&str, &str)], tensors: &[(&str, &[usize], &[f32])]) {
        let stored: Vec<(&str, DType, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(name, shape, values)| {
                (
                    *name,
                    DType::BF16,
                    shape.to_vec(),
                    encode(DType::BF16, values),
                )
            })
            .collect();
        write_file(path, metadata, &stored);
    }

    /// A flat checkpoint of one `[2, 3]` projection and an untouched vector, and a rank-one
    /// adapter of the projection whose down factor has `inputs` columns.
    fn checkpoint_and_adapter(inputs: usize) -> (tempfile::TempDir, tempfile::TempDir) {
        let model = tempfile::tempdir().unwrap();
        std::fs::write(
            model.path().join("config.json"),
            r#"{"architectures":["TestForCausalLM"]}"#,
        )
        .unwrap();
        shard(
            &model.path().join("model.safetensors"),
            &[],
            &[
                ("proj.weight", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                ("other.weight", &[2], &[7.0, 8.0]),
            ],
        );

        // The adapter beside the contract of the student it is, which the model reads.
        let adapter = tempfile::tempdir().unwrap();
        std::fs::write(adapter.path().join("contract.json"), "{}").unwrap();
        let down: Vec<f32> = (1..=inputs).map(|value| value as f32).collect();
        shard(
            &adapter.path().join("adapter_model.safetensors"),
            &[
                ("format", "test-lora-v1"),
                ("low_rank_tensors", "2"),
                ("diff_tensors", "0"),
                ("set_weight_tensors", "0"),
                ("rank", "1"),
            ],
            &[
                ("proj.lora_A.weight", &[1, inputs], &down),
                ("proj.lora_B.weight", &[2, 1], &[0.5, -1.0]),
            ],
        );
        (model, adapter)
    }

    /// The BF16 values a read of `name` returns from `checkpoint`.
    fn read(checkpoint: &weights::Checkpoint, name: &str) -> Vec<f32> {
        ops::values::decode(DType::BF16, &checkpoint.read(name).unwrap()).unwrap()
    }

    /// A deployment that states a weight adapter reads its checkpoint with the adapter fused:
    /// an edited weight is the base plus the product of the adapter's factors, every other
    /// weight as stored; an adapter whose factors do not match the weight they edit refuses the
    /// load rather than serving the base weights.
    #[test]
    fn a_deployment_reads_its_checkpoint_with_its_weight_adapter_fused() {
        let format = test_adapter_format();
        let (model, adapter) = checkpoint_and_adapter(3);
        let config = deployment(model.path(), adapter.path());
        let opened = weights::Checkpoint::open(model.path()).unwrap();
        let checkpoint = adapted_with_format(opened, adapter.path(), &format, &config).unwrap();

        // `W + up @ down`: [1, 2, 3] scaled by 0.5 and by -1, added to each row.
        assert_eq!(
            read(&checkpoint, "proj.weight"),
            [1.5, 3.0, 4.5, 3.0, 3.0, 3.0]
        );
        assert_eq!(read(&checkpoint, "other.weight"), [7.0, 8.0]);

        // A down factor of four inputs edits a weight of three.
        let (model, adapter) = checkpoint_and_adapter(4);
        let config = deployment(model.path(), adapter.path());
        let opened = weights::Checkpoint::open(model.path()).unwrap();
        assert!(
            adapted_with_format(opened, adapter.path(), &format, &config).is_err(),
            "an adapter of other extents is refused at load"
        );
    }

    /// An adapter directory that holds its container and another file but not the contract its
    /// format names is refused: the model would otherwise run the student's weights on the
    /// release's own schedule.
    #[test]
    fn an_adapter_without_the_contract_of_its_student_is_refused() {
        let format = test_adapter_format();
        let (model, adapter) = checkpoint_and_adapter(3);
        std::fs::remove_file(adapter.path().join(&format.contract)).unwrap();
        std::fs::write(adapter.path().join("provenance.json"), "{}").unwrap();
        let config = deployment(model.path(), adapter.path());
        let opened = weights::Checkpoint::open(model.path()).unwrap();

        let Err(refused) = adapted_with_format(opened, adapter.path(), &format, &config) else {
            panic!("an adapter without its contract is refused");
        };
        assert!(
            refused.to_string().contains("contract.json"),
            "the refusal names the missing contract: {refused}"
        );
    }
}
