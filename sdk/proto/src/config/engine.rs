//! Model, parallelism, engine-wide configuration, layout, and process launch arguments.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::device::{
    CompileConfig, CudaGraphConfig, DEFAULT_REPORT_PERIOD, DeviceConfig, DeviceKind, GraphOptions,
    MoeConfig, Package, ShadowBounds, WorkerConfig,
};
use super::media::{MediaConfig, VideoConfig};
use super::serving::{
    ContextKind, DEFAULT_BLOCK_SIZE, DEFAULT_BOUNDARY_INTERVAL, DEFAULT_CHECKPOINT_INTERVAL,
    DEFAULT_LEASE, DEFAULT_PREFETCH_TIMEOUT_BASE, DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN,
    KvCacheConfig, KvEventsConfig, LoadConfig, ProfilingConfig, SpeculativeConfig, WriteProtection,
};
use super::values::{self, positive};
use super::worker_group::{WorkerGroupConfig, WorkerGroupRole};
use crate::request::wire::Predecessor;
use crate::request::{PrefixCacheDtype, StandbyStorage};

/// Declarative scheduling options (`scheduler_config`) stated in a package's configuration.
///
/// Contains only the options an operator can state in configuration; runtime values resolved from
/// other configuration sections and the workers' captured buckets live on [`SchedulerConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct SchedulerOptions {
    /// Waiting requests, and finished ones with undelivered events, before
    /// a submission is refused as overloaded; unbounded when unset.
    #[reload(step)]
    pub max_queued_requests: Option<NonZeroUsize>,
    /// Prompt tokens one request prefills in one step, the scheduling policy's
    /// `chunked_prefill_size` argument; unset, the policy package's manifest declares it
    /// (`[parameters]`), which is its one source. Token models only.
    #[reload(step)]
    pub chunked_prefill_size: Option<NonZeroUsize>,
    /// Calls assembled into one forward batch; once resolved, the largest bucket of the ranks'
    /// buckets, which is what the workers accept.
    #[reload(step)]
    pub max_batch: NonZeroUsize,
    /// The fuel (wasmtime's count of executed instructions) of each call into the deployment's
    /// schedule; a call that runs past it is the package's fault. Takes effect at the next step
    /// ([`Tuning`]).
    #[reload(step)]
    pub schedule_fuel: NonZeroU64,
    /// How long a running request that waits for no transfer may go without progressing before
    /// the scheduler ends it as starved.
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub starvation_timeout: Duration,
    /// The smallest prefix-hit deepening worth fetching from another tier, in tokens: a shorter
    /// hit is computed faster than it is fetched.
    #[reload(step)]
    pub prefetch_min_tokens: u32,
}

impl Default for SchedulerOptions {
    fn default() -> Self {
        Self {
            max_queued_requests: None,
            chunked_prefill_size: None,
            max_batch: positive(DEFAULT_MAX_BATCH),
            schedule_fuel: DEFAULT_SCHEDULE_FUEL,
            starvation_timeout: DEFAULT_STARVATION_TIMEOUT,
            prefetch_min_tokens: DEFAULT_PREFETCH_MIN_TOKENS,
        }
    }
}

impl From<SchedulerOptions> for SchedulerConfig {
    fn from(options: SchedulerOptions) -> Self {
        Self {
            max_queued_requests: options.max_queued_requests,
            chunked_prefill_size: options.chunked_prefill_size,
            max_batch: options.max_batch,
            schedule_fuel: options.schedule_fuel,
            starvation_timeout: options.starvation_timeout,
            prefetch_min_tokens: options.prefetch_min_tokens,
            ..Self::default()
        }
    }
}

impl From<&SchedulerConfig> for SchedulerOptions {
    fn from(config: &SchedulerConfig) -> Self {
        Self {
            max_queued_requests: config.max_queued_requests,
            chunked_prefill_size: config.chunked_prefill_size,
            max_batch: config.max_batch,
            schedule_fuel: config.schedule_fuel,
            starvation_timeout: config.starvation_timeout,
            prefetch_min_tokens: config.prefetch_min_tokens,
        }
    }
}

/// How a change of `mem_fraction_static` from `previous` to `next` takes effect: a lower share
/// in the serving engines, which give back what it leaves no room for (`step`); a higher one, and
/// a start, as a new epoch, whose ranks divide the larger share.
pub fn fraction_effect(previous: Option<&f64>, next: &f64) -> crate::reload::Effect {
    match previous {
        Some(previous) if next <= previous => crate::reload::Effect::Step,
        _ => crate::reload::Effect::Epoch,
    }
}

/// How a change of `max_num_batched_tokens` from `previous` to `next` takes effect: a budget no
/// wider takes effect at each scheduler's next step (`step`), within the prefill tiers the
/// serving epoch captured for its own budget; a wider one, an unset one after a stated one (the
/// longest sequence), and a start take a new epoch, whose ranks capture the prefill tiers the
/// wider budget reaches (`graph_buckets`).
pub fn budget_effect(
    previous: Option<&Option<NonZeroUsize>>,
    next: &Option<NonZeroUsize>,
) -> crate::reload::Effect {
    // An unset budget admits up to the longest sequence: the widest of all.
    let width = |budget: &Option<NonZeroUsize>| budget.map_or(usize::MAX, NonZeroUsize::get);
    match previous {
        Some(previous) if width(next) <= width(previous) => crate::reload::Effect::Step,
        _ => crate::reload::Effect::Epoch,
    }
}

/// How a change of `worker_groups` from `previous` to `next` takes effect: at the next step when
/// the groups differ only in their queue depths and in lowered per-group GPU shares (as
/// [`fraction_effect`]); otherwise, and at a start, as a new epoch.
pub fn worker_groups_effect(
    previous: Option<&[WorkerGroupConfig]>,
    next: &[WorkerGroupConfig],
) -> crate::reload::Effect {
    let layout = |groups: &[WorkerGroupConfig]| -> Vec<WorkerGroupConfig> {
        groups
            .iter()
            .cloned()
            .map(|mut group| {
                group.queue_depth = 0;
                group.mem_fraction_static = None;
                group
            })
            .collect()
    };
    let Some(previous) = previous else {
        return crate::reload::Effect::Epoch;
    };
    if previous.len() != next.len() {
        return crate::reload::Effect::Epoch;
    }
    let lowered = previous.iter().zip(next.iter()).all(|(before, after)| {
        match (before.mem_fraction_static, after.mem_fraction_static) {
            (Some(before), Some(after)) => after <= before,
            (None, None) => true,
            _ => false,
        }
    });
    if lowered && layout(previous) == layout(next) {
        crate::reload::Effect::Step
    } else {
        crate::reload::Effect::Epoch
    }
}

/// How a change of [`ParallelConfig`] takes effect: `Step` when only worker-group queue depths or
/// lowered per-group GPU shares changed, and `Epoch` otherwise.
fn parallel_effect(
    previous: Option<&ParallelConfig>,
    next: &ParallelConfig,
) -> crate::reload::Effect {
    let Some(previous) = previous else {
        return crate::reload::Effect::Epoch;
    };
    if previous.tensor_parallel_size != next.tensor_parallel_size
        || previous.data_parallel_size != next.data_parallel_size
        || previous.engine_host != next.engine_host
    {
        return crate::reload::Effect::Epoch;
    }
    worker_groups_effect(Some(&previous.worker_groups), &next.worker_groups)
}

/// Default maximum calls selected by one generation scheduling pass.
pub const DEFAULT_MAX_BATCH: usize = 128;
/// Default token budget for one generation scheduling pass.
pub const DEFAULT_MAX_NUM_BATCHED_TOKENS: usize = 8192;
/// Default maximum number of concurrently running requests.
pub const DEFAULT_MAX_RUNNING_REQUESTS: usize = 128;

/// Admission and batching (`scheduler_config`), and the limits a scheduler runs with once the
/// engine resolved them.
///
/// The section states the waiting queue, the prefill chunk and the batch; the scheduling policy
/// is the policy package's scheduling program (`[programs.<name>]`). When the
/// engine starts a scheduler it resolves the rest from the configuration and the ranks' captured
/// buckets ([`SchedulerConfig::of`]): those fields are never read from a configuration file and
/// never written to one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct SchedulerConfig {
    /// Waiting requests, and finished ones with undelivered events, before
    /// a submission is refused as overloaded; unbounded when unset.
    #[reload(step)]
    pub max_queued_requests: Option<NonZeroUsize>,
    /// Prompt tokens one request prefills in one step, the scheduling policy's
    /// `chunked_prefill_size` argument; unset, the policy package's manifest declares it
    /// (`[parameters]`), which is its one source. Token models only.
    #[reload(step)]
    pub chunked_prefill_size: Option<NonZeroUsize>,
    /// Calls assembled into one forward batch; once resolved, the largest bucket of the ranks'
    /// buckets, which is what the workers accept.
    #[reload(step)]
    pub max_batch: NonZeroUsize,
    /// Token budget of one generation scheduling pass, resolved: the configuration's
    /// `max_num_batched_tokens`, or what the ranks' buckets bound a step to. Each selected call is
    /// charged its token work, which for a denoising call covers its latent units and guidance
    /// branches.
    #[serde(skip)]
    #[reload(epoch)]
    pub max_num_batched_tokens: usize,
    /// Maximum concurrently running requests, token and media together, resolved from the
    /// configuration's `max_running_requests`.
    #[serde(skip)]
    #[reload(epoch)]
    pub max_running_requests: usize,
    /// The most draft tokens a verification carries per request
    /// (`speculative_config.num_draft_tokens`); zero when the deployment does not speculate.
    #[serde(skip)]
    #[reload(generation)]
    pub draft_tokens: usize,
    /// The fuel (wasmtime's count of executed instructions) of each call into the deployment's
    /// schedule; a call that runs past it is the package's fault. Takes effect at the next step
    /// ([`Tuning`]).
    #[reload(step)]
    pub schedule_fuel: NonZeroU64,
    /// How long a running request that waits for no transfer may go without progressing before
    /// the scheduler ends it as starved.
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub starvation_timeout: Duration,
    /// The smallest prefix-hit deepening worth fetching from another tier, in tokens: a shorter
    /// hit is computed faster than it is fetched.
    #[reload(step)]
    pub prefetch_min_tokens: u32,
    /// The tokens of the deployment's KV page, resolved from `kv_cache_config.block_size`
    /// ([`KvCacheConfig::block_tokens`]): the block a class whose blocks hold no tokens is counted
    /// in.
    #[serde(skip)]
    #[reload(epoch)]
    pub block_tokens: u32,
    /// The time a copy may take whatever its size, resolved from
    /// `kv_cache_config.prefetch_timeout_base`.
    #[serde(skip)]
    #[reload(step)]
    pub prefetch_timeout_base: Duration,
    /// The time a copy may take for every 1024 tokens it moves, resolved from
    /// `kv_cache_config.prefetch_timeout_per_ki_token`.
    #[serde(skip)]
    #[reload(step)]
    pub prefetch_timeout_per_ki_token: Duration,
    /// How often the scheduler reports its statistics, resolved from
    /// `worker_config.report_period`, which each step's snapshot carries ([`Tuning`]).
    #[serde(skip)]
    #[reload(step)]
    pub report_period: Duration,
    /// How long a handoff's lend lasts at most, resolved from `kv_cache_config.lease`.
    #[serde(skip)]
    #[reload(step)]
    pub lease: Duration,
    /// The TCP endpoint of the Storage Server of the scheduler's host, which a handoff's lend
    /// names and by which an import tells a lend of this host's pool; `None` for a server that
    /// listens on none. Resolved from the engine's launch.
    #[serde(skip)]
    #[reload(epoch)]
    pub storage: Option<String>,
}

/// The fuel of one call into the deployment's schedule when the deployment states none
/// (`scheduler_config.schedule_fuel`): far above what a schedule's `pick` of a step over a
/// thousand running requests consumes, and a bound on a call that never returns.
pub const DEFAULT_SCHEDULE_FUEL: NonZeroU64 = match NonZeroU64::new(10_000_000) {
    Some(fuel) => fuel,
    None => NonZeroU64::MIN,
};

/// The starvation bound when the deployment states none (`scheduler_config.starvation_timeout`):
/// 30 seconds, past which a starved request is better refused than kept.
pub const DEFAULT_STARVATION_TIMEOUT: Duration = Duration::from_secs(30);

/// The smallest prefetch worth its copy when the deployment states none
/// (`scheduler_config.prefetch_min_tokens`).
pub const DEFAULT_PREFETCH_MIN_TOKENS: u32 = 256;

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_queued_requests: None,
            chunked_prefill_size: None,
            max_batch: positive(DEFAULT_MAX_BATCH),
            max_num_batched_tokens: DEFAULT_MAX_NUM_BATCHED_TOKENS,
            max_running_requests: DEFAULT_MAX_RUNNING_REQUESTS,
            draft_tokens: 0,
            schedule_fuel: DEFAULT_SCHEDULE_FUEL,
            starvation_timeout: DEFAULT_STARVATION_TIMEOUT,
            prefetch_min_tokens: DEFAULT_PREFETCH_MIN_TOKENS,
            block_tokens: DEFAULT_BLOCK_SIZE,
            prefetch_timeout_base: DEFAULT_PREFETCH_TIMEOUT_BASE,
            prefetch_timeout_per_ki_token: DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN,
            report_period: DEFAULT_REPORT_PERIOD,
            lease: DEFAULT_LEASE,
            storage: None,
        }
    }
}

impl SchedulerConfig {
    /// How long a copy of `tokens` tokens may take before the scheduler gives it up: `base`, plus
    /// `per_ki_token` for every 1024 tokens.
    pub fn copy_timeout_for(base: Duration, per_ki_token: Duration, tokens: u32) -> Duration {
        let share = per_ki_token.saturating_mul(tokens) / 1024;
        base.saturating_add(share)
    }

    /// How long a copy of `tokens` tokens may take before the scheduler gives it up:
    /// `prefetch_timeout_base`, and `prefetch_timeout_per_ki_token` for every 1024 tokens.
    pub fn copy_timeout(&self, tokens: u32) -> Duration {
        Self::copy_timeout_for(
            self.prefetch_timeout_base,
            self.prefetch_timeout_per_ki_token,
            tokens,
        )
    }
}

impl SchedulerConfig {
    /// The limits of a scheduler of `engine` whose ranks' captured buckets bound a step to
    /// `max_batch` calls and `max_num_batched_tokens` tokens.
    ///
    /// The rest is the configuration's: its running requests, its waiting queue and the prefill
    /// chunk it states (the policy package's own when it states none), the drafter's tokens, the
    /// KV cache's copy timeouts and the workers' report period.
    pub fn of(engine: &EngineConfig, max_batch: usize, max_num_batched_tokens: usize) -> Self {
        Self {
            max_queued_requests: engine.scheduler.max_queued_requests,
            chunked_prefill_size: engine.scheduler.chunked_prefill_size,
            max_batch: positive(max_batch),
            max_num_batched_tokens,
            max_running_requests: engine.max_running_requests.get(),
            draft_tokens: engine.speculative.num_draft_tokens as usize,
            schedule_fuel: engine.scheduler.schedule_fuel,
            starvation_timeout: engine.scheduler.starvation_timeout,
            prefetch_min_tokens: engine.scheduler.prefetch_min_tokens,
            block_tokens: engine.kv_cache.block_tokens(),
            prefetch_timeout_base: engine.kv_cache.prefetch_timeout_base,
            prefetch_timeout_per_ki_token: engine.kv_cache.prefetch_timeout_per_ki_token,
            report_period: engine.worker.report_period,
            lease: engine.kv_cache.lease,
            storage: engine.scheduler.storage.clone(),
        }
    }
}

/// The model an epoch serves, and how its parameters are represented.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// The local directory of the checkpoint the engines open: the leader resolves the
    /// configured `model` or `model_dir` to it before it launches them. Until then (an options
    /// table's engine configuration), the model as the options state it.
    pub model: String,
    /// The root file the leader classified the checkpoint by
    /// ([`crate::checkpoint::RootFile::of`]), which states its format; `None` until it resolved
    /// the checkpoint.
    #[serde(default)]
    pub root: Option<crate::checkpoint::RootFile>,
    /// The sources the checkpoint, its adapter and its base were resolved to, each locked at the
    /// commit the resolution read ([`crate::checkpoint::Locks`]): the identity of the weights the
    /// launch serves. A drafter released as a checkpoint of its own is a kernel generation's
    /// option, which an epoch's generations change, so its lock is the revision's alone and its
    /// directory is `speculative.model_dir`.
    #[serde(default)]
    pub locks: crate::checkpoint::Locks,
    /// The local snapshot of the base release the checkpoint continues, whose directories it
    /// omits; `None` for a checkpoint that holds every directory. The leader resolves it when it
    /// reads the checkpoint, and an engine opens the checkpoint and its base as one.
    pub base: Option<String>,
    /// The directory of the weight adapter fused into the checkpoint at load (`lora_path`): the
    /// adapter beside the contract of the student it is, from which the model family reads the
    /// module it edits, and every request of the deployment is served by the adapted weights;
    /// `None` serves the checkpoint as it is.
    pub lora_path: Option<String>,
    /// Longest sequence a request may reach, in tokens: the configured `max_model_len`, else
    /// what the model's files allow. The options state only the configured one (zero when
    /// unset); the leader resolves it when it reads the checkpoint.
    pub max_model_len: u32,
    /// Element type of parameters and activations.
    pub dtype: crate::request::ModelDtype,
    /// The model's generation requirements, which the engine intersects with its workers'
    /// capacities. The rest of the fields below are read from the checkpoint as well: they keep
    /// their defaults until the leader, and then the engine process, read it.
    pub generation_limits: crate::request::GenerationLimits,
    pub bos: u32,
    /// Every end-of-sequence token, the primary one first.
    pub eos: Vec<u32>,
}

impl ModelConfig {
    /// Whether `other` processes requests as this model does: the same generation limits,
    /// control tokens and context length, read from the checkpoint.
    pub fn processes_as(&self, other: &Self) -> bool {
        self.generation_limits == other.generation_limits
            && self.bos == other.bos
            && self.eos == other.eos
            && self.max_model_len == other.max_model_len
    }
}

/// How an epoch's ranks divide the model and the requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParallelConfig {
    /// Tensor-parallel workers of each scheduler's group when no deployment file is given.
    pub tensor_parallel_size: NonZeroUsize,
    /// Schedulers, each with its own KV cache and worker groups.
    pub data_parallel_size: NonZeroUsize,
    /// The host whose engine processes serve requests, where a rank without a host runs.
    pub engine_host: String,
    /// The worker groups: the deployment file's, placed on their hosts, or the command line's
    /// shorthand ([`WorkerGroupConfig::shorthand`]).
    pub worker_groups: Vec<WorkerGroupConfig>,
}

/// Everything an epoch's engine processes are built from.
///
/// The leader daemon resolves it once from the serving options and hands the same value to every
/// engine process of the epoch. [`crate::reload::Reload`] is the single authoritative
/// classification of how each field change takes effect ([`EngineConfig::requires_epoch`]);
/// [`EngineConfig::build_part`] hashes the fields that can build a new epoch into a deterministic
/// build identity ([`BuildPart::identity`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// The build the epoch's engines run: the engine build of the daemon image that started them
    /// ([`crate::ENGINE_BUILD`]) with the lock of the compile environment its sysroot holds
    /// (`compile::sysroot::engine_build`), which every engine reports at its hello. Where the
    /// sysroot lies is no part of it. A daemon that moved to an image of another build, or to a
    /// sysroot that locks another compile environment, serves the epoch on, and its next update
    /// is an epoch, whose engines it starts from its own image (`docs/admin.md`, Updates).
    #[reload(epoch)]
    pub executable: String,
    /// The model and its numerical representation.
    #[reload(epoch)]
    pub model: ModelConfig,
    /// The ranks' division of the model and the requests.
    #[reload(by = parallel_effect)]
    pub parallel: ParallelConfig,
    /// Concurrently running requests: the request slots every rank holds, or the fewer its share
    /// of its GPU holds.
    #[reload(epoch)]
    pub max_running_requests: NonZeroUsize,
    /// Token work admitted in one scheduling step; the engine's default when unset. It bounds
    /// the prefill tiers the ranks capture, so a wider budget takes a new epoch
    /// ([`budget_effect`]).
    #[reload(by = budget_effect)]
    pub max_num_batched_tokens: Option<NonZeroUsize>,
    /// The most likely tokens a request may ask for at a generated or a prompt position
    /// (`top_logprobs`, `prompt_logprobs`): every sampling graph computes this many for each row
    /// it samples, so it is a property of the captured graphs and a request asking for more is
    /// refused. Zero reports no candidate.
    #[reload(generation)]
    pub max_logprobs: u32,
    #[reload(fields)]
    pub device: DeviceConfig,
    #[reload(fields)]
    pub scheduler: SchedulerConfig,
    #[reload(daemon)]
    pub media: MediaConfig,
    /// Each rank's share of its device's storage.
    #[reload(by = fraction_effect)]
    pub mem_fraction_static: f64,
    #[reload(epoch)]
    pub load: LoadConfig,
    #[reload(fields)]
    pub kv_cache: KvCacheConfig,
    #[reload(fields)]
    pub moe: MoeConfig,
    #[reload(generation)]
    pub cuda_graph: CudaGraphConfig,
    /// The compile cache each engine process compiles and finds its modules through, read at
    /// the process's start.
    #[serde(default)]
    #[reload(epoch)]
    pub compile: CompileConfig,
    #[reload(fields)]
    pub worker: WorkerConfig,
    #[reload(fields)]
    pub speculative: SpeculativeConfig,
    #[reload(epoch)]
    pub video: VideoConfig,
    /// The options the deployment states for its model's processor (`mm_processor_kwargs`).
    /// They bind the processor to the deployment, which sizes the requests it admits and the
    /// largest ones an engine profiles at its start by them, so a change builds a new epoch.
    #[serde(default)]
    #[reload(epoch)]
    pub processor_options: serde_json::Map<String, serde_json::Value>,
    /// How the model's processors render and parse chat requests (`chat_config`), as they read
    /// it (`hlse::checkpoint::Checkpoint::chat`): the template as its text, which the leader
    /// reads from a template file as the configuration resolves. Each processor reads it as it
    /// opens, so a change builds a new epoch.
    #[serde(default)]
    #[reload(epoch)]
    pub chat: hlse::processor::ChatOptions,
    #[reload(fields)]
    pub profiling: ProfilingConfig,
    /// The KV events the schedulers publish, a step value ([`Tuning::kv_events`]).
    #[reload(fields)]
    pub kv_events: KvEventsConfig,
    /// The deployment's root package, when it depends on the interface crate: the base builds
    /// it into the deployment's module, and a model the module registers for the checkpoint's
    /// architecture serves in place of the engine's own family of it. `None` serves the engine's
    /// families alone.
    #[serde(default)]
    #[reload(generation)]
    pub package: Option<Package>,
    /// The built-in packages (`hlse-builtins`: the model families, layers, kernels,
    /// protocols, schedules, runner and probes every deployment is served with), as the engines
    /// build them from the HLSE source tree the executable was built from. Its digest covers
    /// every path package it depends on, so an edit of a built-in kernel or model is a change of
    /// a module, which a kernel generation takes like a change of the deployment's package. A
    /// record an executable that compiled its built-in packages in wrote names none (the empty
    /// package), which differs from every package read from a source tree.
    #[serde(default)]
    #[reload(generation)]
    pub builtins: Package,
}

impl EngineConfig {
    /// Whether `moe_config.expert_parallel` shards the routed experts over an expert union,
    /// whose ranks exchange tokens at every expert layer and so run in one engine: the
    /// deployment's dedicated expert workers (a group of role `experts`) and the ranks that
    /// route tokens to them, or several schedulers of one rank each (`data_parallel_size` above
    /// one). Otherwise the flag shards each serving group's experts over the group's own
    /// tensor-parallel ranks, whose every rank holds every token: no token moves between
    /// groups, so their schedulers are independent replicas, as without the flag.
    pub fn expert_union(&self) -> bool {
        let groups = &self.parallel.worker_groups;
        let dedicated = groups
            .iter()
            .any(|group| group.role == WorkerGroupRole::Experts);
        let single_ranks = groups
            .iter()
            .filter(|group| group.role.serves_requests())
            .all(|group| group.ranks.len() == 1);
        self.moe.expert_parallel
            && (dedicated || (self.parallel.data_parallel_size.get() > 1 && single_ranks))
    }

    /// Whether moving an engine from `self` to `next` requires starting a new epoch, according
    /// to the single authoritative [`crate::reload::Reload`] classification on [`EngineConfig`].
    ///
    /// Directional options (`kv_cache.prefix_caching`, `kv_cache.host_tier`,
    /// `mem_fraction_static`, and per-group `queue_depth` / lowered `mem_fraction_static`) are
    /// classified in place (`Effect::Step`) when switched off or lowered, and as `Effect::Epoch`
    /// only when switched on or raised.
    pub fn requires_epoch(&self, next: &Self) -> bool {
        crate::reload::Effects::of(&crate::reload::changes(Some(self), next))
            .has(crate::reload::Effect::Epoch)
    }

    /// The part of this configuration that can build an epoch ([`BuildPart`]), hashed into a
    /// target's build identity ([`BuildPart::identity`]).
    ///
    /// Every field of [`EngineConfig`] whose [`crate::reload::Reload`] classification can yield
    /// [`crate::reload::Effect::Epoch`] is included here, and the destructuring is exhaustive so
    /// adding a field forces classification. To decide whether a transition from one
    /// [`EngineConfig`] to another requires a new epoch (respecting directional switches such as
    /// `kv_cache.prefix_caching`, `kv_cache.host_tier`, and `mem_fraction_static`), call
    /// [`Self::requires_epoch`].
    pub fn build_part(&self) -> BuildPart<'_> {
        let Self {
            executable,
            model,
            parallel,
            max_running_requests,
            max_num_batched_tokens,
            max_logprobs: _,
            device,
            scheduler: _,
            media: _,
            mem_fraction_static,
            load,
            kv_cache,
            moe,
            cuda_graph: _,
            compile,
            worker,
            speculative,
            video,
            processor_options,
            chat,
            profiling,
            kv_events: _,
            // The deployment's root crate and the built-in packages: a generation captures its
            // graphs with the model and kernels their modules register.
            package: _,
            builtins: _,
        } = self;
        let MoeConfig {
            expert_parallel,
            beside_rows,
            expert_order: _,
        } = moe;
        let WorkerConfig {
            watchdog_timeout: _,
            join_timeout: _,
            compare_timeout: _,
            shadow: _,
            standby,
            standby_storage,
            report_period: _,
            copy_budget: _,
            host_threads,
            host_queue_depth,
            device_check,
        } = worker;
        let KvCacheConfig {
            arena_bytes,
            block_size,
            dtype,
            dtypes,
            prefix_caching,
            host_tier,
            host_ratio,
            host_gib,
            mooncake,
            boundary_interval: _,
            prefetch_timeout_base: _,
            prefetch_timeout_per_ki_token: _,
            lease: _,
            write_protection,
            mutable_fraction,
            checkpoint_interval: _,
        } = kv_cache;
        let DeviceConfig {
            device,
            devices,
            worker_hosts,
            queue_depth: _,
        } = device;
        let SpeculativeConfig {
            num_draft_tokens: _,
            rejection_sample_method: _,
            draft_sample_method: _,
            synthetic_acceptance_length: _,
            // The drafter's checkpoint: a generation loads the model again with its weights.
            model: _,
            model_dir: _,
        } = speculative;
        let ProfilingConfig {
            nvtx_ranges: _,
            kernel_records: _,
            span_window: _,
            counters,
        } = profiling;
        BuildPart {
            executable,
            model,
            parallel,
            max_running_requests: *max_running_requests,
            max_num_batched_tokens: *max_num_batched_tokens,
            device: *device,
            devices,
            worker_hosts,
            mem_fraction_static: *mem_fraction_static,
            load,
            kv_cache: KvCacheBuildPart {
                arena_bytes: *arena_bytes,
                block_size: *block_size,
                dtype: *dtype,
                dtypes,
                prefix_caching: *prefix_caching,
                host_tier: *host_tier,
                host_ratio: *host_ratio,
                host_gib: *host_gib,
                mooncake: mooncake.as_ref(),
                write_protection: *write_protection,
                mutable_fraction: *mutable_fraction,
            },
            compile,
            expert_parallel: *expert_parallel,
            beside_rows: *beside_rows,
            standby: *standby,
            standby_storage: *standby_storage,
            host_threads: *host_threads,
            host_queue_depth: *host_queue_depth,
            video,
            processor_options,
            chat,
            counters: *counters,
            device_check: *device_check,
        }
    }

    /// Takes from `target` the values a kernel generation moves the serving engines to (the graph
    /// options: the buckets, `max_logprobs`, `speculative_config`'s drafts, acceptance rule and
    /// drafter,
    /// `package` and `builtins`): what a relaunch and a standby start from once the generation
    /// committed.
    pub fn take_generation(&mut self, target: &EngineConfig) {
        self.cuda_graph.clone_from(&target.cuda_graph);
        self.max_logprobs = target.max_logprobs;
        self.speculative.clone_from(&target.speculative);
        self.package.clone_from(&target.package);
        self.builtins.clone_from(&target.builtins);
    }

    /// The options this configuration's kernel generations capture the CUDA graphs for
    /// ([`GraphOptions`]).
    pub fn graph_options(&self) -> GraphOptions {
        GraphOptions {
            cuda_graph: self.cuda_graph.clone(),
            max_logprobs: self.max_logprobs,
            num_draft_tokens: self.speculative.num_draft_tokens,
            rejection_sample_method: self.speculative.rejection_sample_method,
            draft_sample_method: self.speculative.draft_sample_method,
            synthetic_acceptance_length: self.speculative.synthetic_acceptance_length,
            drafter: self.speculative.drafter_source(),
            package: self.package.clone(),
            builtins: self.builtins.clone(),
        }
    }

    /// The layout this configuration lays an epoch's device memory out in ([`Layout`]).
    pub fn layout(&self) -> Layout {
        Layout {
            parallel: self.parallel.clone(),
            max_running_requests: self.max_running_requests,
            block_size: self.kv_cache.block_size,
            dtype: self.kv_cache.dtype,
            dtypes: self.kv_cache.dtypes.clone(),
            write_protection: self.kv_cache.write_protection,
        }
    }
}

/// The subset of [`KvCacheConfig`] that shapes an epoch's KV memory layout or storage allocation.
/// Step-level KV scheduling policies (`boundary_interval`,
/// `prefetch_timeout_*`, `lease`) are excluded so changing them leaves [`BuildPart::identity`]
/// unchanged.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KvCacheBuildPart<'a> {
    pub arena_bytes: Option<NonZeroU64>,
    pub block_size: Option<NonZeroU32>,
    pub dtype: Option<PrefixCacheDtype>,
    /// Empty unless stated, and then not serialized, so a deployment that states no kind keeps
    /// the identity it had before the option existed.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub dtypes: &'a BTreeMap<ContextKind, PrefixCacheDtype>,
    pub prefix_caching: bool,
    pub host_tier: bool,
    pub host_ratio: f64,
    pub host_gib: Option<NonZeroU64>,
    pub mooncake: Option<&'a storage::connector::Settings>,
    pub write_protection: WriteProtection,
    pub mutable_fraction: f64,
}

/// The part of an [`EngineConfig`] that makes an epoch's build ([`EngineConfig::build_part`]),
/// every field of it entering the build's identity ([`BuildPart::identity`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BuildPart<'a> {
    pub executable: &'a str,
    pub model: &'a ModelConfig,
    pub parallel: &'a ParallelConfig,
    pub max_running_requests: NonZeroUsize,
    /// The token budget, which bounds the prefill tiers the ranks capture.
    pub max_num_batched_tokens: Option<NonZeroUsize>,
    pub device: DeviceKind,
    pub devices: &'a [u32],
    pub worker_hosts: &'a [String],
    pub mem_fraction_static: f64,
    pub load: &'a LoadConfig,
    pub kv_cache: KvCacheBuildPart<'a>,
    /// The compile cache's roots and job bounds, which an engine process reads at its start.
    pub compile: &'a CompileConfig,
    pub expert_parallel: bool,
    /// The expert union's middle capture class, which the captured graphs are shaped for.
    pub beside_rows: NonZeroU32,
    pub standby: bool,
    pub standby_storage: StandbyStorage,
    pub host_threads: Option<NonZeroUsize>,
    pub host_queue_depth: NonZeroUsize,
    pub video: &'a VideoConfig,
    pub processor_options: &'a serde_json::Map<String, serde_json::Value>,
    pub chat: &'a hlse::processor::ChatOptions,
    /// Whether the engine processes subscribe to CUPTI for their counters
    /// (`profiling_config.counters`), which a process does only at its start. Serialized only
    /// when off, so a deployment that keeps the default keeps the identity it had before the
    /// option existed.
    #[serde(skip_serializing_if = "is_on")]
    pub counters: bool,
    /// Whether the engine processes check their device interface (`worker_config.device_check`),
    /// which a process starts only before its first device operation. Serialized only when on,
    /// so a deployment that keeps the default keeps the identity it had before the option existed.
    #[serde(skip_serializing_if = "is_off")]
    pub device_check: bool,
}

/// Whether a switch is on: the default of [`BuildPart::counters`], which its identity omits.
fn is_on(switch: &bool) -> bool {
    *switch
}

/// Whether a switch is off: the default of [`BuildPart::device_check`], which its identity omits.
fn is_off(switch: &bool) -> bool {
    !*switch
}

/// Encodes `value` as compact canonical JSON with every object's keys sorted lexicographically,
/// independent of `serde_json`'s `preserve_order` or `HashMap` iteration order, and returns the
/// lowercase hexadecimal SHA-256 digest.
#[expect(
    clippy::expect_used,
    reason = "a configuration is plain data with string keys, which canonical JSON always encodes"
)]
fn canonical_sha256(value: &impl Serialize) -> String {
    fn write_value(value: &serde_json::Value, out: &mut Vec<u8>) {
        match value {
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_)
            | serde_json::Value::String(_) => {
                serde_json::to_writer(&mut *out, value).expect("scalar JSON value encodes");
            }
            serde_json::Value::Array(items) => {
                out.push(b'[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    write_value(item, out);
                }
                out.push(b']');
            }
            serde_json::Value::Object(map) => {
                // Sort object keys lexicographically so hash identity never depends on map
                // insertion or hash-table iteration order.
                let mut entries: Vec<(&str, &serde_json::Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by_key(|(k, _)| *k);
                out.push(b'{');
                for (index, (key, val)) in entries.into_iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    serde_json::to_writer(&mut *out, key).expect("JSON object key encodes");
                    out.push(b':');
                    write_value(val, out);
                }
                out.push(b'}');
            }
        }
    }

    let json = serde_json::to_value(value).expect("a configuration serializes");
    let mut bytes = Vec::new();
    write_value(&json, &mut bytes);
    let digest = <sha2::Sha256 as sha2::Digest>::digest(&bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

impl BuildPart<'_> {
    /// The build's identity: the SHA-256 digest of the canonical JSON encoding of the build part,
    /// in lowercase hexadecimal.
    pub fn identity(&self) -> String {
        canonical_sha256(self)
    }
}

/// What lays an epoch's device memory out: the
/// parallel configuration, whose worker groups state the devices and the hosts; the request slots;
/// and the KV cache's block size and element type. The graph buckets are not part of it: a kernel
/// generation changes them in place, and the KV units lie as they lay. Two epochs of one layout
/// name the same device KV regions and share their blocks, and an epoch of another layout opens
/// regions of its own, into which the serving epoch's device memory moves as it drains, so the
/// engine names its regions by the layout's identity and the daemon drains with `shrink` exactly
/// when the layouts differ.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Layout {
    pub parallel: ParallelConfig,
    pub max_running_requests: NonZeroUsize,
    pub block_size: Option<NonZeroU32>,
    pub dtype: Option<PrefixCacheDtype>,
    /// The element types stated per context kind (`kv_cache_config.dtypes`), not serialized when
    /// empty, so a layout that states none keeps the identity it had before the option existed.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub dtypes: BTreeMap<ContextKind, PrefixCacheDtype>,
    /// Hardware write-protection mode (`kv_cache_config.write_protection`), which determines
    /// whether the device KV cache uses dual-arena or single-arena regions.
    pub write_protection: WriteProtection,
}

impl Layout {
    /// The layout's identity: the SHA-256 digest of the canonical JSON encoding of the layout,
    /// in lowercase hexadecimal.
    pub fn identity(&self) -> String {
        canonical_sha256(self)
    }
}

/// Everything one engine process starts with (`hlse engine --launch <path>`): the epoch's
/// engine configuration, which every engine process of the epoch shares; the epoch's number and
/// what the process takes over from the one it succeeds; where this process sits in the epoch; and the
/// interfaces it reaches.
///
/// A replica's record of what serves is the arguments its engine process started with: the daemon
/// keeps one per replica, and starts a replacement or a standby from it. The daemon's engine
/// control states the process's own place and interfaces when it launches one, so arguments built
/// from a configuration alone ([`EngineArgs::new`]) state none yet. The claim token and the
/// Storage Server's socket are runtime facts of the node, which the daemon responds when the
/// process asks, so they are not here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineArgs {
    /// The epoch's engine configuration, the same for every engine process of the epoch.
    pub engine_config: EngineConfig,
    /// The epoch's number, which keys the storage the epoch creates. It is zero until the first
    /// process of a new epoch starts, and that process's engine number becomes the epoch's.
    pub epoch: u64,
    /// The engine this one succeeds: present for an epoch switch's target and for the serving
    /// process's standby, each of which parks once it is prepared and serves when it is
    /// promoted. It maps nothing of its predecessor: both open sessions with the host's buffer
    /// pool, which keeps two epochs from writing one block.
    pub predecessor: Option<Predecessor>,
    /// The configuration revision the process starts with: its schedulers' first snapshot of
    /// the step values ([`Tuning`]), which every batch they assemble names until another
    /// revision's values arrive.
    #[serde(default)]
    pub revision: u64,
    /// The ordinal of the process's replica among the epoch's replicas, in the order the
    /// deployment's worker groups state them: what numbers its schedulers across the
    /// deployment, scheduler `s` of replica `r` being the deployment's scheduler `r + s` (an
    /// engine of several schedulers is the deployment's one replica, whose experts they share).
    /// It offsets the ports of each scheduler's own endpoints (`kv_events_config.endpoint`).
    #[serde(default)]
    pub replica: u32,
    /// The deployment, by its package's name: the name its daemon and storage server on every
    /// node serve it under, which keys its claims and pages at the storage server.
    pub deployment: String,
    /// This node's host identity, which keys this rank's storage claim.
    pub host: String,
    /// The leader daemon's request interface, `unix:<path>` or
    /// `<host>:<port>`.
    pub requests: String,
    /// The daemon's process interface, `unix:<path>` or `<host>:<port>`: the
    /// supervision frames this process claims its storage with and reports to,
    /// and the one place a generation command can reach it. A different
    /// vocabulary from `requests`, not a second address of the same one.
    pub processes: String,
    /// The identity the daemon started this process under: the engine number,
    /// or the launch generation in the epoch-switch path, where that is the
    /// only allocator.
    pub engine: u64,
    /// The keys of the compiled modules the deployment's revision records:
    /// every module the revision's engines loaded, which the daemon's
    /// engine control states when it launches the process. The engine finds each module of its
    /// start that the record holds in the compile cache's roots by its key alone, and compiles
    /// none of them; a module outside the record is found or compiled by a compile job and
    /// reported, and the daemon adds it to the record.
    #[serde(default)]
    pub module_keys: Vec<String>,
    /// The devices this rank serves, as CUDA ordinals.
    pub devices: Vec<u32>,
    /// This rank's worker group, which keys its storage claims.
    pub group: String,
    /// The deployment rank of the first rank this process serves, in the numbering of every worker
    /// group's ranks in the order the groups are stated. A text process's other devices' ranks
    /// follow it; a media process serves every rank the deployment places on its host, which
    /// need not be consecutive.
    pub rank: u32,
    /// Whether this node holds the epoch's schedulers.
    pub scheduler_node: bool,
    /// The epoch's other main processes and where this one meets them, when the epoch's worker
    /// group has ranks on several hosts; `None` when this process holds every rank.
    pub world: Option<World>,
    /// How this process, started as a standby ([`Self::predecessor`]), keeps the device storage of
    /// its graph pools while it parks: the daemon resolves `worker_config.standby_storage` for the
    /// failure domain, so it states `resident` or `suspended` and never `auto`.
    pub standby_storage: StandbyStorage,
    /// The number of the deployment's ranks, every worker group's on every host: this process's
    /// ranks and those of its peers, the members of the host group they meet in.
    pub world_size: u32,
    /// The TCP endpoints of the Storage Servers of the deployment's other hosts whose epochs
    /// retain weights this engine may derive from (at a host move, the serving epoch's hosts):
    /// each rank reads their retained weights and manifests through its own Storage Server
    /// (`Request::PeerWeights`) and copies from them over the NVLink fabric or NIXL.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_peers: Vec<String>,
}

/// What the `engine` command's describe mode reads on its standard input (`process::Describe`):
/// the launch of an epoch update's target on one host, which no process has started, and the
/// Unix socket of that host's Storage Server, whose retained weights it reads as an operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Describing {
    pub launch: EngineArgs,
    /// The socket of the deployment's Storage Server on the host; none when no Storage Server
    /// serves there. A node's server starts at its first claim, so a host none of whose engines
    /// claimed (one the target joins) retains no weights, and every placement of its ranks finds
    /// none on its GPUs.
    pub socket: Option<String>,
}

/// What the `engine` command's describe mode writes on its standard output: what placing each of
/// the launch's ranks on each GPU of its host costs, from which the leader places them
/// (`storage::manifest::place`). Rows are the launch's ranks in rank order; columns are
/// `devices`, the CUDA ordinals the launch gives those ranks, in the same order, which a
/// placement permutes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Description {
    pub devices: Vec<u32>,
    /// The bytes of each rank's weights that the host's epochs already retain on each GPU.
    pub local: Vec<Vec<u64>>,
    /// The seconds the busiest link into each GPU takes to carry the rest of each rank's
    /// weights that the host's epochs retain on other GPUs.
    pub seconds: Vec<Vec<f64>>,
}

/// Where the main processes of one epoch meet when its worker group has ranks on several hosts
/// (`docs/architecture.md`, The channel).
///
/// The scheduler node's main process holds the group's rank 0 and its schedulers; each other
/// host's main process (a peer) holds that host's ranks. The leader's daemon reserves two sockets
/// on the scheduler node before it starts any process of the epoch, so both addresses are live
/// before a peer dials them: the peer channel's listener and the group's host-collective
/// rendezvous.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct World {
    /// The engine number of the scheduler node's main process, which a peer's registration states:
    /// the channel of another epoch is refused.
    pub scheduler: u64,
    /// Where the scheduler node's main process accepts its peers (`host:port`).
    pub channel: String,
    /// Where the group's ranks form their host collectives (`host:port`), served by the process
    /// that holds rank 0.
    pub store: String,
    /// How many peers the scheduler node's process accepts before its ranks load.
    pub peers: u32,
    /// The descriptors at which the scheduler node's process inherits the two reserved sockets;
    /// `None` on a peer, which dials them.
    pub inherited: Option<Sockets>,
}

/// The descriptors of the sockets the scheduler node's main process inherits from its daemon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sockets {
    /// The peer channel's listener.
    pub channel: i32,
    /// The host-collective rendezvous.
    pub store: i32,
}

impl EngineArgs {
    /// The arguments of an engine process of `engine_config`, before the daemon's engine control
    /// states the process's place and interfaces: a new epoch, succeeding no process, with the
    /// expert order its configuration states (`moe.expert_order`).
    pub fn new(engine_config: EngineConfig) -> Self {
        Self {
            engine_config,
            epoch: 0,
            predecessor: None,
            revision: 0,
            replica: 0,
            deployment: String::new(),
            host: String::new(),
            requests: String::new(),
            processes: String::new(),
            engine: 0,
            module_keys: Vec::new(),
            devices: Vec::new(),
            group: String::new(),
            rank: 0,
            scheduler_node: false,
            world: None,
            standby_storage: StandbyStorage::Resident,
            world_size: 0,
            weight_peers: Vec::new(),
        }
    }

    /// Whether this engine starts parked: it states the engine it succeeds, whose storage it
    /// maps read-only until it is promoted. A switch's target and a standby both start so.
    pub fn parked(&self) -> bool {
        self.predecessor.is_some()
    }
}

/// The options an engine reads at its next step (`docs/configuration.md`, step values), with
/// the configuration revision they belong to: the schedulers' limits, and what every main process
/// of the epoch reads beside its batches (its watchdog's bound, its report period, its
/// comparison bound, its NVTX ranges).
///
/// An engine keeps the current values in one snapshot its schedulers share; each step takes the
/// snapshot once when it begins and uses it for the whole step, and every batch it assembles
/// names the snapshot's revision and carries the values its ranks read with it (the copy
/// budget), so all ranks of a batch read one configuration. A change of them replaces the
/// snapshot (the engine command `Tune`), which the scheduler node relays to every peer, and
/// takes effect at each scheduler's next step and each process's next turn of its control
/// loop, without a new policy instance or a new process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tuning {
    /// The configuration revision the values are of.
    pub revision: u64,
    /// Prompt tokens one request prefills in one step; the step's tokens when unstated.
    pub chunked_prefill_size: Option<NonZeroUsize>,
    /// Calls one batch assembles at most.
    pub max_batch: NonZeroUsize,
    /// Token work one step admits; the widest captured prefill bucket's, else the longest
    /// sequence, when unstated.
    pub max_num_batched_tokens: Option<NonZeroUsize>,
    /// Waiting requests before a submission is refused as overloaded; unbounded when unstated.
    pub max_queued_requests: Option<NonZeroUsize>,
    /// Batches each worker group keeps in flight, by the group's id
    /// (`device_config.queue_depth`, or the group's own `queue_depth`).
    pub queue_depths: BTreeMap<String, NonZeroUsize>,
    /// Whether the schedulers read and write cached prefixes (`kv_cache_config.prefix_caching`).
    pub prefix_caching: bool,
    /// Whether the schedulers offload pages to the host tier (`kv_cache_config.host_tier`).
    pub host_tier: bool,
    /// The bytes the copies started with one batch move together over a group's ranks
    /// (`worker_config.copy_budget`).
    pub copy_budget: u64,
    /// How often each process and scheduler reports (`worker_config.report_period`).
    pub report_period: Duration,
    /// How long a job may stay in flight before it is reported stalled
    /// (`worker_config.watchdog_timeout`).
    pub watchdog_timeout: Duration,
    /// How long the resident shadow sandbox's probe steps of a generation, and a peer's wait for
    /// the generation's staged modules, may take (`worker_config.compare_timeout`).
    pub compare_timeout: Duration,
    /// The bounds the resident shadow sandbox judges a kernel generation by
    /// (`worker_config.shadow`).
    pub shadow: ShadowBounds,
    /// Whether the processes emit their NVTX ranges (`profiling_config.nvtx_ranges`).
    pub nvtx_ranges: bool,
    /// Where the processes write the kernels' CUPTI records, while set
    /// (`profiling_config.kernel_records`).
    #[serde(default)]
    pub kernel_records: Option<std::path::PathBuf>,
    /// Where and how the schedulers publish their KV events (`kv_events_config`).
    #[serde(default)]
    pub kv_events: KvEventsConfig,
    /// How long a running request may go without progressing before being ended as starved
    /// (`scheduler_config.starvation_timeout`).
    pub starvation_timeout: Duration,
    /// Smallest prefix-hit deepening worth fetching from another tier
    /// (`scheduler_config.prefetch_min_tokens`).
    pub prefetch_min_tokens: u32,
    /// Wasmtime fuel per call into the deployment's schedule (`scheduler_config.schedule_fuel`).
    pub schedule_fuel: NonZeroU64,
    /// Base copy timeout before giving up (`kv_cache_config.prefetch_timeout_base`).
    pub prefetch_timeout_base: Duration,
    /// Additional copy timeout per 1024 tokens (`kv_cache_config.prefetch_timeout_per_ki_token`).
    pub prefetch_timeout_per_ki_token: Duration,
    /// Maximum prefill-to-decode KV handoff lease (`kv_cache_config.lease`).
    pub lease: Duration,
    /// Sliding-window offload alignment interval (`kv_cache_config.boundary_interval`).
    pub boundary_interval: NonZeroU32,
    /// Periodic recurrent-state checkpoint interval (`kv_cache_config.checkpoint_interval`).
    pub checkpoint_interval: NonZeroU32,
}

impl Tuning {
    /// The step values `config` states, as of `revision`.
    pub fn of(config: &EngineConfig, revision: u64) -> Self {
        let queue_depths = config
            .parallel
            .worker_groups
            .iter()
            .map(|group| (group.id.0.clone(), positive(group.queue_depth.max(1))))
            .collect();
        Self {
            revision,
            chunked_prefill_size: config.scheduler.chunked_prefill_size,
            max_batch: config.scheduler.max_batch,
            max_num_batched_tokens: config.max_num_batched_tokens,
            max_queued_requests: config.scheduler.max_queued_requests,
            queue_depths,
            prefix_caching: config.kv_cache.prefix_caching,
            host_tier: config.kv_cache.host_tier,
            copy_budget: config.worker.copy_budget,
            report_period: config.worker.report_period,
            watchdog_timeout: config.worker.watchdog_timeout,
            compare_timeout: config.worker.compare_timeout,
            shadow: config.worker.shadow,
            nvtx_ranges: config.profiling.nvtx_ranges,
            kernel_records: config.profiling.kernel_records.clone(),
            kv_events: config.kv_events.clone(),
            starvation_timeout: config.scheduler.starvation_timeout,
            prefetch_min_tokens: config.scheduler.prefetch_min_tokens,
            schedule_fuel: config.scheduler.schedule_fuel,
            prefetch_timeout_base: config.kv_cache.prefetch_timeout_base,
            prefetch_timeout_per_ki_token: config.kv_cache.prefetch_timeout_per_ki_token,
            lease: config.kv_cache.lease,
            boundary_interval: config.kv_cache.boundary_interval,
            checkpoint_interval: config.kv_cache.checkpoint_interval,
        }
    }

    /// The engine command that delivers these values, numbered `id`.
    pub fn command(&self, id: u64) -> crate::request::wire::Tune {
        let count = |value: NonZeroUsize| u64::try_from(value.get()).unwrap_or(u64::MAX);
        let millis = |value: Duration| u64::try_from(value.as_millis()).unwrap_or(u64::MAX);
        crate::request::wire::Tune {
            id,
            revision: self.revision,
            chunked_prefill_size: self.chunked_prefill_size.map(count),
            max_batch: count(self.max_batch),
            max_num_batched_tokens: self.max_num_batched_tokens.map(count),
            max_queued_requests: self.max_queued_requests.map(count),
            queue_depths: self
                .queue_depths
                .iter()
                .map(|(group, depth)| (group.clone(), count(*depth)))
                .collect(),
            prefix_caching: self.prefix_caching,
            host_tier: self.host_tier,
            copy_budget: self.copy_budget,
            report_period_ms: millis(self.report_period),
            watchdog_timeout_ms: millis(self.watchdog_timeout),
            compare_timeout_ms: millis(self.compare_timeout),
            shadow: Some(crate::request::wire::ShadowBounds {
                strict_tolerance: self.shadow.strict_tolerance,
                logit_ceiling: self.shadow.logit_ceiling,
                js_max: self.shadow.js_max,
                l1_mean: self.shadow.l1_mean,
                top1_dlogp_p95: self.shadow.top1_dlogp_p95,
                near_tie: self.shadow.near_tie,
                operator_tolerance: self.shadow.operator_tolerance,
            }),
            nvtx_ranges: self.nvtx_ranges,
            kernel_records: self
                .kernel_records
                .as_ref()
                .map(|directory| directory.to_string_lossy().into_owned()),
            kv_events_endpoint: self.kv_events.endpoint.clone(),
            kv_events_replay_endpoint: self.kv_events.replay_endpoint.clone(),
            kv_events_topic: self.kv_events.topic.clone(),
            kv_events_buffer_steps: count(self.kv_events.buffer_steps),
            starvation_timeout_ms: Some(millis(self.starvation_timeout)),
            prefetch_min_tokens: Some(self.prefetch_min_tokens),
            schedule_fuel: Some(self.schedule_fuel.get()),
            prefetch_timeout_base_ms: Some(millis(self.prefetch_timeout_base)),
            prefetch_timeout_per_ki_token_ms: Some(millis(self.prefetch_timeout_per_ki_token)),
            lease_ms: Some(millis(self.lease)),
            boundary_interval: Some(self.boundary_interval.get()),
            checkpoint_interval: Some(self.checkpoint_interval.get()),
        }
    }

    /// The values a `Tune` command delivers; `None` for one whose batch, or a group's depth, is
    /// zero calls, which no deployment states.
    pub fn of_command(command: &crate::request::wire::Tune) -> Option<Self> {
        let count = |value: u64| usize::try_from(value).ok().and_then(NonZeroUsize::new);
        let queue_depths = command
            .queue_depths
            .iter()
            .map(|(group, depth)| Some((group.clone(), count(*depth)?)))
            .collect::<Option<_>>()?;
        let schedule_fuel = match command.schedule_fuel {
            Some(fuel) => NonZeroU64::new(fuel)?,
            None => DEFAULT_SCHEDULE_FUEL,
        };
        let boundary_interval = match command.boundary_interval {
            Some(interval) => NonZeroU32::new(interval)?,
            None => DEFAULT_BOUNDARY_INTERVAL,
        };
        let checkpoint_interval = match command.checkpoint_interval {
            Some(interval) => NonZeroU32::new(interval)?,
            None => DEFAULT_CHECKPOINT_INTERVAL,
        };
        Some(Self {
            revision: command.revision,
            chunked_prefill_size: command.chunked_prefill_size.and_then(count),
            max_batch: count(command.max_batch)?,
            max_num_batched_tokens: command.max_num_batched_tokens.and_then(count),
            max_queued_requests: command.max_queued_requests.and_then(count),
            queue_depths,
            prefix_caching: command.prefix_caching,
            host_tier: command.host_tier,
            copy_budget: command.copy_budget,
            report_period: Duration::from_millis(command.report_period_ms),
            watchdog_timeout: Duration::from_millis(command.watchdog_timeout_ms),
            compare_timeout: Duration::from_millis(command.compare_timeout_ms),
            shadow: command
                .shadow
                .as_ref()
                .map_or_else(ShadowBounds::default, |bounds| ShadowBounds {
                    strict_tolerance: bounds.strict_tolerance,
                    logit_ceiling: bounds.logit_ceiling,
                    js_max: bounds.js_max,
                    l1_mean: bounds.l1_mean,
                    top1_dlogp_p95: bounds.top1_dlogp_p95,
                    near_tie: bounds.near_tie,
                    operator_tolerance: bounds.operator_tolerance,
                }),
            nvtx_ranges: command.nvtx_ranges,
            kernel_records: command
                .kernel_records
                .as_ref()
                .map(std::path::PathBuf::from),
            kv_events: KvEventsConfig {
                endpoint: command.kv_events_endpoint.clone(),
                replay_endpoint: command.kv_events_replay_endpoint.clone(),
                topic: command.kv_events_topic.clone(),
                buffer_steps: count(command.kv_events_buffer_steps)?,
            },
            starvation_timeout: command
                .starvation_timeout_ms
                .map_or(DEFAULT_STARVATION_TIMEOUT, Duration::from_millis),
            prefetch_min_tokens: command
                .prefetch_min_tokens
                .unwrap_or(DEFAULT_PREFETCH_MIN_TOKENS),
            schedule_fuel,
            prefetch_timeout_base: command
                .prefetch_timeout_base_ms
                .map_or(DEFAULT_PREFETCH_TIMEOUT_BASE, Duration::from_millis),
            prefetch_timeout_per_ki_token: command
                .prefetch_timeout_per_ki_token_ms
                .map_or(DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN, Duration::from_millis),
            lease: command
                .lease_ms
                .map_or(DEFAULT_LEASE, Duration::from_millis),
            boundary_interval,
            checkpoint_interval,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_engine() -> EngineConfig {
        let device = DeviceConfig::default();
        let groups = WorkerGroupConfig::shorthand("host-0", &device, 1, 1).unwrap();
        EngineConfig {
            executable: "1.0.0+0".to_owned(),
            model: ModelConfig {
                model: "org/model".to_owned(),
                root: None,
                locks: crate::checkpoint::Locks::default(),
                base: None,
                lora_path: None,
                max_model_len: 4096,
                dtype: crate::request::ModelDtype::BFloat16,
                generation_limits: crate::request::GenerationLimits::default(),
                bos: 1,
                eos: vec![2],
            },
            parallel: ParallelConfig {
                tensor_parallel_size: NonZeroUsize::MIN,
                data_parallel_size: NonZeroUsize::MIN,
                engine_host: "host-0".to_owned(),
                worker_groups: groups,
            },
            max_running_requests: positive(128),
            max_num_batched_tokens: None,
            max_logprobs: 20,
            device,
            scheduler: SchedulerConfig::default(),
            media: MediaConfig::default(),
            mem_fraction_static: 0.7,
            load: LoadConfig::default(),
            kv_cache: KvCacheConfig::default(),
            moe: MoeConfig::default(),
            cuda_graph: CudaGraphConfig::default(),
            compile: CompileConfig::default(),
            worker: WorkerConfig::default(),
            speculative: SpeculativeConfig::default(),
            video: VideoConfig::default(),
            processor_options: serde_json::Map::new(),
            chat: Default::default(),
            profiling: ProfilingConfig::default(),
            kv_events: KvEventsConfig::default(),
            package: None,
            builtins: Package::default(),
        }
    }

    #[test]
    fn canonical_sha256_is_independent_of_object_key_insertion_order() {
        let mut first = serde_json::Map::new();
        first.insert("b".to_owned(), serde_json::json!({ "y": 2, "x": 1 }));
        first.insert("a".to_owned(), serde_json::json!([3, 2, 1]));

        let mut second = serde_json::Map::new();
        second.insert("a".to_owned(), serde_json::json!([3, 2, 1]));
        second.insert("b".to_owned(), serde_json::json!({ "x": 1, "y": 2 }));

        assert_ne!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap(),
            "serde_json preserve_order retains insertion order"
        );
        assert_eq!(canonical_sha256(&first), canonical_sha256(&second));
    }

    #[test]
    fn engine_config_requires_epoch_follows_authoritative_reload_classification() {
        let base = sample_engine();
        assert!(!base.requires_epoch(&base));

        // Directional KV cache switches: switching off is in-place (Step), switching on is Epoch.
        let mut uncached = base.clone();
        uncached.kv_cache.prefix_caching = false;
        uncached.kv_cache.host_tier = false;
        assert!(!base.requires_epoch(&uncached));
        assert!(uncached.requires_epoch(&base));

        // Directional memory fraction: lowering is Step, raising is Epoch.
        let mut lower_mem = base.clone();
        lower_mem.mem_fraction_static = 0.5;
        assert!(!base.requires_epoch(&lower_mem));
        assert!(lower_mem.requires_epoch(&base));

        // Worker group queue depth, schedule_fuel, and KV scheduling policies
        // are all Step values and leave BuildPart unchanged.
        let mut deeper = base.clone();
        deeper.parallel.worker_groups[0].queue_depth = 4;
        assert!(!base.requires_epoch(&deeper));

        let mut step_policies = base.clone();
        step_policies.scheduler.schedule_fuel = NonZeroU64::new(50_000_000).unwrap();
        step_policies.scheduler.starvation_timeout = Duration::from_secs(12);
        step_policies.scheduler.prefetch_min_tokens = 512;
        step_policies.kv_cache.prefetch_timeout_base = Duration::from_millis(500);
        step_policies.kv_cache.prefetch_timeout_per_ki_token = Duration::from_millis(100);
        step_policies.kv_cache.lease = Duration::from_secs(15);
        step_policies.kv_cache.boundary_interval = NonZeroU32::new(32).unwrap();
        step_policies.kv_cache.checkpoint_interval = NonZeroU32::new(128).unwrap();
        assert!(!base.requires_epoch(&step_policies));
        assert_eq!(
            base.build_part().identity(),
            step_policies.build_part().identity()
        );
        let step_changes = crate::reload::changes(Some(&base), &step_policies);
        assert_eq!(
            crate::reload::Effects::of(&step_changes).heaviest(),
            Some(crate::reload::Effect::Step)
        );

        // Epoch-shaping fields (e.g. standby, write_protection, mutable_fraction) still require
        // an epoch and change BuildPart.
        let mut standby = base.clone();
        standby.worker.standby = true;
        assert!(base.requires_epoch(&standby));
        assert_ne!(
            base.build_part().identity(),
            standby.build_part().identity()
        );

        let mut trial_wp = base.clone();
        trial_wp.kv_cache.write_protection = WriteProtection::Trial;
        assert!(base.requires_epoch(&trial_wp));
        assert_ne!(
            base.build_part().identity(),
            trial_wp.build_part().identity()
        );
        assert_ne!(base.layout().identity(), trial_wp.layout().identity());

        let mut larger_mut = base.clone();
        larger_mut.kv_cache.mutable_fraction = 0.25;
        assert!(base.requires_epoch(&larger_mut));
        assert_ne!(
            base.build_part().identity(),
            larger_mut.build_part().identity()
        );
        assert_eq!(base.layout().identity(), larger_mut.layout().identity());

        // Generation options do not require an epoch and leave BuildPart unchanged.
        let mut generation = base.clone();
        generation.max_logprobs = 5;
        assert!(!base.requires_epoch(&generation));
        assert_eq!(
            base.build_part().identity(),
            generation.build_part().identity()
        );
    }

    #[test]
    fn take_generation_syncs_all_graph_options_including_packages() {
        let mut serving = sample_engine();
        let mut target = serving.clone();
        target.max_logprobs = 16;
        target.speculative.num_draft_tokens = 3;
        target.speculative.rejection_sample_method =
            crate::config::RejectionSampleMethod::Synthetic;
        target.speculative.synthetic_acceptance_length = Some(3.25);
        target.builtins.directory = "/tmp/new-builtins".to_owned();
        target.builtins.digest = "deadbeef".to_owned();
        target.package = Some(Package {
            directory: "/tmp/new-package".to_owned(),
            digest: "cafebabe".to_owned(),
            kernels: Default::default(),
        });

        serving.take_generation(&target);

        assert_eq!(serving.graph_options(), target.graph_options());
    }

    #[test]
    fn default_engine_args_omit_optional_wire_fields_for_rollback() {
        let args = EngineArgs::new(sample_engine());
        let json = serde_json::to_value(&args).unwrap();
        let object = json.as_object().unwrap();
        assert!(!object.contains_key("weight_peers"), "{json}");

        let speculative = json["engine_config"]["speculative"].as_object().unwrap();
        assert!(!speculative.contains_key("draft_sample_method"), "{json}");
        assert!(!speculative.contains_key("model"), "{json}");
        assert!(!speculative.contains_key("model_dir"), "{json}");

        let kv_cache = json["engine_config"]["kv_cache"].as_object().unwrap();
        assert!(!kv_cache.contains_key("dtypes"), "{json}");
        assert!(!kv_cache.contains_key("write_protection"), "{json}");
        assert!(!kv_cache.contains_key("mutable_fraction"), "{json}");
        assert!(!kv_cache.contains_key("checkpoint_interval"), "{json}");

        let decoded: EngineArgs = serde_json::from_value(json).unwrap();
        assert_eq!(decoded, args);

        let mut with_peers = args;
        with_peers.weight_peers = vec!["10.0.0.1:9000".to_owned()];
        let peers_json = serde_json::to_value(&with_peers).unwrap();
        assert_eq!(
            peers_json["weight_peers"],
            serde_json::json!(["10.0.0.1:9000"])
        );
        let decoded_peers: EngineArgs = serde_json::from_value(peers_json).unwrap();
        assert_eq!(decoded_peers, with_peers);
    }
}
