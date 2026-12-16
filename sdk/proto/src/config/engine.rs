//! Model, parallelism, engine-wide configuration, layout, and process launch arguments.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::device::{
    BuilderConfig, CudaGraphConfig, DeviceConfig, GraphOptions, MoeConfig, Package,
    SanitizerConfig, WorkerConfig,
};
use super::media::{MediaConfig, VideoConfig};
use super::serving::{
    ContextKind, DEFAULT_BLOCK_SIZE, DEFAULT_BOUNDARY_INTERVAL, DEFAULT_CHECKPOINT_INTERVAL,
    KvCacheConfig, KvEventsConfig, LoadConfig, ProfilingConfig, SpeculativeConfig, WriteProtection,
};
use super::values::{self, positive};
use super::worker_group::{WorkerGroupConfig, WorkerGroupRole};
use crate::request::wire::Predecessor;
use crate::request::{PrefixCacheDtype, StandbyStorage};

/// How a change of `mem_fraction_static` from `previous` to `next` takes effect: a lower share
/// in the serving engines, which give back what it leaves no room for (`step`); a higher one, and
/// a start, as a new epoch, whose ranks divide the larger share.
pub fn fraction_effect(previous: Option<&f64>, next: &f64) -> crate::reload::UpdateKind {
    match previous {
        Some(previous) if next <= previous => crate::reload::UpdateKind::Step,
        _ => crate::reload::UpdateKind::Epoch,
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
) -> crate::reload::UpdateKind {
    // An unset budget admits up to the longest sequence: the widest of all.
    let width = |budget: &Option<NonZeroUsize>| budget.map_or(usize::MAX, NonZeroUsize::get);
    match previous {
        Some(previous) if width(next) <= width(previous) => crate::reload::UpdateKind::Step,
        _ => crate::reload::UpdateKind::Epoch,
    }
}

/// How a change of `worker_groups` from `previous` to `next` takes effect: at the next step when
/// the groups differ only in their queue depths and in lowered per-group GPU shares (as
/// [`fraction_effect`]); otherwise, and at a start, as a new epoch.
pub fn worker_groups_effect(
    previous: Option<&[WorkerGroupConfig]>,
    next: &[WorkerGroupConfig],
) -> crate::reload::UpdateKind {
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
        return crate::reload::UpdateKind::Epoch;
    };
    if previous.len() != next.len() {
        return crate::reload::UpdateKind::Epoch;
    }
    let lowered = previous.iter().zip(next.iter()).all(|(before, after)| {
        match (before.mem_fraction_static, after.mem_fraction_static) {
            (Some(before), Some(after)) => after <= before,
            (None, None) => true,
            _ => false,
        }
    });
    if lowered && layout(previous) == layout(next) {
        crate::reload::UpdateKind::Step
    } else {
        crate::reload::UpdateKind::Epoch
    }
}

/// Adapts `Option<&Vec<WorkerGroupConfig>>` from `#[derive(Reload)]` on [`ParallelConfig`] to
/// [`worker_groups_effect`].
fn parallel_worker_groups_effect(
    previous: Option<&Vec<WorkerGroupConfig>>,
    next: &[WorkerGroupConfig],
) -> crate::reload::UpdateKind {
    worker_groups_effect(previous.map(Vec::as_slice), next)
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
    /// (`speculative_config.num_speculative_tokens`); zero when the deployment does not speculate.
    #[serde(skip)]
    #[reload(generation)]
    pub draft_tokens: usize,
    /// The fuel (wasmtime's count of executed instructions) of each call into the deployment's
    /// schedule; a call that runs past it is the package's fault. Takes effect at the next step
    /// ([`Tuning`]).
    #[reload(step)]
    pub schedule_fuel: NonZeroU64,
    /// Optional bound on how long a running request that waits for no transfer may go without
    /// progressing before the scheduler ends it as starved.
    #[serde(with = "values::optional_duration")]
    #[reload(step)]
    pub starvation_timeout: Option<Duration>,
    /// Optional smallest prefix-hit deepening worth fetching from another tier, in tokens.
    #[reload(step)]
    pub prefetch_min_tokens: Option<u32>,
    /// Absolute request-count spread (`most - least > abs`) required alongside
    /// `balance_rel_threshold` to override prefix affinity with least-loaded routing.
    #[reload(step)]
    pub balance_abs_threshold: usize,
    /// Relative load ratio (`most > rel * least`) required alongside `balance_abs_threshold`
    /// to override prefix affinity with least-loaded routing.
    #[reload(step)]
    pub balance_rel_threshold: f64,
    /// The tokens of the deployment's KV page, resolved from `kv_cache_config.block_size`
    /// ([`KvCacheConfig::block_tokens`]): the block a class whose blocks hold no tokens is counted
    /// in.
    #[serde(skip)]
    #[reload(epoch)]
    pub block_tokens: u32,
    /// Optional base copy timeout resolved from `kv_cache_config.prefetch_timeout_base`.
    #[serde(skip)]
    #[reload(step)]
    pub prefetch_timeout_base: Option<Duration>,
    /// Optional per-1024-token copy timeout resolved from
    /// `kv_cache_config.prefetch_timeout_per_ki_token`.
    #[serde(skip)]
    #[reload(step)]
    pub prefetch_timeout_per_ki_token: Option<Duration>,
    /// Optional reporting interval resolved from `worker_config.report_period`, which each step's
    /// snapshot carries ([`Tuning`]).
    #[serde(skip)]
    #[reload(step)]
    pub report_period: Option<Duration>,
    /// Optional maximum handoff lend duration resolved from `kv_cache_config.lease`.
    #[serde(skip)]
    #[reload(step)]
    pub lease: Option<Duration>,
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

/// Default absolute request-count spread above which cache-aware placement falls back to
/// least-loaded routing (matching SGLang's cache-aware router default).
pub const DEFAULT_BALANCE_ABS_THRESHOLD: usize =
    hlse::options::DEFAULT_BALANCE_ABS_THRESHOLD as usize;

/// Default relative load ratio (`most > factor * least`) above which cache-aware placement falls
/// back to least-loaded routing (matching SGLang's cache-aware router default).
pub const DEFAULT_BALANCE_REL_THRESHOLD: f64 = hlse::options::DEFAULT_BALANCE_REL_THRESHOLD;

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
            starvation_timeout: None,
            prefetch_min_tokens: None,
            balance_abs_threshold: DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: DEFAULT_BALANCE_REL_THRESHOLD,
            block_tokens: DEFAULT_BLOCK_SIZE,
            prefetch_timeout_base: None,
            prefetch_timeout_per_ki_token: None,
            report_period: None,
            lease: None,
            storage: None,
        }
    }
}

impl SchedulerConfig {
    /// Computes the copy timeout for `tokens` tokens when either `base` or `per_ki_token` is
    /// configured; returns `None` when both are unset so callers derive deadlines from measured
    /// link bandwidth.
    pub fn copy_timeout_for(
        base: Option<Duration>,
        per_ki_token: Option<Duration>,
        tokens: u32,
    ) -> Option<Duration> {
        if base.is_none() && per_ki_token.is_none() {
            return None;
        }
        let share = per_ki_token
            .unwrap_or(Duration::ZERO)
            .saturating_mul(tokens)
            / 1024;
        Some(base.unwrap_or(Duration::ZERO).saturating_add(share))
    }

    /// Optional configured copy timeout for `tokens` tokens (`None` when runtime-derived).
    pub fn copy_timeout(&self, tokens: u32) -> Option<Duration> {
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
        let mut config = Self {
            max_batch: positive(max_batch),
            max_num_batched_tokens,
            max_running_requests: engine.max_running_requests.get(),
            draft_tokens: engine.speculative.num_speculative_tokens() as usize,
            block_tokens: engine.kv_cache.block_tokens(),
            ..engine.scheduler.clone()
        };
        config.prefetch_timeout_base = engine.kv_cache.prefetch_timeout_base;
        config.prefetch_timeout_per_ki_token = engine.kv_cache.prefetch_timeout_per_ki_token;
        config.report_period = engine.worker.report_period;
        config.lease = engine.kv_cache.lease;
        config
    }

    /// Replaces the non-budget step-level policy fields read directly from [`SchedulerConfig`]
    /// (`schedule_fuel`, `starvation_timeout`, `prefetch_min_tokens`, `balance_abs_threshold`,
    /// `balance_rel_threshold`, `prefetch_timeout_base`, `prefetch_timeout_per_ki_token`,
    /// `report_period`, `lease`) from `tuning`, preserving resolved epoch/generation limits and
    /// bucket-clamped batch ceilings.
    pub fn apply_step_policies(&mut self, tuning: &Tuning) {
        self.schedule_fuel = tuning.schedule_fuel;
        self.starvation_timeout = tuning.starvation_timeout;
        self.prefetch_min_tokens = tuning.prefetch_min_tokens;
        self.balance_abs_threshold = tuning.balance_abs_threshold;
        self.balance_rel_threshold = tuning.balance_rel_threshold;
        self.prefetch_timeout_base = tuning.prefetch_timeout_base;
        self.prefetch_timeout_per_ki_token = tuning.prefetch_timeout_per_ki_token;
        self.report_period = tuning.report_period;
        self.lease = tuning.lease;
    }

    /// Replaces every step-level field on this scheduler configuration with the values from
    /// `tuning` (`Tuning`), leaving resolved epoch/generation fields (`max_num_batched_tokens`,
    /// `max_running_requests`, `draft_tokens`, `block_tokens`, `storage`) untouched.
    pub fn apply_tuning(&mut self, tuning: &Tuning) {
        self.chunked_prefill_size = tuning.chunked_prefill_size;
        self.max_batch = tuning.max_batch;
        self.max_queued_requests = tuning.max_queued_requests;
        self.apply_step_policies(tuning);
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

/// Serving role of an execution pool / replica in a deployment.
///
/// Defaults to [`ReplicaRole::Unified`] (serves both prefill and decode); explicit `prefill` and
/// `decode` roles enable heterogeneous prefill/decode pools (for example `TP4` prefill without
/// speculation paired with `DEP4` decode with speculation) and zero-IPC role-aware routing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplicaRole {
    /// Serves both prefill and decode phases.
    #[default]
    Unified,
    /// Dedicated prefill pool (prompt processing).
    Prefill,
    /// Dedicated decode pool (token generation).
    Decode,
}

/// Heterogeneous replica / execution-pool specification (`[[replicas]]`).
///
/// Each entry inherits every unset option from the deployment's top-level configuration and
/// overrides only what differs for that pool (host placement, role, parallelism, worker groups,
/// MoE expert parallelism, CUDA graph ladder, scheduler limits, speculation, or memory fraction).
/// A pool with `data_parallel_size > 1` either forms an intra-host expert union (when
/// `moe_config.expert_parallel = true` and single-rank groups) or expands into independent
/// replicas of the pool's configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplicaConfig {
    /// Serving role of this pool (`unified`, `prefill`, or `decode`).
    #[serde(default)]
    pub role: ReplicaRole,
    /// Host running this pool's engine (defaults to first placed rank's host or deployment host).
    #[serde(default)]
    pub engine_host: Option<String>,
    /// Tensor-parallel degree for this pool (defaults to deployment `tensor_parallel_size`).
    #[serde(default)]
    pub tensor_parallel_size: Option<NonZeroUsize>,
    /// Data-parallel / scheduler count for this pool (defaults to `1`).
    #[serde(default)]
    pub data_parallel_size: Option<NonZeroUsize>,
    /// Explicit worker groups for this pool; unset uses shorthand over `engine_host`,
    /// `device_config`, `tensor_parallel_size`, and `data_parallel_size`.
    #[serde(default)]
    pub worker_groups: Option<Vec<WorkerGroupConfig>>,
    /// Device kind/ordering override (`device_config`).
    #[serde(default, rename = "device_config")]
    pub device: Option<DeviceConfig>,
    /// Mixture-of-experts override (`moe_config`).
    #[serde(default, rename = "moe_config")]
    pub moe: Option<MoeConfig>,
    /// CUDA graph capture ladder override (`cuda_graph_config`).
    #[serde(default, rename = "cuda_graph_config")]
    pub cuda_graph: Option<CudaGraphConfig>,
    /// Scheduler batching and chunking override (`scheduler_config`).
    #[serde(default, rename = "scheduler_config")]
    pub scheduler: Option<SchedulerConfig>,
    /// Speculative decoding override (`speculative_config`).
    #[serde(default, rename = "speculative_config")]
    pub speculative: Option<SpeculativeConfig>,
    /// Concurrently running requests override.
    #[serde(default)]
    pub max_running_requests: Option<NonZeroUsize>,
    /// Token work admitted per step override.
    #[serde(default)]
    pub max_num_batched_tokens: Option<NonZeroUsize>,
    /// Static device storage share override, in `(0, 1]`.
    #[serde(default)]
    pub mem_fraction_static: Option<f64>,
}

/// One contiguous per-host partition of a scheduler-based expert union: `(host, groups)`.
pub type HostUnionPartition<'a> = (&'a str, &'a [WorkerGroupConfig]);

/// How an epoch's ranks divide the model and the requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(deny_unknown_fields)]
pub struct ParallelConfig {
    /// Tensor-parallel workers of each scheduler's group when no deployment file is given.
    #[reload(epoch)]
    pub tensor_parallel_size: NonZeroUsize,
    /// Schedulers, each with its own KV cache and worker groups.
    #[reload(epoch)]
    pub data_parallel_size: NonZeroUsize,
    /// The host whose engine processes serve requests, where a rank without a host runs.
    #[reload(epoch)]
    pub engine_host: String,
    /// The worker groups: the deployment file's, placed on their hosts, or the command line's
    /// shorthand ([`WorkerGroupConfig::shorthand`]).
    #[reload(by = parallel_worker_groups_effect)]
    pub worker_groups: Vec<WorkerGroupConfig>,
    /// Serving role of this replica (`unified`, `prefill`, or `decode`).
    #[serde(default)]
    #[reload(epoch)]
    pub role: ReplicaRole,
    /// Optional heterogeneous execution-pool specifications (`[[replicas]]`). Empty on expanded
    /// per-replica engine configurations and homogeneous deployments.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[reload(epoch)]
    pub replicas: Vec<ReplicaConfig>,
}

/// Everything an epoch's engine processes are built from.
///
/// The leader daemon resolves it once from the serving options and hands the same value to every
/// engine process of the epoch. [`crate::reload::Reload`] is the single authoritative
/// classification of how each field change takes effect ([`EngineConfig::requires_epoch`],
/// [`EngineConfig::build_identity`], and [`EngineConfig::take_generation`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// The build the epoch's engines run: the engine build of the daemon image that started them
    /// ([`crate::ENGINE_BUILD`]) with the lock of the compile environment its sysroot holds
    /// (`builder::sysroot::engine_build`), which every engine reports at its hello. Where the
    /// sysroot lies is no part of it. A daemon that moved to an image of another build, or to a
    /// sysroot that locks another compile environment, serves the epoch on, and its next update
    /// is an epoch, whose engines it starts from its own image (`docs/admin.md`, Updates).
    #[reload(epoch)]
    pub executable: String,
    /// The model and its numerical representation.
    #[reload(epoch)]
    pub model: ModelConfig,
    /// The ranks' division of the model and the requests.
    #[reload(fields)]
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
    /// The builder cache and job bounds each engine process builds and finds its modules through,
    /// read at the process's start.
    #[serde(default)]
    #[reload(epoch)]
    pub builder: BuilderConfig,
    #[reload(fields)]
    pub worker: WorkerConfig,
    /// Pre-switch colocated sanitizer configuration (`sanitizer_config`).
    #[serde(default)]
    #[reload(fields)]
    pub sanitizer: SanitizerConfig,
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
    ///
    /// A configuration's packages are shared, never copied (`GraphOptions::package` states why):
    /// every clone of the configuration, one per request the engine lowers among them, takes a
    /// reference to them.
    #[serde(default)]
    #[reload(generation)]
    pub package: Option<std::sync::Arc<Package>>,
    /// The built-in packages (`hlse-builtins`: the model families, layers, kernels,
    /// protocols, schedules, runner and probes every deployment is served with), as the engines
    /// build them from the HLSE source tree the executable was built from. Its digest covers
    /// every path package it depends on, so an edit of a built-in kernel or model is a change of
    /// a module, which a kernel generation takes like a change of the deployment's package. A
    /// record an executable that compiled its built-in packages in wrote names none (the empty
    /// package), which differs from every package read from a source tree. Shared as `package`
    /// is.
    #[serde(default)]
    #[reload(generation)]
    pub builtins: std::sync::Arc<Package>,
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

    /// Partitions a scheduler-based expert union (`expert_union()` with no dedicated `Experts`
    /// group) into contiguous per-host intra-node expert unions.
    ///
    /// Each host's ranks exchange routed experts strictly over intra-node NVLink peers:
    /// - A single-host union yields one partition covering every group on that host.
    /// - A multi-host deployment (`hosts = [r0, r1]`, `data_parallel_size = 8`,
    ///   `expert_parallel = true`) yields one independent intra-node expert union per host when
    ///   every host holds a single contiguous run of equal size `per_host >= 2` (for example two
    ///   4-GPU `DEP4` unions).
    ///
    /// Returns `Ok(None)` when `self` is not a scheduler-based expert union (either
    /// `!self.expert_union()` or a dedicated `WorkerGroupRole::Experts` union).
    ///
    /// # Errors
    ///
    /// Returns an error when a multi-host scheduler expert union interleaves hosts across
    /// non-contiguous groups, assigns unequal rank counts across hosts, or places fewer than 2
    /// ranks on a host.
    pub fn expert_union_host_partitions(
        &self,
    ) -> anyhow::Result<Option<Vec<HostUnionPartition<'_>>>> {
        let groups = &self.parallel.worker_groups;
        let dedicated = groups
            .iter()
            .any(|group| group.role == WorkerGroupRole::Experts);
        if !self.expert_union() || dedicated {
            return Ok(None);
        }
        if groups.is_empty() {
            return Ok(Some(Vec::new()));
        }

        let mut runs: Vec<(&str, usize, usize)> = Vec::new();
        let mut seen_hosts = std::collections::BTreeSet::new();
        for (index, group) in groups.iter().enumerate() {
            let Some(host) = group.ranks.first().map(|rank| rank.host.as_str()) else {
                anyhow::bail!(
                    "worker group `{}` in an expert union has no placed rank",
                    group.id
                );
            };
            if let Some(last) = runs.last_mut()
                && last.0 == host
            {
                last.2 = index + 1;
            } else {
                if !seen_hosts.insert(host) {
                    anyhow::bail!(
                        "the {} schedulers sharing routed experts (`moe_config.expert_parallel`) \
                         interleave host `{host}` across non-contiguous worker groups: each \
                         host's intra-node expert union must occupy one contiguous run",
                        self.parallel.data_parallel_size,
                    );
                }
                runs.push((host, index, index + 1));
            }
        }

        let per_host = runs[0].2 - runs[0].1;
        if runs.len() > 1 {
            let unequal = runs.iter().any(|&(_, start, end)| end - start != per_host);
            if unequal || per_host < 2 {
                let summary: Vec<String> = runs
                    .iter()
                    .map(|&(host, start, end)| format!("{host} ({})", end - start))
                    .collect();
                anyhow::bail!(
                    "the {} schedulers sharing routed experts (`moe_config.expert_parallel`) span \
                     {} hosts [{}]: each host's intra-node expert union must hold an equal count \
                     of at least 2 ranks",
                    self.parallel.data_parallel_size,
                    runs.len(),
                    summary.join(", "),
                );
            }
        }

        Ok(Some(
            runs.into_iter()
                .map(|(host, start, end)| (host, &groups[start..end]))
                .collect(),
        ))
    }

    /// Expands this deployment configuration into one self-contained [`EngineConfig`] per
    /// independent replica (or intra-host expert union).
    ///
    /// - When [`ParallelConfig::replicas`] is non-empty, each pool specification inherits every
    ///   unset option from `self`, applies its overrides (role, parallelism, worker groups, MoE,
    ///   CUDA graphs, scheduler, speculation, capacity), and recursively expands into independent
    ///   replicas or intra-host expert unions with `parallel.replicas` cleared.
    /// - When [`ParallelConfig::replicas`] is empty, splits multi-host scheduler expert unions
    ///   into one intra-host union per host (`expert_union_host_partitions`), keeps single-host
    ///   expert unions and `data_parallel_size == 1` as one replica, and otherwise chunks
    ///   `worker_groups` into `data_parallel_size` independent replicas.
    ///
    /// # Errors
    ///
    /// Fails when a pool's `mem_fraction_static`, `worker_groups`, or `expert_union_host_partitions`
    /// is invalid, or when `worker_groups` do not divide evenly into independent replicas.
    pub fn expand_replicas(&self) -> anyhow::Result<Vec<Self>> {
        if !self.parallel.replicas.is_empty() {
            let mut expanded = Vec::new();
            for (index, spec) in self.parallel.replicas.iter().enumerate() {
                let mut pool = self.clone();
                pool.parallel.replicas.clear();
                pool.parallel.role = spec.role;
                let tp = spec
                    .tensor_parallel_size
                    .unwrap_or(self.parallel.tensor_parallel_size);
                let dp = spec.data_parallel_size.unwrap_or(NonZeroUsize::MIN);
                pool.parallel.tensor_parallel_size = tp;
                pool.parallel.data_parallel_size = dp;
                if let Some(device) = &spec.device {
                    pool.device = device.clone();
                }
                if let Some(moe) = &spec.moe {
                    pool.moe = moe.clone();
                }
                if let Some(cuda_graph) = &spec.cuda_graph {
                    pool.cuda_graph = cuda_graph.clone();
                }
                if let Some(scheduler) = &spec.scheduler {
                    pool.scheduler = scheduler.clone();
                }
                if let Some(speculative) = &spec.speculative {
                    pool.speculative = speculative.clone();
                }
                if let Some(max_running_requests) = spec.max_running_requests {
                    pool.max_running_requests = max_running_requests;
                }
                if let Some(max_num_batched_tokens) = spec.max_num_batched_tokens {
                    pool.max_num_batched_tokens = Some(max_num_batched_tokens);
                }
                if let Some(fraction) = spec.mem_fraction_static {
                    anyhow::ensure!(
                        fraction.is_finite() && fraction > 0.0 && fraction <= 1.0,
                        "invalid `replicas[{index}].mem_fraction_static`: {fraction} must be \
                         finite and in (0, 1]"
                    );
                    pool.mem_fraction_static = fraction;
                }
                let host = spec
                    .engine_host
                    .clone()
                    .or_else(|| {
                        spec.worker_groups
                            .as_ref()
                            .and_then(|groups| {
                                groups.iter().flat_map(|group| group.ranks.iter()).next()
                            })
                            .map(|rank| rank.host.trim())
                            .filter(|host| !host.is_empty())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| self.parallel.engine_host.clone());
                pool.parallel.engine_host = host.clone();
                pool.parallel.worker_groups = match &spec.worker_groups {
                    Some(stated) => {
                        WorkerGroupConfig::place(stated.clone(), &host).map_err(|error| {
                            anyhow::anyhow!("placing `replicas[{index}].worker_groups`: {error:#}")
                        })?
                    }
                    None => WorkerGroupConfig::shorthand(&host, &pool.device, tp.get(), dp.get())
                        .map_err(|error| {
                        anyhow::anyhow!("resolving `replicas[{index}]` ranks: {error:#}")
                    })?,
                };
                expanded.extend(pool.expand_replicas()?);
            }
            return Ok(expanded);
        }

        if let Some(partitions) = self.expert_union_host_partitions()? {
            if partitions.len() <= 1 {
                return Ok(vec![self.clone()]);
            }
            return partitions
                .into_iter()
                .map(|(host, host_groups)| {
                    let per_host = NonZeroUsize::new(host_groups.len()).ok_or_else(|| {
                        anyhow::anyhow!(
                            "intra-host expert union on `{host}` has zero worker groups"
                        )
                    })?;
                    let mut replica = self.clone();
                    replica.parallel.data_parallel_size = per_host;
                    replica.parallel.worker_groups = host_groups.to_vec();
                    replica.parallel.engine_host = host.to_owned();
                    Ok(replica)
                })
                .collect();
        }
        let count = self.parallel.data_parallel_size.get();
        if count == 1 || self.expert_union() {
            return Ok(vec![self.clone()]);
        }
        let groups = &self.parallel.worker_groups;
        anyhow::ensure!(
            !groups.is_empty() && groups.len().is_multiple_of(count),
            "the worker groups must form {count} equal independent replicas"
        );
        Ok(groups
            .chunks(groups.len() / count)
            .map(|chunk| {
                let mut replica = self.clone();
                replica.parallel.data_parallel_size = NonZeroUsize::MIN;
                replica.parallel.worker_groups = chunk.to_vec();
                if let Some(first) = chunk.iter().flat_map(|group| group.ranks.iter()).next() {
                    replica.parallel.engine_host = first.host.clone();
                }
                replica
            })
            .collect())
    }

    /// Whether moving an engine from `self` to `next` requires starting a new epoch, according
    /// to the single authoritative [`crate::reload::Reload`] classification on [`EngineConfig`].
    ///
    /// Directional options (`kv_cache.prefix_caching`, `kv_cache.host_tier`,
    /// `mem_fraction_static`, and per-group `queue_depth` / lowered `mem_fraction_static`) are
    /// classified in place (`UpdateKind::Step`) when switched off or lowered, and as `UpdateKind::Epoch`
    /// only when switched on or raised.
    pub fn requires_epoch(&self, next: &Self) -> bool {
        crate::reload::UpdateKinds::of(&crate::reload::changes(Some(self), next))
            .has(crate::reload::UpdateKind::Epoch)
    }

    /// Deterministic SHA-256 identity of every option of `self` whose [`crate::reload::Reload`]
    /// declaration can build a new epoch (`previous == None` yields [`crate::reload::UpdateKind::Epoch`]).
    ///
    /// Derived directly from the single `#[reload(...)]` attributes on [`EngineConfig`] and its
    /// sub-configurations, so adding or reclassifying a field updates both
    /// [`Self::requires_epoch`] and `build_identity` together.
    pub fn build_identity(&self) -> String {
        crate::reload::epoch_identity(self)
    }

    /// Replaces every live step-tuned field on `self` with `tuning` as one whole snapshot.
    ///
    /// Exhaustively destructures [`Tuning`] so adding a step-tuned field forces updating this
    /// method at compile time.
    pub fn apply_tuning(&mut self, tuning: &Tuning) {
        let Tuning {
            revision: _,
            chunked_prefill_size: _,
            max_batch: _,
            max_num_batched_tokens,
            max_queued_requests: _,
            queue_depths,
            prefix_caching,
            host_tier,
            copy_budget,
            report_period,
            watchdog_timeout,
            sanitizer,
            nvtx_ranges,
            kernel_records,
            kv_events,
            starvation_timeout: _,
            prefetch_min_tokens: _,
            balance_abs_threshold: _,
            balance_rel_threshold: _,
            schedule_fuel: _,
            prefetch_timeout_base,
            prefetch_timeout_per_ki_token,
            lease,
            boundary_interval,
            checkpoint_interval,
        } = tuning;
        self.max_num_batched_tokens = *max_num_batched_tokens;
        self.scheduler.apply_tuning(tuning);
        self.kv_cache.prefix_caching = *prefix_caching;
        self.kv_cache.host_tier = *host_tier;
        self.kv_cache.boundary_interval = *boundary_interval;
        self.kv_cache.checkpoint_interval = *checkpoint_interval;
        self.kv_cache.prefetch_timeout_base = *prefetch_timeout_base;
        self.kv_cache.prefetch_timeout_per_ki_token = *prefetch_timeout_per_ki_token;
        self.kv_cache.lease = *lease;
        self.worker.watchdog_timeout = *watchdog_timeout;
        self.worker.report_period = *report_period;
        self.worker.copy_budget = *copy_budget;
        self.sanitizer = *sanitizer;
        self.profiling.nvtx_ranges = *nvtx_ranges;
        self.profiling.kernel_records.clone_from(kernel_records);
        self.kv_events.clone_from(kv_events);
        for group in &mut self.parallel.worker_groups {
            if let Some(depth) = queue_depths.get(group.id.0.as_str()) {
                group.queue_depth = depth.get();
            }
        }
    }

    /// Takes from `target` every option whose [`crate::reload::Reload`] effect is
    /// [`crate::reload::UpdateKind::Generation`] (the graph options: buckets, `max_logprobs`,
    /// `speculative_config`, `package`, and `builtins`): what a relaunch and a standby start from
    /// once the generation committed.
    pub fn take_generation(&mut self, target: &EngineConfig) {
        crate::reload::Reload::take(self, target, crate::reload::UpdateKind::Generation);
    }

    /// The options this configuration's kernel generations capture the CUDA graphs for
    /// ([`GraphOptions`]).
    pub fn graph_options(&self) -> GraphOptions {
        GraphOptions {
            cuda_graph: self.cuda_graph.clone(),
            max_logprobs: self.max_logprobs,
            num_speculative_tokens: self.speculative.num_speculative_tokens(),
            rejection_sample_method: self.speculative.rejection_sample_method,
            draft_sample_method: self.speculative.draft_sample_method,
            synthetic_acceptance_length: self.speculative.synthetic_acceptance_length,
            drafter: self.speculative.drafter_source(),
            package: self.package.clone(),
            builtins: std::sync::Arc::clone(&self.builtins),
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
        crate::reload::canonical_sha256(self)
    }
}

/// Opaque soft state of one `hlse::Checkpointable` policy (`Schedule`, `Allocator`,
/// `KvConnector`, or `Controller`), carried across epoch launches, engine RPCs, and daemon
/// checkpoints/switchovers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyState {
    /// Policy interface name (`"Schedule"`, `"Allocator"`, `"KvConnector"`, or `"Controller"`).
    pub interface: String,
    /// Registration key within the interface (e.g. `"schedule"`, `"allocator"`, `"kv"`, `"layout"`).
    pub key: String,
    /// Opaque bytes returned by `hlse::Checkpointable::save` (passed back to `restore`).
    pub state: Vec<u8>,
}

impl From<crate::request::wire::PolicyState> for PolicyState {
    fn from(wire: crate::request::wire::PolicyState) -> Self {
        Self {
            interface: wire.interface,
            key: wire.key,
            state: wire.state,
        }
    }
}

impl From<PolicyState> for crate::request::wire::PolicyState {
    fn from(policy: PolicyState) -> Self {
        Self {
            interface: policy.interface,
            key: policy.key,
            state: policy.state,
        }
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
    /// deployment's worker groups or `[[replicas]]` state them.
    #[serde(default)]
    pub replica: u32,
    /// Prefix-sum base global scheduler ordinal for this replica (the sum of preceding replicas'
    /// `data_parallel_size` scheduler counts), so scheduler `local` of this replica has unique
    /// global ordinal `scheduler_base + local` across both homogeneous and heterogeneous pools.
    /// It offsets the ports of each scheduler's own endpoints (`kv_events_config.endpoint`) and
    /// keys precopy ownership without collision.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub scheduler_base: u32,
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
    /// Persisted soft state of the deployment's `hlse::Checkpointable` policies (`Schedule`,
    /// `Allocator`, `KvConnector`, `Controller`), handed down by the leader daemon on every
    /// epoch launch and restored before the engine's first scheduling step or controller call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub policy_states: Vec<PolicyState>,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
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
            scheduler_base: 0,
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
            policy_states: Vec::new(),
        }
    }

    /// Whether this engine starts parked: it states the engine it succeeds, whose storage it
    /// maps read-only until it is promoted. A switch's target and a standby both start so.
    pub fn parked(&self) -> bool {
        self.predecessor.is_some()
    }

    /// Global scheduler ordinal for local scheduler `local` within this replica.
    ///
    /// Uses the prefix-sum [`Self::scheduler_base`] when set (supporting heterogeneous replicas
    /// with mixed scheduler counts, e.g. `DEP4 + TP4`), and falls back to the homogeneous
    /// `replica * data_parallel_size` base for legacy or synthetic launches with
    /// `scheduler_base == 0 && replica > 0`.
    pub fn scheduler_ordinal(&self, local: u32) -> anyhow::Result<u32> {
        let base = if self.scheduler_base != 0 || self.replica == 0 {
            self.scheduler_base
        } else {
            let per_replica =
                u32::try_from(self.engine_config.parallel.data_parallel_size.get())
                    .map_err(|_| anyhow::anyhow!("replica scheduler count exceeds u32::MAX"))?;
            self.replica
                .checked_mul(per_replica)
                .ok_or_else(|| anyhow::anyhow!("global scheduler ordinal overflow"))?
        };
        base.checked_add(local)
            .ok_or_else(|| anyhow::anyhow!("global scheduler ordinal overflow"))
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
    /// Optional byte cap on the page moves one batch carries and the host-tier stores in flight
    /// (`worker_config.copy_budget`). `None` is no cap.
    pub copy_budget: Option<u64>,
    /// Optional reporting interval for each process and scheduler (`worker_config.report_period`).
    pub report_period: Option<Duration>,
    /// Optional stall bound before a worker job is reported stalled
    /// (`worker_config.watchdog_timeout`).
    pub watchdog_timeout: Option<Duration>,
    /// Pre-switch colocated sanitizer configuration (`sanitizer_config`).
    pub sanitizer: SanitizerConfig,
    /// Whether the processes emit their NVTX ranges (`profiling_config.nvtx_ranges`).
    pub nvtx_ranges: bool,
    /// Where the processes write the kernels' CUPTI records, while set
    /// (`profiling_config.kernel_records`).
    #[serde(default)]
    pub kernel_records: Option<std::path::PathBuf>,
    /// Where and how the schedulers publish their KV events (`kv_events_config`).
    #[serde(default)]
    pub kv_events: KvEventsConfig,
    /// Optional starvation bound for running requests (`scheduler_config.starvation_timeout`).
    pub starvation_timeout: Option<Duration>,
    /// Optional smallest prefix-hit deepening worth fetching (`scheduler_config.prefetch_min_tokens`).
    pub prefetch_min_tokens: Option<u32>,
    /// Cache-aware load-imbalance absolute threshold (`scheduler_config.balance_abs_threshold`).
    pub balance_abs_threshold: usize,
    /// Cache-aware load-imbalance relative threshold (`scheduler_config.balance_rel_threshold`).
    pub balance_rel_threshold: f64,
    /// Wasmtime fuel per call into the deployment's schedule (`scheduler_config.schedule_fuel`).
    pub schedule_fuel: NonZeroU64,
    /// Optional base copy timeout before giving up (`kv_cache_config.prefetch_timeout_base`).
    pub prefetch_timeout_base: Option<Duration>,
    /// Optional additional copy timeout per 1024 tokens
    /// (`kv_cache_config.prefetch_timeout_per_ki_token`).
    pub prefetch_timeout_per_ki_token: Option<Duration>,
    /// Optional maximum prefill-to-decode KV handoff lease (`kv_cache_config.lease`).
    pub lease: Option<Duration>,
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
            sanitizer: config.sanitizer,
            nvtx_ranges: config.profiling.nvtx_ranges,
            kernel_records: config.profiling.kernel_records.clone(),
            kv_events: config.kv_events.clone(),
            starvation_timeout: config.scheduler.starvation_timeout,
            prefetch_min_tokens: config.scheduler.prefetch_min_tokens,
            balance_abs_threshold: config.scheduler.balance_abs_threshold,
            balance_rel_threshold: config.scheduler.balance_rel_threshold,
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
        let Self {
            revision,
            chunked_prefill_size,
            max_batch,
            max_num_batched_tokens,
            max_queued_requests,
            queue_depths,
            prefix_caching,
            host_tier,
            copy_budget,
            report_period,
            watchdog_timeout,
            sanitizer,
            nvtx_ranges,
            kernel_records,
            kv_events,
            starvation_timeout,
            prefetch_min_tokens,
            balance_abs_threshold,
            balance_rel_threshold,
            schedule_fuel,
            prefetch_timeout_base,
            prefetch_timeout_per_ki_token,
            lease,
            boundary_interval,
            checkpoint_interval,
        } = self;
        crate::request::wire::Tune {
            id,
            revision: *revision,
            chunked_prefill_size: chunked_prefill_size.map(count),
            max_batch: count(*max_batch),
            max_num_batched_tokens: max_num_batched_tokens.map(count),
            max_queued_requests: max_queued_requests.map(count),
            queue_depths: queue_depths
                .iter()
                .map(|(group, depth)| (group.clone(), count(*depth)))
                .collect(),
            prefix_caching: *prefix_caching,
            host_tier: *host_tier,
            copy_budget: copy_budget.unwrap_or(0),
            report_period_ms: report_period.map(millis),
            watchdog_timeout_ms: watchdog_timeout.map(millis),
            sanitizer: Some(sanitizer.to_wire()),
            nvtx_ranges: *nvtx_ranges,
            kernel_records: kernel_records
                .as_ref()
                .map(|directory| directory.to_string_lossy().into_owned()),
            kv_events_endpoint: kv_events.endpoint.clone(),
            kv_events_replay_endpoint: kv_events.replay_endpoint.clone(),
            kv_events_topic: kv_events.topic.clone(),
            kv_events_buffer_steps: count(kv_events.buffer_steps),
            starvation_timeout_ms: starvation_timeout.map(millis),
            prefetch_min_tokens: *prefetch_min_tokens,
            balance_abs_threshold: Some(u32::try_from(*balance_abs_threshold).unwrap_or(u32::MAX)),
            balance_rel_threshold: Some(*balance_rel_threshold),
            schedule_fuel: Some(schedule_fuel.get()),
            prefetch_timeout_base_ms: prefetch_timeout_base.map(millis),
            prefetch_timeout_per_ki_token_ms: prefetch_timeout_per_ki_token.map(millis),
            lease_ms: lease.map(millis),
            boundary_interval: Some(boundary_interval.get()),
            checkpoint_interval: Some(checkpoint_interval.get()),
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
        let balance_abs_threshold = command
            .balance_abs_threshold
            .map_or(DEFAULT_BALANCE_ABS_THRESHOLD, |v| v as usize);
        let balance_rel_threshold = match command.balance_rel_threshold {
            Some(v) if v.is_finite() && v >= 0.0 => v,
            Some(_) => return None,
            None => DEFAULT_BALANCE_REL_THRESHOLD,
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
            copy_budget: (command.copy_budget > 0).then_some(command.copy_budget),
            report_period: command.report_period_ms.map(Duration::from_millis),
            watchdog_timeout: command.watchdog_timeout_ms.map(Duration::from_millis),
            sanitizer: match command.sanitizer.as_ref() {
                Some(sanitizer) => SanitizerConfig::from_wire(sanitizer)?,
                None => SanitizerConfig::default(),
            },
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
            starvation_timeout: command.starvation_timeout_ms.map(Duration::from_millis),
            prefetch_min_tokens: command.prefetch_min_tokens,
            balance_abs_threshold,
            balance_rel_threshold,
            schedule_fuel,
            prefetch_timeout_base: command.prefetch_timeout_base_ms.map(Duration::from_millis),
            prefetch_timeout_per_ki_token: command
                .prefetch_timeout_per_ki_token_ms
                .map(Duration::from_millis),
            lease: command.lease_ms.map(Duration::from_millis),
            boundary_interval,
            checkpoint_interval,
        })
    }
}

#[cfg(test)]
pub(crate) fn sample_engine() -> EngineConfig {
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
            role: ReplicaRole::Unified,
            replicas: Vec::new(),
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
        builder: BuilderConfig::default(),
        worker: WorkerConfig::default(),
        sanitizer: SanitizerConfig::default(),
        speculative: SpeculativeConfig::default(),
        video: VideoConfig::default(),
        processor_options: serde_json::Map::new(),
        chat: Default::default(),
        profiling: ProfilingConfig::default(),
        kv_events: KvEventsConfig::default(),
        package: None,
        builtins: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(
            crate::reload::canonical_sha256(&first),
            crate::reload::canonical_sha256(&second)
        );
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
        // are all Step values and leave build_identity unchanged.
        let mut deeper = base.clone();
        deeper.parallel.worker_groups[0].queue_depth = 4;
        assert!(!base.requires_epoch(&deeper));

        let mut step_policies = base.clone();
        step_policies.scheduler.schedule_fuel = NonZeroU64::new(50_000_000).unwrap();
        step_policies.scheduler.starvation_timeout = Some(Duration::from_secs(12));
        step_policies.scheduler.prefetch_min_tokens = Some(512);
        step_policies.kv_cache.prefetch_timeout_base = Some(Duration::from_millis(500));
        step_policies.kv_cache.prefetch_timeout_per_ki_token = Some(Duration::from_millis(100));
        step_policies.kv_cache.lease = Some(Duration::from_secs(15));
        step_policies.kv_cache.boundary_interval = NonZeroU32::new(32).unwrap();
        step_policies.kv_cache.checkpoint_interval = NonZeroU32::new(128).unwrap();
        assert!(!base.requires_epoch(&step_policies));
        assert_eq!(base.build_identity(), step_policies.build_identity());
        let step_changes = crate::reload::changes(Some(&base), &step_policies);
        assert_eq!(
            crate::reload::UpdateKinds::of(&step_changes).heaviest(),
            Some(crate::reload::UpdateKind::Step)
        );

        // Epoch-shaping fields (e.g. standby, write_protection) still require an epoch and change
        // build_identity.
        let mut standby = base.clone();
        standby.worker.standby = true;
        assert!(base.requires_epoch(&standby));
        assert_ne!(base.build_identity(), standby.build_identity());

        let mut off_wp = base.clone();
        off_wp.kv_cache.write_protection = WriteProtection::Off;
        assert!(base.requires_epoch(&off_wp));
        assert_ne!(base.build_identity(), off_wp.build_identity());
        assert_ne!(base.layout().identity(), off_wp.layout().identity());

        // Generation options do not require an epoch and leave build_identity unchanged.
        let mut generation = base.clone();
        generation.max_logprobs = 5;
        assert!(!base.requires_epoch(&generation));
        assert_eq!(base.build_identity(), generation.build_identity());
    }

    #[test]
    fn tuning_wire_roundtrip_and_apply_tuning_replace_every_step_field() {
        let base = sample_engine();
        let mut target = base.clone();
        target.max_num_batched_tokens = NonZeroUsize::new(2048);
        target.scheduler.chunked_prefill_size = NonZeroUsize::new(512);
        target.scheduler.max_batch = positive(32);
        target.scheduler.max_queued_requests = NonZeroUsize::new(64);
        target.scheduler.schedule_fuel = NonZeroU64::new(42_000_000).unwrap();
        target.scheduler.starvation_timeout = Some(Duration::from_secs(11));
        target.scheduler.prefetch_min_tokens = Some(256);
        target.scheduler.balance_abs_threshold = 48;
        target.scheduler.balance_rel_threshold = 2.5;
        target.parallel.worker_groups[0].queue_depth = 6;
        target.kv_cache.prefix_caching = false;
        target.kv_cache.host_tier = false;
        target.kv_cache.boundary_interval = NonZeroU32::new(16).unwrap();
        target.kv_cache.checkpoint_interval = NonZeroU32::new(128).unwrap();
        target.kv_cache.prefetch_timeout_base = Some(Duration::from_millis(300));
        target.kv_cache.prefetch_timeout_per_ki_token = Some(Duration::from_millis(75));
        target.kv_cache.lease = Some(Duration::from_secs(20));
        target.worker.copy_budget = Some(16 << 20);
        target.worker.report_period = Some(Duration::from_millis(500));
        target.worker.watchdog_timeout = Some(Duration::from_secs(45));
        target.sanitizer = SanitizerConfig {
            enabled: false,
            timeout: Duration::from_secs(90),
            replay_tokens: positive(2048),
            tolerance: 3.25,
            gpu_budget_fraction: 0.25,
        };
        target.profiling.nvtx_ranges = true;
        target.profiling.kernel_records = Some(std::path::PathBuf::from("/tmp/records"));
        target.kv_events = KvEventsConfig {
            endpoint: Some("tcp://127.0.0.1:5557".to_owned()),
            replay_endpoint: Some("tcp://127.0.0.1:5558".to_owned()),
            topic: "kv.events".to_owned(),
            buffer_steps: positive(64),
        };
        // Keep `target.scheduler` resolved copies aligned with `kv_cache` / `worker`.
        target.scheduler.prefetch_timeout_base = target.kv_cache.prefetch_timeout_base;
        target.scheduler.prefetch_timeout_per_ki_token =
            target.kv_cache.prefetch_timeout_per_ki_token;
        target.scheduler.report_period = target.worker.report_period;
        target.scheduler.lease = target.kv_cache.lease;

        let forward_changes = crate::reload::changes(Some(&base), &target);
        assert!(
            forward_changes
                .iter()
                .all(|change| change.effect == crate::reload::UpdateKind::Step),
            "every mutated field must be a Step change: {forward_changes:?}"
        );

        let tuning = Tuning::of(&target, 9);
        let wire = tuning.command(42);
        let decoded = Tuning::of_command(&wire).expect("valid Tune wire command decodes");
        assert_eq!(decoded, tuning);

        let mut applied = base.clone();
        applied.apply_tuning(&decoded);
        assert_eq!(
            crate::reload::changes(Some(&applied), &target),
            Vec::new(),
            "apply_tuning must converge every step-tuned EngineConfig field"
        );
        assert_eq!(applied, target);

        // Guard against adding a new `#[reload(step)]` field to `EngineConfig` without either
        // covering it in `Tuning` or explicitly classifying it as non-`Tune` (process-start or
        // daemon-only).
        let un_tuned_step_paths: std::collections::BTreeSet<&str> = [
            "device.queue_depth",
            "worker.join_timeout",
            "profiling.span_window",
        ]
        .into_iter()
        .collect();
        let mutated_paths: std::collections::BTreeSet<&str> = forward_changes
            .iter()
            .map(|change| change.path.as_str())
            .collect();
        for change in crate::reload::changes(None, &base) {
            if change.effect == crate::reload::UpdateKind::Step
                && !un_tuned_step_paths.contains(change.path.as_str())
            {
                assert!(
                    mutated_paths.contains(change.path.as_str()),
                    "step field `{}` is not covered by Tuning round-trip test",
                    change.path
                );
            }
        }
    }

    #[test]
    fn take_generation_syncs_all_graph_options_including_packages() {
        let mut serving = sample_engine();
        let mut target = serving.clone();
        target.max_logprobs = 16;
        target.speculative.num_speculative_tokens = Some(3);
        target.speculative.rejection_sample_method = hlse::progress::Rule::Synthetic;
        target.speculative.synthetic_acceptance_length = Some(3.25);
        std::sync::Arc::make_mut(&mut target.builtins).directory = "/tmp/new-builtins".to_owned();
        std::sync::Arc::make_mut(&mut target.builtins).digest = "deadbeef".to_owned();
        target.package = Some(std::sync::Arc::new(Package {
            directory: "/tmp/new-package".to_owned(),
            digest: "cafebabe".to_owned(),
            kernels: Default::default(),
        }));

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
