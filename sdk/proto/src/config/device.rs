//! Device assignment, execution, MoE, CUDA graph, compiler, and worker runtime sections.

use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use hlse::progress::{Drafting, Rule};
use serde::{Deserialize, Serialize};

use super::values::{self, nonzero, positive};
use crate::request::StandbyStorage;

/// The kind of device the command line's shorthand places every rank on (`device_config.device`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    /// A CUDA GPU: each host numbers its ranks' GPUs from zero.
    #[default]
    Cuda,
    /// The host's CPU, which every rank of a host shares.
    Cpu,
    /// PyTorch's meta device: the ranks build their modules' shapes and allocate no storage, so a
    /// launch runs on a host without a GPU.
    Meta,
}

impl DeviceKind {
    /// The kind as the configuration and a rank's device string name it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
            Self::Meta => "meta",
        }
    }

    /// The kind [`Self::name`] names; `None` for a name of no kind.
    pub fn of_name(name: &str) -> Option<Self> {
        [Self::Cuda, Self::Cpu, Self::Meta]
            .into_iter()
            .find(|kind| kind.name() == name)
    }

    /// The device of the rank with index `local` among its host's ranks of this kind: GPU
    /// `local` of the host for a GPU, the kind alone for the devices a host's ranks share.
    pub fn rank_device(self, local: u32) -> RankDevice {
        match self {
            Self::Cuda => RankDevice::cuda(local),
            Self::Cpu | Self::Meta => RankDevice {
                kind: self,
                index: None,
            },
        }
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The device one rank runs on: its kind and, for a device its host numbers, the device's index
/// on the rank's host. A deployment file and a launch write it `KIND[:INDEX]`: `cuda:0`, `cpu`.
///
/// A CUDA device always states its ordinal on the host. The host's CPU and the meta device are
/// shared by the host's ranks and state no index, or one that only tells the memories of ranks
/// apart (a host of one scheduler's ranks per index, as a GPU per scheduler would).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RankDevice {
    pub kind: DeviceKind,
    pub index: Option<u32>,
}

impl RankDevice {
    /// The CUDA device of ordinal `ordinal` on the rank's host.
    pub const fn cuda(ordinal: u32) -> Self {
        Self {
            kind: DeviceKind::Cuda,
            index: Some(ordinal),
        }
    }

    /// The ordinal of a CUDA device on its host; `None` for a device of another kind.
    pub fn cuda_ordinal(&self) -> Option<u32> {
        match self.kind {
            DeviceKind::Cuda => self.index,
            DeviceKind::Cpu | DeviceKind::Meta => None,
        }
    }

    /// Whether several ranks of a group may name this device on one host: the host's CPU, which
    /// every rank of the host shares. Every other device is one rank's.
    pub fn is_shared(&self) -> bool {
        self.kind == DeviceKind::Cpu && self.index.is_none()
    }
}

impl fmt::Display for RankDevice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.index {
            Some(index) => write!(formatter, "{}:{index}", self.kind),
            None => write!(formatter, "{}", self.kind),
        }
    }
}

impl FromStr for RankDevice {
    type Err = anyhow::Error;

    /// Parses `KIND[:INDEX]`, refusing an unknown kind, an index that is no integer, and a CUDA
    /// device that states no ordinal.
    fn from_str(text: &str) -> anyhow::Result<Self> {
        let (name, index) = match text.split_once(':') {
            Some((name, index)) => {
                let index = index.parse::<u32>().map_err(|_| {
                    anyhow::anyhow!("device {text:?}: the index after `:` is no integer")
                })?;
                (name, Some(index))
            }
            None => (text, None),
        };
        let kind = DeviceKind::of_name(name).ok_or_else(|| {
            anyhow::anyhow!("device {text:?}: {name:?} is no device kind (cuda, cpu or meta)")
        })?;
        anyhow::ensure!(
            kind != DeviceKind::Cuda || index.is_some(),
            "device {text:?}: a CUDA device states its ordinal, `cuda:<ordinal>`"
        );
        Ok(Self { kind, index })
    }
}

impl Serialize for RankDevice {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for RankDevice {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Batches a rank keeps in flight when its deployment states no depth: one that the device
/// executes and one that the host prepares meanwhile, so the host's preparation of a step
/// overlaps the device's execution of the step before it, and no more, since a third would only
/// hold its slot's storage idle.
pub const DEFAULT_QUEUE_DEPTH: usize = 2;

/// Rank layout without a deployment file, and product transport
/// (`device_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct DeviceConfig {
    /// Device kind of every rank; `cuda` numbers each host's GPUs from zero.
    #[reload(epoch)]
    pub device: DeviceKind,
    /// Each rank's CUDA device index on its host, in rank order; empty
    /// numbers each host's ranks from zero. A change of the parallel
    /// configuration that does not state it takes the order that leaves
    /// the most weights on the GPUs already holding them.
    #[reload(epoch)]
    pub devices: Vec<u32>,
    /// Hosts after this one the ranks spread across, in equal blocks.
    #[reload(epoch)]
    pub worker_hosts: Vec<String>,
    /// Batches in flight per rank; a deployment group states its own. It holds no storage: a
    /// scheduler keeps this many of a group's batches in flight from its next step on, and one
    /// that holds more lets them end first.
    #[reload(step)]
    pub queue_depth: NonZeroUsize,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            device: DeviceKind::Cuda,
            devices: Vec::new(),
            worker_hosts: Vec::new(),
            queue_depth: positive(DEFAULT_QUEUE_DEPTH),
        }
    }
}

/// Automatic expert load balancing (`moe_config.eplb`), driven by the daemon leader from live
/// `ForwardReport.expert_tokens` observations through zero-downtime
/// `PrepareExperts` / `CommitExperts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EplbConfig {
    /// Minimum seconds between successive live expert rebalances.
    pub rebalance_interval_secs: NonZeroU64,
    /// Sliding observation window length in seconds over `hlse_expert_tokens_total`.
    pub window_secs: NonZeroU64,
    /// Minimum rank-load imbalance ratio (`max_rank_load / mean_rank_load`, strictly `> 1.0`)
    /// required before triggering a rebalance.
    pub min_imbalance_ratio: f64,
    /// Minimum total routed token assignments observed in a layer over the window before
    /// computing a new expert placement for that layer.
    pub min_layer_tokens: NonZeroU64,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

/// Mixture-of-experts parallelism (`moe_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct MoeConfig {
    /// Shard routed experts across the deployment's expert workers, across
    /// schedulers of one rank each, or otherwise over the tensor-parallel
    /// ranks of each scheduler's worker group, each rank holding whole
    /// experts ([`EngineConfig::expert_union`](crate::config::EngineConfig::expert_union)).
    #[reload(epoch)]
    pub expert_parallel: bool,
    /// The rows per rank of the middle capture class of an expert union's steps: a step in which
    /// another member prefills a few prompts while this one decodes, which neither the decode
    /// class nor the class of the union's whole capacity fits well. Not captured when the decode
    /// class reaches it or it is within a quarter of the whole capacity
    /// ([`DEFAULT_BESIDE_ROWS`] unless stated).
    #[reload(epoch)]
    pub beside_rows: NonZeroU32,
    /// Extra redundant physical expert slots added per routed layer
    /// (`experts + redundant_experts`, evenly sharded across the layer's expert ranks, e.g. `4`
    /// on `DEP4` for `384 -> 388`, `97` held/rank). Fixed for the serving epoch so
    /// `CommitExperts` remaps fixed-shape expert stacks and per-rank `slots` tables in place
    /// without CUDA graph recapture.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    #[reload(epoch)]
    pub redundant_experts: u32,
    /// The experts' order: for each routed expert layer, by its module path, the logical expert
    /// ids in the order of the physical slots that hold them, across the layer's expert ranks; a
    /// layer it does not name keeps the checkpoint's order (extended by `redundant_experts`
    /// initial replicas when non-zero). A change is prepared on the copy stream beside the batches
    /// and committed at one computation boundary: the epoch, the graphs' addresses and the
    /// requests stay. An epoch starts with the order stated.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    #[reload(order)]
    pub expert_order: BTreeMap<String, Vec<u32>>,
    /// Optional daemon-driven live expert load balancing (`moe_config.eplb`). Disabled when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[reload(daemon)]
    pub eplb: Option<EplbConfig>,
}

impl Default for MoeConfig {
    fn default() -> Self {
        Self {
            expert_parallel: false,
            beside_rows: DEFAULT_BESIDE_ROWS,
            redundant_experts: 0,
            expert_order: BTreeMap::new(),
            eplb: None,
        }
    }
}

/// The rows per rank of an expert union's middle capture class when the deployment states none
/// (`moe_config.beside_rows`): 1024, the steps of a few prompts' prefill beside the other
/// members' decodes.
pub const DEFAULT_BESIDE_ROWS: NonZeroU32 = nonzero(1024);

/// CUDA graph capture (`cuda_graph_config`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CudaGraphConfig {
    /// Decode batch sizes captured, strictly increasing; the worker's
    /// buckets when unset.
    pub decode_batch_sizes: Option<Vec<NonZeroU32>>,
    /// Prefill token counts captured, strictly increasing; the worker's
    /// buckets when unset.
    pub prefill_token_sizes: Option<Vec<NonZeroU32>>,
}

impl CudaGraphConfig {
    /// The bounds the deployment's captured graphs put on a batch.
    ///
    /// These are the bounds the engine admits a batch under and the bounds a
    /// scheduling policy's declared limits must fit inside
    /// (`crate::buckets::largest_tier`, which both ends read). Absent when the
    /// deployment states no buckets: the worker's own buckets then bound
    /// the batch, and there is no stated figure to hold a policy against.
    pub fn tiers(&self) -> crate::buckets::BucketBounds {
        let sizes = |values: &Option<Vec<NonZeroU32>>| -> Vec<u32> {
            values
                .iter()
                .flatten()
                .map(|size| size.get())
                .collect::<Vec<_>>()
        };
        crate::buckets::largest_tier(
            &sizes(&self.decode_batch_sizes),
            &sizes(&self.prefill_token_sizes),
        )
    }
}

/// The kernel and module builder an engine process compiles and finds its kernels' modules
/// through (`builder_config`, `backends/builder`): its roots and the bounds of its build jobs.
///
/// Every engine process reads it once, at its start, so a change is a new epoch. The job bounds
/// are the host's: every process of the host that builds shares one set of job slots, and each
/// job starts only when the host's available memory holds its toolchain's peak beside the
/// reserve.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BuilderConfig {
    /// Roots searched in this order before the writable root and never written: roots other
    /// hosts share, or one a release ships prebuilt.
    pub read_only_roots: Vec<PathBuf>,
    /// The root compile jobs publish into; the deployment's own directory of the user's cache
    /// directory (`deployments/<name>/modules`) when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub writable_root: Option<PathBuf>,
    /// The directory the compile environments are kept in, one per lock of the compile
    /// environment's project (`<environments>/<SHA-256 of its uv.lock>`), which every build whose
    /// sysroot locks the same environment shares; `environments` of the user's cache directory
    /// when unset. Hosts that should install each lock once state one directory every host mounts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environments: Option<PathBuf>,
    /// The compile jobs the host runs at once, and the compiler processes each job may run.
    pub max_jobs: NonZeroUsize,
    /// Optional explicit host memory, in bytes, compile jobs leave free. When unset (`None`),
    /// derived dynamically as a proportion of live host `MemAvailable`.
    #[serde(
        default,
        with = "values::optional_bytes",
        skip_serializing_if = "Option::is_none"
    )]
    pub host_reserve: Option<u64>,
    /// The host memory one compile job of each toolchain reserves before it starts.
    pub peak_memory: PeakMemory,
    /// Wall-clock deadline enforced on each build job and sanitizer module compilation
    /// (`builder_config.timeout`): five minutes by default.
    #[serde(with = "values::duration")]
    pub timeout: Duration,
}

/// The default wall-clock timeout of a build job (`builder_config.timeout`): five minutes.
pub const DEFAULT_BUILDER_TIMEOUT: Duration = Duration::from_secs(300);

/// Default compile job concurrency derived from the host's available CPU parallelism.
fn default_max_jobs() -> NonZeroUsize {
    std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

impl Default for BuilderConfig {
    /// No read-only root, the deployment's writable root, the user's environments root, host CPU
    /// parallelism for `max_jobs`, dynamic proportional host memory reserve, and a five-minute
    /// job timeout.
    fn default() -> Self {
        Self {
            read_only_roots: Vec::new(),
            writable_root: None,
            environments: None,
            max_jobs: default_max_jobs(),
            host_reserve: None,
            peak_memory: PeakMemory::default(),
            timeout: DEFAULT_BUILDER_TIMEOUT,
        }
    }
}

impl BuilderConfig {
    /// Checks invariants serde cannot express directly on the typed fields.
    pub fn validate(&self) -> Result<(), String> {
        if self.timeout.is_zero() {
            return Err("`builder_config.timeout` must be positive".into());
        }
        Ok(())
    }
}

/// Optional per-toolchain host memory reservation overrides, in bytes
/// (`builder_config.peak_memory`). When unset (`None`), the builder derives concurrency and
/// memory budgets dynamically from host available memory rather than chip-specific estimates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PeakMemory {
    /// Optional reservation for a Triton compile job.
    #[serde(with = "values::optional_bytes")]
    pub triton: Option<u64>,
    /// Optional reservation for a CuTe DSL compile job.
    #[serde(with = "values::optional_bytes")]
    pub cute_dsl: Option<u64>,
    /// Optional reservation for a CUDA compile job.
    #[serde(with = "values::optional_bytes")]
    pub cuda: Option<u64>,
}

/// The options a kernel generation captures the engines' CUDA graphs for: the buckets
/// (`cuda_graph_config`), the candidates every sampling graph computes for a scored row
/// (`max_logprobs`), the drafts a verification holds at most
/// (`speculative_config.num_speculative_tokens`), the rule by which it accepts them
/// (`rejection_sample_method`, `synthetic_acceptance_length`), which the model reads when it opens,
/// the drafter released as a checkpoint of its own (`speculative_config.model`, `model_dir`), and
/// the deployment's and built-in packages, whose model, kernels and probes the graphs launch
/// ([`EngineConfig::graph_options`](crate::config::EngineConfig::graph_options)). A generation
/// whose buckets, candidates, drafts, acceptance rule or drafter differ from the serving one's
/// opens its model and captures every graph again ([`GraphOptions::reshapes`]); one whose packages
/// alone differ keeps the shapes and captures again the graphs whose launches its model changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphOptions {
    pub cuda_graph: CudaGraphConfig,
    pub max_logprobs: u32,
    pub num_speculative_tokens: u32,
    /// How a verification accepts its drafts (`speculative_config.rejection_sample_method`),
    /// which the model reads when it opens.
    #[serde(default)]
    pub rejection_sample_method: Rule,
    /// How the drafter chooses its drafts (`speculative_config.draft_sample_method`), which the
    /// model reads when it opens.
    #[serde(default, skip_serializing_if = "Drafting::is_default")]
    pub draft_sample_method: Drafting,
    /// The mean tokens a verification commits under the synthetic method
    /// (`speculative_config.synthetic_acceptance_length`), read with the method.
    #[serde(default)]
    pub synthetic_acceptance_length: Option<f32>,
    /// The drafter released as a checkpoint of its own, which the model opens as its checkpoint's
    /// `drafter` component (`speculative_config.model_dir`, where the leader resolved
    /// `speculative_config.model` to: [`crate::config::SpeculativeConfig::drafter_source`]);
    /// `None` for a model that drafts with the drafter its own checkpoint carries. The options
    /// a leader sends its engines name a directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
    /// The deployment's root package the model computes with
    /// ([`EngineConfig::package`](crate::config::EngineConfig::package)): another source builds
    /// another module, which computes another forward and whose probes may attach to other kernels,
    /// so every graph is captured again.
    ///
    /// A generation's packages never change while it serves, and every request an engine handles
    /// reads them (its handler and processor modules are named by them), so they are shared rather
    /// than copied: a package states every kernel source of its closure by digest, thousands of
    /// strings a copy per request would allocate and free again.
    #[serde(default)]
    pub package: Option<Arc<Package>>,
    /// The built-in packages the model computes with
    /// ([`EngineConfig::builtins`](crate::config::EngineConfig::builtins)), shared as `package` is.
    #[serde(default)]
    pub builtins: Arc<Package>,
}

impl GraphOptions {
    /// Whether these options shape a runner otherwise than `serving`: other buckets, candidates
    /// or drafts, another acceptance rule, which the model holds from its open and every
    /// verification's graph launches with, or another drafter, whose weights and layers every
    /// verification's graph launches with, so each is captured again. Options that differ in
    /// their packages alone keep every runner's shape.
    pub fn reshapes(&self, serving: &Self) -> bool {
        self.cuda_graph != serving.cuda_graph
            || self.max_logprobs != serving.max_logprobs
            || self.num_speculative_tokens != serving.num_speculative_tokens
            || self.rejection_sample_method != serving.rejection_sample_method
            || self.draft_sample_method != serving.draft_sample_method
            || self.synthetic_acceptance_length != serving.synthetic_acceptance_length
            || self.drafter != serving.drafter
    }
}

/// The sizes of wire buckets: `sizes` when `stated`, every one nonzero, and the worker's own
/// buckets otherwise.
fn stated_sizes(
    sizes: Vec<u32>,
    stated: bool,
    what: &str,
) -> Result<Option<Vec<NonZeroU32>>, String> {
    if !stated {
        return Ok(None);
    }
    sizes
        .into_iter()
        .map(|size| NonZeroU32::new(size).ok_or_else(|| format!("a {what} of zero")))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// The wire buckets of `sizes`: the sizes, and whether the buckets state them.
fn wire_sizes(sizes: Option<&Vec<NonZeroU32>>) -> (Vec<u32>, bool) {
    match sizes {
        Some(sizes) => (sizes.iter().map(|size| size.get()).collect(), true),
        None => (Vec::new(), false),
    }
}

impl From<&GraphOptions> for crate::common::GraphOptions {
    fn from(options: &GraphOptions) -> Self {
        let (decode_batch_sizes, decode_stated) =
            wire_sizes(options.cuda_graph.decode_batch_sizes.as_ref());
        let (prefill_token_sizes, prefill_stated) =
            wire_sizes(options.cuda_graph.prefill_token_sizes.as_ref());
        Self {
            decode_batch_sizes,
            decode_stated,
            prefill_token_sizes,
            prefill_stated,
            max_logprobs: options.max_logprobs,
            num_speculative_tokens: options.num_speculative_tokens,
            rejection_sample_method: options.rejection_sample_method.code() as u32,
            draft_sample_method: match options.draft_sample_method {
                Drafting::Argmax => 0,
                Drafting::Sampled => 1,
            },
            synthetic_acceptance_length: options.synthetic_acceptance_length,
            drafter: options.drafter.clone(),
            package: options
                .package
                .as_ref()
                .map(|package| package.directory.clone()),
            package_digest: options
                .package
                .as_ref()
                .map(|package| package.digest.clone())
                .unwrap_or_default(),
            builtins: options.builtins.directory.clone(),
            builtins_digest: options.builtins.digest.clone(),
            package_kernels: options
                .package
                .as_ref()
                .map(|package| package.wire_kernels())
                .unwrap_or_default(),
            builtins_kernels: options.builtins.wire_kernels(),
        }
    }
}

impl TryFrom<crate::common::GraphOptions> for GraphOptions {
    type Error = String;

    /// The options a `Prepare` states; a bucket size of zero, and a rejection
    /// sample method the wire does not number, are refused.
    fn try_from(wire: crate::common::GraphOptions) -> Result<Self, String> {
        Ok(Self {
            cuda_graph: CudaGraphConfig {
                decode_batch_sizes: stated_sizes(
                    wire.decode_batch_sizes,
                    wire.decode_stated,
                    "decode batch size",
                )?,
                prefill_token_sizes: stated_sizes(
                    wire.prefill_token_sizes,
                    wire.prefill_stated,
                    "prefill token size",
                )?,
            },
            max_logprobs: wire.max_logprobs,
            num_speculative_tokens: wire.num_speculative_tokens,
            rejection_sample_method: Rule::of(wire.rejection_sample_method as usize)
                .map_err(|error| error.to_string())?,
            draft_sample_method: match wire.draft_sample_method {
                0 => Drafting::Argmax,
                1 => Drafting::Sampled,
                other => return Err(format!("a draft sample method numbered {other}")),
            },
            synthetic_acceptance_length: wire.synthetic_acceptance_length,
            drafter: wire.drafter,
            package: wire.package.map(|directory| {
                Arc::new(Package {
                    directory,
                    digest: wire.package_digest,
                    kernels: Package::kernels_of(wire.package_kernels),
                })
            }),
            builtins: Arc::new(Package {
                directory: wire.builtins,
                digest: wire.builtins_digest,
                kernels: Package::kernels_of(wire.builtins_kernels),
            }),
        })
    }
}

/// The worker processes (`worker_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct WorkerConfig {
    /// Time a job of a rank's worker may stay in flight before it is reported `Stalled`, which
    /// fails the epoch: its worker group is replaced, and an update on trial rolls back. Defaults
    /// to [`DEFAULT_WATCHDOG_TIMEOUT`] (`150s`); setting `None` explicitly disables stall
    /// reporting. Every main process's watchdog takes a change at its engine's next step values
    /// ([`Tuning`](crate::config::Tuning)).
    #[serde(with = "values::optional_duration")]
    #[reload(step)]
    pub watchdog_timeout: Option<Duration>,
    /// How long the main processes of an epoch whose ranks span several hosts
    /// wait for one another as they start: the scheduler node for every peer's
    /// registration, a peer for the scheduler node's acceptance, and every
    /// process for the others at the ranks' host-group rendezvous. A process
    /// that is connected and then exits or loses its host fails the start at
    /// once; the bound covers a process that never arrives. Only a start reads it, so a change
    /// moves no running process: the next start of a process (a relaunch, a standby, another
    /// epoch) waits as long as it states.
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub join_timeout: Duration,
    /// Keep a standby beside every worker group: it maps the group's
    /// retained weights and cache, captures its graphs and parks, and
    /// replaces the group when it fails instead of a relaunch. A group whose
    /// ranks all run on the engine's host and that shares no expert world
    /// keeps a standby rank group of its own; the groups of an expert world,
    /// or a group on several nodes, keep a standby epoch: a second launch of
    /// every group of the failure domain, with communicators of its own,
    /// promoted together when one of them fails. Each standby rank holds a
    /// CUDA context, graph pools and workspaces of its own, which the storage
    /// `mem_fraction_static` leaves must hold.
    #[reload(epoch)]
    pub standby: bool,
    /// How a parked standby (a group's, a failure domain's epoch, or a hot
    /// update's engine) keeps the device storage of its graph pools, scratch,
    /// expert all-to-all workspaces and NCCL communicators: `auto` keeps it
    /// resident while every device has the share a serving worker leaves
    /// for graphs and activations to spare, and suspends it otherwise, every
    /// rank of an epoch or group alike; `resident`; or `suspended`, released
    /// on the device and restored at the promotion, the graph storage with
    /// its contents at unchanged addresses; workspaces that cannot keep
    /// their addresses (DeepEP's windows, colocated MegaMoE's NVSHMEM heap)
    /// are created again at the promotion, which captures the graphs that
    /// use them anew.
    #[reload(epoch)]
    pub standby_storage: StandbyStorage,
    /// Optional reporting interval for each main process's metrics and each scheduler's
    /// statistics to the daemon. A change takes effect with the engine's next step values
    /// ([`Tuning`](crate::config::Tuning)). `None` leaves the cadence to the runtime.
    #[serde(with = "values::optional_duration")]
    #[reload(step)]
    pub report_period: Option<Duration>,
    /// Optional byte cap, summed over a worker group's ranks, on the page moves one batch carries
    /// (a larger move starts alone) and on the host-tier stores a group has in flight; unset
    /// (`None`) is no cap. The block copies between device and host memory start with the next
    /// batch whatever their size, and a batch's output never waits for them.
    #[serde(with = "values::optional_bytes")]
    #[reload(step)]
    pub copy_budget: Option<u64>,
    /// The threads of a main process's host work: the width of its media pool, each with
    /// `host_queue_depth` tasks of room, and the threads a conversion of a request's condition
    /// media shares its work over. Half the CPUs the process may run on (its affinity mask within
    /// its cgroup's quota) when unset, the other half left to its workers', schedulers' and
    /// communicators' threads.
    #[reload(epoch)]
    pub host_threads: Option<NonZeroUsize>,
    /// The tasks of host work one thread of a main process's media pool has room for: the
    /// requests a host phase serves at once are the threads times it
    /// ([`DEFAULT_HOST_QUEUE_DEPTH`] unless stated).
    #[reload(epoch)]
    pub host_queue_depth: NonZeroUsize,
    /// Check every device operation of the engine processes against the device interface's
    /// model as it is made (`platform::trace::check_device_interface`): the live ledger over the
    /// Verus `DeviceModel`, in the mode that reports. A refused operation goes on; the process
    /// counts it and keeps its first ones, which its metrics state and the native `hlse live-gate`
    /// check reads. A process starts its ledger before
    /// its first device operation, so a change starts a new epoch.
    #[reload(epoch)]
    pub device_check: bool,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            watchdog_timeout: Some(DEFAULT_WATCHDOG_TIMEOUT),
            join_timeout: DEFAULT_JOIN_TIMEOUT,
            standby: false,
            standby_storage: StandbyStorage::Auto,
            report_period: None,
            copy_budget: None,
            host_threads: None,
            host_queue_depth: positive(DEFAULT_HOST_QUEUE_DEPTH),
            device_check: false,
        }
    }
}

/// Pre-switch colocated sanitizer configuration (`sanitizer_config`).
///
/// Five domain-level controls that take effect at the engines' next step (`Tuning`). Internal
/// sanitizer invariants (`D = 4` teacher-forced decode steps, `0x7FC0_0000` poison fill,
/// `eps_min = 1e-4`, and the `0.25` catastrophic ceiling) remain engine-internal. No option bounds
/// the sanitizer's device memory: it reserves exactly what each verification needs, and the
/// Storage Server admits it against the GPU's room.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct SanitizerConfig {
    /// Whether pre-switch sanitizer verification is enabled (`sanitizer_config.enabled`).
    #[reload(step)]
    pub enabled: bool,
    /// Maximum wall-clock duration of one sanitizer verification pass (`sanitizer_config.timeout`).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub timeout: Duration,
    /// Maximum total prompt + decode tokens selected from the leader's `ReplayBuffer`
    /// (`sanitizer_config.replay_tokens`).
    #[reload(step)]
    pub replay_tokens: NonZeroUsize,
    /// Matched-sample `B/2` self-calibrated JSD gate multiplier (`sanitizer_config.tolerance`,
    /// default `2.0`).
    #[reload(step)]
    pub tolerance: f64,
    /// Maximum fraction of GPU time in `(0.0, 1.0]` that colocated background verification and
    /// graph instantiation may consume while overlapping live serving steps
    /// (`sanitizer_config.gpu_budget_fraction`, default `0.10`).
    #[reload(step)]
    pub gpu_budget_fraction: f64,
}

/// Default wall-clock duration of one sanitizer verification pass (`sanitizer_config.timeout`).
pub const DEFAULT_SANITIZER_TIMEOUT: Duration = Duration::from_secs(300);

/// Default maximum total tokens selected from `ReplayBuffer` (`sanitizer_config.replay_tokens`).
pub const DEFAULT_SANITIZER_REPLAY_TOKENS: usize = 8192;

/// Default matched-sample `B/2` self-calibrated JSD multiplier (`sanitizer_config.tolerance`).
pub const DEFAULT_SANITIZER_TOLERANCE: f64 = 2.0;

/// Default maximum fraction of live GPU time (`(0.0, 1.0]`) background verification / graph
/// instantiation may consume while overlapping active serving (`sanitizer_config.gpu_budget_fraction`).
pub const DEFAULT_SANITIZER_GPU_BUDGET_FRACTION: f64 = 0.10;

impl Default for SanitizerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            timeout: DEFAULT_SANITIZER_TIMEOUT,
            replay_tokens: positive(DEFAULT_SANITIZER_REPLAY_TOKENS),
            tolerance: DEFAULT_SANITIZER_TOLERANCE,
            gpu_budget_fraction: DEFAULT_SANITIZER_GPU_BUDGET_FRACTION,
        }
    }
}

impl SanitizerConfig {
    /// Checks invariants serde cannot express directly on the typed fields.
    pub fn validate(&self) -> Result<(), String> {
        if self.timeout.is_zero() {
            return Err("`sanitizer_config.timeout` must be positive".into());
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(format!(
                "`sanitizer_config.tolerance` of {}: must be a finite positive number",
                self.tolerance
            ));
        }
        if !self.gpu_budget_fraction.is_finite()
            || self.gpu_budget_fraction <= 0.0
            || self.gpu_budget_fraction > 1.0
        {
            return Err(format!(
                "`sanitizer_config.gpu_budget_fraction` of {}: must be in (0.0, 1.0]",
                self.gpu_budget_fraction
            ));
        }
        Ok(())
    }

    /// Encodes this configuration into its protobuf wire message.
    pub fn to_wire(&self) -> crate::request::wire::SanitizerConfig {
        crate::request::wire::SanitizerConfig {
            enabled: self.enabled,
            timeout_ms: u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX),
            replay_tokens: u64::try_from(self.replay_tokens.get()).unwrap_or(u64::MAX),
            tolerance: self.tolerance,
            gpu_budget_fraction: Some(self.gpu_budget_fraction),
        }
    }

    /// Decodes and validates a protobuf wire message (`None` when any bound fails validation).
    pub fn from_wire(wire: &crate::request::wire::SanitizerConfig) -> Option<Self> {
        let config = Self {
            enabled: wire.enabled,
            timeout: Duration::from_millis(wire.timeout_ms),
            replay_tokens: usize::try_from(wire.replay_tokens)
                .ok()
                .and_then(NonZeroUsize::new)?,
            tolerance: wire.tolerance,
            gpu_budget_fraction: wire
                .gpu_budget_fraction
                .unwrap_or(DEFAULT_SANITIZER_GPU_BUDGET_FRACTION),
        };
        config.validate().ok()?;
        Some(config)
    }
}

/// The tasks one thread of the media pool has room for when the deployment states none
/// (`worker_config.host_queue_depth`): four, a pipelining depth that keeps tasks queued behind
/// the one each thread runs, so a thread takes its next task without waiting for a step.
pub const DEFAULT_HOST_QUEUE_DEPTH: usize = 4;

/// Default time a job of a rank's worker may stay in flight before it is reported `Stalled`
/// (`worker_config.watchdog_timeout`): 150 seconds, matching `docs/configuration.md`.
pub const DEFAULT_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(150);

/// How long the main processes of a multi-host epoch wait for one another as they start, when the
/// deployment states no bound (`worker_config.join_timeout`): five minutes, a policy bound above
/// the skew between the hosts' spawns of one epoch's processes (the daemons spawn them together
/// once every host prepared the epoch's modules, and each process registers before it loads
/// anything) and below what an operator waits before replacing a start by hand.
pub const DEFAULT_JOIN_TIMEOUT: Duration = Duration::from_secs(300);

/// The deployment's root package as the engines build it: its directory, the digest of what its
/// module is built from (its lockfile and every file of every path package it depends on but the
/// files of their `kernels` directories), which a module built from it is kept under, so an edit of
/// the module's source in the same directory builds again, and its kernel sources.
///
/// A package's kernel sources are the files of its `kernels` directory: data the base reads and
/// compiles, which the module names by path and never holds. Each is recorded by its digest, of
/// every path package of the closure, so an edit of a kernel source changes `kernels` alone and is
/// a generation of the same module with other kernel sources.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub directory: String,
    pub digest: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kernels: Kernels,
}

/// The kernel sources of the path packages a module is built from: by package name, each file of
/// the package's `kernels` directory by its path there, to the lowercase hexadecimal SHA-256 of its
/// bytes.
pub type Kernels = BTreeMap<String, BTreeMap<String, String>>;

impl Package {
    /// The module this package builds, as the engines keep it: the directory and the digest of
    /// what it is built from, without the kernel sources, which no build reads.
    pub fn module(&self) -> (&str, &str) {
        (&self.directory, &self.digest)
    }

    /// The wire form of this package's kernel sources: one entry per file.
    pub fn wire_kernels(&self) -> Vec<crate::common::KernelSource> {
        self.kernels
            .iter()
            .flat_map(|(name, files)| {
                files
                    .iter()
                    .map(move |(file, digest)| crate::common::KernelSource {
                        package: name.clone(),
                        file: file.clone(),
                        digest: digest.clone(),
                    })
            })
            .collect()
    }

    /// The kernel sources of their wire form `sources`, by package and file.
    pub fn kernels_of(sources: Vec<crate::common::KernelSource>) -> Kernels {
        let mut kernels = Kernels::new();
        for source in sources {
            kernels
                .entry(source.package)
                .or_default()
                .insert(source.file, source.digest);
        }
        kernels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_config_default_watchdog_timeout_matches_documented_150s() {
        assert_eq!(
            WorkerConfig::default().watchdog_timeout,
            Some(Duration::from_secs(150))
        );
    }
}
