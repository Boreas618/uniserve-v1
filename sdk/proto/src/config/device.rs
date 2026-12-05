//! Device assignment, execution, MoE, CUDA graph, compiler, and worker runtime sections.

use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::values::{self, nonzero, positive};
use super::{DraftSampleMethod, RejectionSampleMethod};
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
    /// The experts' order: for each routed expert layer, by its module path, the logical expert
    /// ids in the order of the physical slots that hold them, across the layer's expert ranks; a
    /// layer it does not name keeps the checkpoint's order. A change is prepared on the copy
    /// stream beside the batches and committed at one computation boundary: the epoch, the
    /// graphs' addresses and the requests stay. An epoch starts with the order stated.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    #[reload(order)]
    pub expert_order: BTreeMap<String, Vec<u32>>,
}

impl Default for MoeConfig {
    fn default() -> Self {
        Self {
            expert_parallel: false,
            beside_rows: DEFAULT_BESIDE_ROWS,
            expert_order: BTreeMap::new(),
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
    pub fn tiers(&self) -> crate::buckets::Tiers {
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

/// The compile cache an engine process compiles and finds its kernels' modules through
/// (`compile_config`, `backends/compile`): its roots and the bounds of its compile jobs.
///
/// Every engine process reads it once, at its start, so a change is a new epoch. The job bounds
/// are the host's: every process of the host that compiles shares one set of job slots, and each
/// job starts only when the host's available memory holds its toolchain's peak beside the
/// reserve.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompileConfig {
    /// Roots searched in this order before the writable root and never written: roots other
    /// hosts share, or one a release ships prebuilt (`hlse compile`).
    pub read_only_roots: Vec<PathBuf>,
    /// The root compile jobs publish into; the deployment's own directory of the user's cache
    /// directory (`deployments/<name>/modules`) when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub writable_root: Option<PathBuf>,
    /// The compile jobs the host runs at once, and the compiler processes each job may run.
    pub max_jobs: NonZeroUsize,
    /// The host memory, in bytes, compile jobs leave free.
    #[serde(with = "values::bytes")]
    pub host_reserve: u64,
    /// The host memory one compile job of each toolchain reserves before it starts.
    pub peak_memory: PeakMemory,
}

impl Default for CompileConfig {
    /// No read-only root, the deployment's writable root, four jobs at once and 8 GiB of the
    /// host's memory left free.
    fn default() -> Self {
        Self {
            read_only_roots: Vec::new(),
            writable_root: None,
            max_jobs: positive(4),
            host_reserve: 8 << 30,
            peak_memory: PeakMemory::default(),
        }
    }
}

/// The peak host memory of one compile job of each toolchain, in bytes
/// (`compile_config.peak_memory`): what a job reserves before it starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PeakMemory {
    /// A Triton job: the kernel's IR, its LLVM module and ptxas at once.
    #[serde(with = "values::bytes")]
    pub triton: u64,
    /// A CuTe DSL job: the kernel traced in its interpreter, ptxas and the host link.
    #[serde(with = "values::bytes")]
    pub cute_dsl: u64,
    /// A CUDA job: nvcc, cicc and ptxas over its translation units, `max_jobs` of them at once.
    /// Multi-unit CUTLASS Blackwell packages (such as `fused-layers/qsa`, four translation units
    /// compiled in parallel under the default `max_jobs = 4`) exceed 4 GiB in the CUDA front end
    /// on GB200 with CUDA 13; 8 GiB leaves comfortable headroom for four concurrent units.
    #[serde(with = "values::bytes")]
    pub cuda: u64,
}

impl Default for PeakMemory {
    /// 8 GiB for Triton, 10 GiB for the CuTe DSL, 8 GiB for CUDA.
    fn default() -> Self {
        const GIB: u64 = 1 << 30;
        Self {
            triton: 8 * GIB,
            cute_dsl: 10 * GIB,
            cuda: 8 * GIB,
        }
    }
}

/// The options a kernel generation captures the engines' CUDA graphs for: the buckets
/// (`cuda_graph_config`), the candidates every sampling graph computes for a scored row
/// (`max_logprobs`), the drafts a verification holds at most
/// (`speculative_config.num_draft_tokens`), the rule by which it accepts them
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
    pub num_draft_tokens: u32,
    /// How a verification accepts its drafts (`speculative_config.rejection_sample_method`),
    /// which the model reads when it opens.
    #[serde(default)]
    pub rejection_sample_method: RejectionSampleMethod,
    /// How the drafter chooses its drafts (`speculative_config.draft_sample_method`), which the
    /// model reads when it opens.
    #[serde(default, skip_serializing_if = "DraftSampleMethod::is_default")]
    pub draft_sample_method: DraftSampleMethod,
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
    #[serde(default)]
    pub package: Option<Package>,
    /// The built-in packages the model computes with
    /// ([`EngineConfig::builtins`](crate::config::EngineConfig::builtins)).
    #[serde(default)]
    pub builtins: Package,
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
            || self.num_draft_tokens != serving.num_draft_tokens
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
            num_draft_tokens: options.num_draft_tokens,
            rejection_sample_method: match options.rejection_sample_method {
                RejectionSampleMethod::Standard => 0,
                RejectionSampleMethod::Synthetic => 1,
                RejectionSampleMethod::Block => 2,
            },
            draft_sample_method: match options.draft_sample_method {
                DraftSampleMethod::Greedy => 0,
                DraftSampleMethod::Probabilistic => 1,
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
                .map(Package::wire_kernels)
                .unwrap_or_default(),
            builtins_kernels: options.builtins.wire_kernels(),
        }
    }
}



impl TryFrom<crate::common::GraphOptions> for GraphOptions {
    type Error = String;

    /// The options a `Prepare` or `MeasureRoom` states; a bucket size of zero, and a rejection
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
            num_draft_tokens: wire.num_draft_tokens,
            rejection_sample_method: match wire.rejection_sample_method {
                0 => RejectionSampleMethod::Standard,
                1 => RejectionSampleMethod::Synthetic,
                2 => RejectionSampleMethod::Block,
                other => return Err(format!("a rejection sample method numbered {other}")),
            },
            draft_sample_method: match wire.draft_sample_method {
                0 => DraftSampleMethod::Greedy,
                1 => DraftSampleMethod::Probabilistic,
                other => return Err(format!("a draft sample method numbered {other}")),
            },
            synthetic_acceptance_length: wire.synthetic_acceptance_length,
            drafter: wire.drafter,
            package: wire.package.map(|directory| Package {
                directory,
                digest: wire.package_digest,
                kernels: Package::kernels_of(wire.package_kernels),
            }),
            builtins: Package {
                directory: wire.builtins,
                digest: wire.builtins_digest,
                kernels: Package::kernels_of(wire.builtins_kernels),
            },
        })
    }
}

/// The worker processes (`worker_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct WorkerConfig {
    /// Time a job of a rank's worker may stay in flight before it is reported `Stalled`, which
    /// fails the epoch: its worker group is replaced, and an update on trial rolls back. Every main
    /// process's watchdog takes a change at its engine's next step values
    /// ([`Tuning`](crate::config::Tuning)).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub watchdog_timeout: Duration,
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
    /// Time the engine's resident shadow sandbox is given to compute a generation's probe steps
    /// once it compiled and loaded the generation's modules (at least ten seconds), before the
    /// sandbox is replaced and the update abandoned, and time a peer main process waits for the
    /// generation's modules the scheduler node stages. A change bounds the next preparation
    /// ([`Tuning`](crate::config::Tuning)).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub compare_timeout: Duration,
    /// The bounds the engine's resident shadow sandbox judges a kernel generation by
    /// (`worker_config.shadow`). A change judges the next preparation
    /// ([`Tuning`](crate::config::Tuning)).
    #[reload(fields)]
    pub shadow: ShadowBounds,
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
    /// How often each main process states its metrics and each scheduler its statistics to the
    /// daemon, each report covering the period since the last ([`DEFAULT_REPORT_PERIOD`] unless
    /// stated). A change takes effect with the engine's next step values
    /// ([`Tuning`](crate::config::Tuning)).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub report_period: Duration,
    /// The bytes, summed over a worker group's ranks, that the copies started with one batch may
    /// move together beside its forward; a larger copy starts alone ([`DEFAULT_COPY_BUDGET`]
    /// unless stated). Each batch carries the budget of the step that assembled it, so every
    /// rank of a group starts the same copies with it, from the next step on.
    #[serde(with = "values::bytes")]
    #[reload(step)]
    pub copy_budget: u64,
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
    /// counts it and keeps its first ones, which its metrics state and the gate
    /// `tools/verification/device/scripts/live_gate.py` reads. A process starts its ledger before
    /// its first device operation, so a change starts a new epoch.
    #[reload(epoch)]
    pub device_check: bool,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            watchdog_timeout: DEFAULT_WATCHDOG_TIMEOUT,
            join_timeout: DEFAULT_JOIN_TIMEOUT,
            compare_timeout: DEFAULT_COMPARE_TIMEOUT,
            shadow: ShadowBounds::default(),
            standby: false,
            standby_storage: StandbyStorage::Auto,
            report_period: DEFAULT_REPORT_PERIOD,
            copy_budget: DEFAULT_COPY_BUDGET,
            host_threads: None,
            host_queue_depth: positive(DEFAULT_HOST_QUEUE_DEPTH),
            device_check: false,
        }
    }
}

/// The bounds the engine's resident shadow sandbox judges a kernel generation's probe steps by
/// (`worker_config.shadow`), each against the serving generation's on the same steps.
///
/// A generation whose largest relative logit difference ([`Self::strict_tolerance`]) lies within
/// the strict bound passes. One between it and [`Self::logit_ceiling`] passes only when the
/// distributions the two generations' logits give agree within every distribution bound, every
/// differing choice is a near tie, and, when a per-operator comparison of its changed functions
/// ran, no call differs by more than [`Self::operator_tolerance`]. Anything else, or a logit that
/// is not finite, is refused. Every bound takes effect at the engines' next step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields, try_from = "ShadowBoundsStated")]
pub struct ShadowBounds {
    /// The largest difference of any probe logit from the serving generation's, over the
    /// largest serving logit, within which a generation passes outright: the relative tolerance
    /// `torch.testing.assert_close` holds BF16 results to.
    #[reload(step)]
    pub strict_tolerance: f64,
    /// The largest relative logit difference a generation may show at all, past which it is
    /// refused whatever its distributions: a change of accumulation order that flips one of a
    /// mixture of experts' routes moves logits on real text by up to about a fifth.
    #[reload(step)]
    pub logit_ceiling: f64,
    /// The largest Jensen–Shannon divergence, in nats, of any probe row's token distribution from
    /// the serving generation's.
    #[reload(step)]
    pub js_max: f64,
    /// The largest mean, over the probe rows, of the L1 distance between the two generations'
    /// token distributions.
    #[reload(step)]
    pub l1_mean: f64,
    /// The largest 95th percentile, over the probe rows, of the change of the serving
    /// generation's most likely token's log-probability.
    #[reload(step)]
    pub top1_dlogp_p95: f64,
    /// The largest log-probability gap, in nats and on both sides, between two tokens a differing
    /// choice picks for it to be a near tie (vLLM's `check_logprobs_close` asks each to be among
    /// the other side's most likely tokens): a wider gap refuses the generation.
    #[reload(step)]
    pub near_tie: f64,
    /// The largest difference of any call of a changed function, computed by both generations
    /// on the same inputs, over the reference's largest magnitude.
    #[reload(step)]
    pub operator_tolerance: f64,
}

impl Default for ShadowBounds {
    fn default() -> Self {
        Self {
            strict_tolerance: 1.6e-2,
            logit_ceiling: 0.25,
            js_max: 8e-3,
            l1_mean: 8e-2,
            top1_dlogp_p95: 0.25,
            near_tie: 0.5,
            operator_tolerance: 2e-2,
        }
    }
}

/// [`ShadowBounds`] as a deployment states them, before they are checked.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ShadowBoundsStated {
    strict_tolerance: f64,
    logit_ceiling: f64,
    js_max: f64,
    l1_mean: f64,
    top1_dlogp_p95: f64,
    near_tie: f64,
    operator_tolerance: f64,
}

impl Default for ShadowBoundsStated {
    fn default() -> Self {
        let bounds = ShadowBounds::default();
        Self {
            strict_tolerance: bounds.strict_tolerance,
            logit_ceiling: bounds.logit_ceiling,
            js_max: bounds.js_max,
            l1_mean: bounds.l1_mean,
            top1_dlogp_p95: bounds.top1_dlogp_p95,
            near_tie: bounds.near_tie,
            operator_tolerance: bounds.operator_tolerance,
        }
    }
}

impl TryFrom<ShadowBoundsStated> for ShadowBounds {
    type Error = String;

    /// Bounds every one of which is a finite number zero or more, the strict bound within the
    /// ceiling.
    fn try_from(stated: ShadowBoundsStated) -> Result<Self, String> {
        let bounds = Self {
            strict_tolerance: stated.strict_tolerance,
            logit_ceiling: stated.logit_ceiling,
            js_max: stated.js_max,
            l1_mean: stated.l1_mean,
            top1_dlogp_p95: stated.top1_dlogp_p95,
            near_tie: stated.near_tie,
            operator_tolerance: stated.operator_tolerance,
        };
        for (name, value) in bounds.named() {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "`worker_config.shadow.{name}` of {value}: a bound is a finite number zero or more"
                ));
            }
        }
        if bounds.strict_tolerance > bounds.logit_ceiling {
            return Err(format!(
                "`worker_config.shadow.strict_tolerance` of {} lies past `logit_ceiling` of {}",
                bounds.strict_tolerance, bounds.logit_ceiling
            ));
        }
        Ok(bounds)
    }
}

impl ShadowBounds {
    /// Every bound with its option's name.
    pub fn named(&self) -> [(&'static str, f64); 7] {
        [
            ("strict_tolerance", self.strict_tolerance),
            ("logit_ceiling", self.logit_ceiling),
            ("js_max", self.js_max),
            ("l1_mean", self.l1_mean),
            ("top1_dlogp_p95", self.top1_dlogp_p95),
            ("near_tie", self.near_tie),
            ("operator_tolerance", self.operator_tolerance),
        ]
    }
}

/// How often the engine's processes and schedulers report, when the deployment states no period
/// (`worker_config.report_period`): a second, the interval of the daemon's metrics and of the
/// step times the interference guard compares (`update_config.transfer_slowdown`).
pub const DEFAULT_REPORT_PERIOD: Duration = Duration::from_secs(1);

/// The bytes a batch's copies may move together, summed over a worker group's ranks, when the
/// deployment states no budget (`worker_config.copy_budget`): 512 MiB. Host storage fed a GB200
/// GPU at 209 GB/s in the Transfer Server's interference measurement (`docs/configuration.md`
/// under `transfer_slowdown`), so the budget is at most 2.6 ms of copying on one device of that
/// host, an eighth of the measurement's 20.5 ms decode step, in which copies from host storage at
/// a quarter of the link's bandwidth slowed the steps by 2% and at a sixteenth by none. A host
/// of another link bandwidth or step time states its own.
pub const DEFAULT_COPY_BUDGET: u64 = 512 << 20;

/// The tasks one thread of the media pool has room for when the deployment states none
/// (`worker_config.host_queue_depth`): four, a pipelining depth that keeps tasks queued behind
/// the one each thread runs, so a thread takes its next task without waiting for a step.
pub const DEFAULT_HOST_QUEUE_DEPTH: usize = 4;

/// How long a job may stay in flight before it is reported stalled and its worker group is
/// replaced, when the deployment states no bound (`worker_config.watchdog_timeout`): two and a half
/// minutes, a policy bound above the longest step a served model takes (a denoising step of the
/// longest video, a prefill of the longest prompt) and below what an operator waits before
/// replacing a stuck group by hand.
pub const DEFAULT_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(150);

/// How long the resident shadow sandbox's probe steps of a generation may take, when the
/// deployment states no bound (`worker_config.compare_timeout`): five minutes, far above the
/// seconds an eager probe suite takes on a loaded device, and short enough that a sandbox that
/// hangs is replaced within the time an operator waits for an update.
pub const DEFAULT_COMPARE_TIMEOUT: Duration = Duration::from_secs(300);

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
