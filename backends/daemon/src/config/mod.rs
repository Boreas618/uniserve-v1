//! The deployment's configuration: one typed tree, the `config.toml` of a policy package.
//!
//! [`Config`] is the single declaration of every option, its type, its default and how a change
//! of it takes effect (`#[reload(...)]`, [`proto::reload`]). Its top level holds the options
//! most deployments state; the rest sit in `*_config` tables, one per owner of the behavior they
//! configure (`cuda_graph_config` for graph capture, `moe_config` for expert parallelism,
//! `video_config` for video generation, and so on). [`parse`] reads a package's `config.toml`;
//! each part of the server reads its own table, and [`engine_config`] resolves what of
//! it builds the engine processes. No option comes from the command line, and none states which
//! node serves it: a node finds its place in `hosts`, its nodes' addresses, as the entry that
//! resolves to an address of its own or the entry it is started as ([`node`], [`Identity`]).
//!
//! Some options configure what one kind of model serves: the token batch budgets and
//! `chat_config` configure chat models, and `video_config` and `media_config` configure
//! video models. A start refuses such an option stated for a checkpoint of
//! another kind rather than ignoring it ([`refuse_foreign_options`]).

mod args;
pub mod node;
mod wire;

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context as _;
use proto::reload::Reload;
use proto::request::ModelDtype;
pub use proto::request::StandbyStorage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use args::{ExplicitKeys, parse, parse_printed, parse_table, printed};
use proto::admin::InFlight;
pub use proto::config::{
    ChatConfig, ContentFormat, CudaGraphConfig, DeviceConfig, KvCacheConfig, LoadConfig,
    LoggingConfig, MediaConfig, MigrationConfig, MoeConfig, ProfilingConfig, ReasoningParser,
    SchedulerConfig, ServerConfig, SpeculativeConfig, VideoConfig, WorkerConfig,
};
use proto::config::{budget_effect, fraction_effect, positive, values, worker_groups_effect};

/// The source text of a checkpoint stated as a repository or a directory, whichever is stated.
fn stated<'a>(repository: Option<&'a str>, directory: Option<&'a Path>) -> Option<&'a str> {
    repository.or_else(|| directory.and_then(Path::to_str))
}

/// What an option is bound to beside every deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    /// Every deployment.
    Every,
    /// The deployments of one kind of model, by what the served family's `Serving` declares; it
    /// is refused for a model of another kind rather than ignored
    /// ([`refuse_foreign_options`]).
    ///
    /// Chat models schedule token batches, render chat prompts and call a causal language
    /// model's operators (attention, the grouped expert GEMM and the expert exchange, whose
    /// kernel backends select modules of the epoch a video pipeline would fix and never run);
    /// the video tables configure behavior only video models have.
    Kind(Kind),
    /// The rank layout shorthand, which places ranks without `worker_groups` and is refused
    /// beside them.
    Shorthand,
}

/// Classifies every field of a struct of the configuration, by its wire path: it expands to an
/// exhaustive pattern of the struct, so a field added to it does not compile until it is
/// classified here, and to each field's path (`prefix` and its wire key) with its scope.
macro_rules! classified {
    ($type:path, $prefix:literal, { $($field:ident $(=> $wire:literal)? : $scope:expr),* $(,)? }) => {{
        const _: fn(&$type) = |value: &$type| {
            let $type { $($field: _),* } = value;
        };
        [$((classified!(@path $prefix, $field $(, $wire)?), $scope)),*]
    }};
    (@path $prefix:literal, $field:ident) => {
        concat!($prefix, stringify!($field))
    };
    (@path $prefix:literal, $field:ident, $wire:literal) => {
        concat!($prefix, $wire)
    };
}

/// The scope of every option that is not every deployment's, by configuration path: the
/// classification of every field of the configuration's domain structs, and of the nested tables
/// classified field by field.
fn scoped_options() -> impl Iterator<Item = (&'static str, Scope)> {
    use Scope::{Every, Kind as Of, Shorthand};
    let sections = classified!(Config, "", {
        checkpoint: Every,
        placement: Every,
        engine: Every,
        service: Every,
        diagnostics: Every,
        controls: Every,
    });
    let checkpoint = classified!(CheckpointOptions, "", {
        model: Every,
        model_dir: Every,
        served_model_name: Every,
        max_model_len: Every,
        lora: Of(Kind::Video),
        lora_dir: Of(Kind::Video),
        dtype: Every,
        load_format: Every,
        load => "load_config": Every,
        mm_processor_kwargs: Every,
        chat => "chat_config": Of(Kind::Chat),
        video => "video_config": Of(Kind::Video),
        media => "media_config": Of(Kind::Video),
    });
    let placement = classified!(NodeTopology, "", {
        tensor_parallel_size: Shorthand,
        data_parallel_size: Every,
        worker_groups: Every,
        replicas: Every,
        hosts: Every,
        engine_host: Every,
        // Classified field by field below.
        device => "device_config": Every,
    });
    let engine = classified!(EngineOptions, "", {
        package: Every,
        builtins: Every,
        max_running_requests: Every,
        max_num_batched_tokens: Of(Kind::Chat),
        max_logprobs: Of(Kind::Chat),
        mem_fraction_static: Every,
        kv_cache => "kv_cache_config": Every,
        // Classified field by field below.
        scheduler => "scheduler_config": Every,
        speculative => "speculative_config": Of(Kind::Chat),
        moe => "moe_config": Of(Kind::Chat),
        cuda_graph => "cuda_graph_config": Every,
        builder => "builder_config": Every,
        worker => "worker_config": Every,
    });
    let service = classified!(ServiceOptions, "", {
        server => "server_config": Every,
        admin => "admin_config": Every,
        storage => "storage_config": Every,
        migration => "migration_config": Every,
        update => "update_config": Every,
        logging => "logging_config": Every,
    });
    let diagnostics = classified!(DiagnosticsOptions, "", {
        sanitizer => "sanitizer_config": Every,
        profiling => "profiling_config": Every,
        kv_events => "kv_events_config": Of(Kind::Chat),
    });
    let controls = classified!(ServingControls, "", {
        paused: Every,
        asleep: Every,
        flush: Every,
        adapters: Of(Kind::Chat),
    });
    let scheduler = classified!(SchedulerConfig, "scheduler_config.", {
        max_queued_requests: Every,
        chunked_prefill_size: Of(Kind::Chat),
        max_batch: Every,
        max_num_batched_tokens: Every,
        max_running_requests: Every,
        draft_tokens: Every,
        schedule_fuel: Every,
        starvation_timeout: Every,
        prefetch_min_tokens: Every,
        block_tokens: Every,
        prefetch_timeout_base: Every,
        prefetch_timeout_per_ki_token: Every,
        report_period: Every,
        lease: Every,
        storage: Every,
        balance_abs_threshold: Every,
        balance_rel_threshold: Every,
    });
    let devices = classified!(DeviceConfig, "device_config.", {
        device: Shorthand,
        devices: Shorthand,
        worker_hosts: Shorthand,
        queue_depth: Shorthand,
    });
    let _ = sections;
    checkpoint
        .into_iter()
        .chain(placement)
        .chain(engine)
        .chain(service)
        .chain(diagnostics)
        .chain(controls)
        .chain(scheduler)
        .chain(devices)
        .filter(|(_, scope)| *scope != Every)
}

/// A kind of model some options belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Chat,
    Video,
}

type Kind = ModelKind;

impl ModelKind {
    /// The kind of model a checkpoint of the format `root` states serves: a modular pipeline
    /// generates video, a transformers checkpoint chats. No root (a launch no checkpoint was
    /// resolved for, a test's stand-in engine) chats.
    pub fn of(root: Option<proto::checkpoint::RootFile>) -> Self {
        match root {
            Some(proto::checkpoint::RootFile::ModularIndex) => Self::Video,
            Some(proto::checkpoint::RootFile::Config) | None => Self::Chat,
        }
    }

    /// The kind as the refusal names it.
    fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat models",
            Self::Video => "video generation",
        }
    }
}

/// Refuses a stated option in `stated` that configures a kind of model other than
/// `served`, rather than ignoring it.
///
/// # Errors
///
/// Fails, naming the first such option and `model_label`, when a video pipeline states a chat
/// option, or a chat model states a video table.
pub fn refuse_foreign_options(
    stated: &ExplicitKeys,
    served: ModelKind,
    model_label: &str,
) -> anyhow::Result<()> {
    for (path, scope) in scoped_options() {
        if let Scope::Kind(kind) = scope
            && kind != served
            && stated.contains(path)
        {
            anyhow::bail!(
                "`{path}` configures {}, but the served checkpoint is a {model_label} model; remove it",
                kind.name(),
            );
        }
    }
    Ok(())
}

/// Every serving option, grouped into six domain sections whose external `[package.metadata.hlse]`
/// TOML representation remains flat (implemented in [`wire`]).
#[derive(Debug, Clone, Default, PartialEq, Reload)]
pub struct Config {
    /// Checkpoint identity, model dtype/loading format, and modality-specific options.
    #[reload(flatten)]
    pub checkpoint: CheckpointOptions,
    /// Cluster hosts, rank placement, worker groups, and device ordering.
    #[reload(flatten)]
    pub placement: NodeTopology,
    /// Engine build provenance, request/token/KV capacity budgets, scheduler, and graph execution.
    #[reload(flatten)]
    pub engine: EngineOptions,
    /// Daemon HTTP/admin listeners, Storage Server settings, migration, update, and logging.
    #[reload(flatten)]
    pub service: ServiceOptions,
    /// Pre-switch sanitizer, CUPTI profiling, and external KV-event publication.
    #[reload(flatten)]
    pub diagnostics: DiagnosticsOptions,
    /// Live operator control state updated at step boundaries without restarting engines.
    #[reload(flatten)]
    pub controls: ServingControls,
}

/// Checkpoint identity, weight loading format, and modality-specific model options.
#[derive(Debug, Clone, PartialEq, Reload)]
pub struct CheckpointOptions {
    /// The Hugging Face checkpoint the deployment serves, `<owner>/<name>[@<revision>][/<folder>]`:
    /// a repository at its default branch or at a branch, tag or commit, and the folder of it that
    /// holds the checkpoint when it is not the root, read from the standard cache's snapshot of
    /// the revision; this or `model_dir` is required.
    #[reload(epoch)]
    pub model: Option<String>,
    /// A local checkpoint directory the deployment serves, read in place, instead of a
    /// repository (`model`).
    #[reload(epoch)]
    pub model_dir: Option<PathBuf>,
    /// The single model name the API serves; `model` when unset. A change renames the
    /// deployment's API from the next request on: a request naming the former name is refused,
    /// and the requests in flight under it end as they would have.
    #[reload(step)]
    pub served_model_name: Option<String>,
    /// Longest sequence a request may reach, in tokens. Unset, a chat checkpoint
    /// with a root `config.json` uses its declared context length (refused if
    /// none is declared) and a video pipeline its family's default prompt bound.
    #[reload(epoch)]
    pub max_model_len: Option<NonZeroU32>,
    /// A weight adapter fused into the checkpoint's weights at load, for
    /// every request of the deployment: the Hugging Face repository, or the
    /// folder of one (`<owner>/<name>[@<revision>][/<folder>]`, as `model`),
    /// that holds the adapter in its family's declared file beside the
    /// contract of the student it is. Video families only.
    #[reload(epoch)]
    pub lora: Option<String>,
    /// The adapter (`lora`) as a local directory holding it, read in place.
    #[reload(epoch)]
    pub lora_dir: Option<PathBuf>,
    /// Element type of parameters and activations.
    #[reload(epoch)]
    pub dtype: ModelDtype,
    /// Weight load format selecting `load/<load_format>/<dtype>` (`"safetensors"`, `"dummy"`,
    /// etc.). Overrides `load_config.format` when set.
    #[reload(epoch)]
    pub load_format: Option<String>,
    /// Weight loader options (`load_config`).
    #[reload(epoch, rename = "load_config")]
    pub load: LoadConfig,
    /// Options of the model's multimodal processor; the processor refuses
    /// one it does not take. The engines' processor sizes requests by them, and an engine
    /// profiles the largest requests they admit at its start.
    #[reload(epoch)]
    pub mm_processor_kwargs: serde_json::Map<String, Value>,
    /// Chat template and reasoning parser options (`chat_config`).
    #[reload(epoch, rename = "chat_config")]
    pub chat: ChatConfig,
    /// Video generation sizing and capacity options (`video_config`).
    #[reload(epoch, rename = "video_config")]
    pub video: VideoConfig,
    /// Media codec subprocess options (`media_config`).
    #[reload(daemon, rename = "media_config")]
    pub media: MediaConfig,
}

impl Default for CheckpointOptions {
    fn default() -> Self {
        Self {
            model: None,
            model_dir: None,
            served_model_name: None,
            max_model_len: None,
            lora: None,
            lora_dir: None,
            dtype: ModelDtype::BFloat16,
            load_format: None,
            load: LoadConfig::default(),
            mm_processor_kwargs: serde_json::Map::new(),
            chat: ChatConfig::default(),
            video: VideoConfig::default(),
            media: MediaConfig::default(),
        }
    }
}

/// Cluster topology, host membership, and rank placement options.
#[derive(Debug, Clone, PartialEq, Reload)]
pub struct NodeTopology {
    /// Tensor-parallel workers of each scheduler's group when the
    /// configuration states no `worker_groups`.
    #[reload(epoch)]
    pub tensor_parallel_size: NonZeroUsize,
    /// Schedulers, each with its own scheduler, KV cache and worker
    /// groups. With `worker_groups`, its model groups form the engine
    /// cores as equal consecutive blocks.
    #[reload(epoch)]
    pub data_parallel_size: NonZeroUsize,
    /// The deployment layout: one `[[worker_groups]]` table per group of
    /// workers, placing its ranks on devices and hosts and naming the blocks
    /// it runs. Unset, the rank-layout shorthand (`tensor_parallel_size`,
    /// `data_parallel_size`, `device_config`) places the ranks. A change of the groups' queue
    /// depths alone takes effect at the next step; any other is a new epoch ([`groups_effect`]).
    #[reload(by = groups_effect)]
    pub worker_groups: Option<Vec<proto::config::WorkerGroupConfig>>,
    /// Optional heterogeneous execution-pool / replica specifications (`[[replicas]]`).
    ///
    /// Empty uses the deployment's homogeneous shorthand or `worker_groups`. When non-empty, each
    /// entry defines an independent replica or pool (inheriting unset deployment defaults and
    /// overriding `role`, `engine_host`, parallelism, `moe_config`, `cuda_graph_config`,
    /// `scheduler_config`, `speculative_config`, or capacity limits).
    #[reload(epoch)]
    pub replicas: Vec<proto::config::ReplicaConfig>,
    /// The deployment's nodes, the leader first, each by its address: a DNS name or an IP
    /// literal that every other node resolves to reach it, which also names the node in the
    /// deployment (the ranks a layout places on it, `engine_host`). Each node runs `hlse
    /// serve` with the same package, finds itself as the entry that resolves to an address of
    /// its own, or as the entry it is started as (`--node`) ([`node`]), and joins the leader at
    /// `admin_config.join` of the first entry. Empty, the deployment is one node on whichever
    /// host serves it. A change that makes the node serving the API the leader of several nodes
    /// takes the daemon's exec, whose next image accepts the other nodes; any other change is a
    /// new epoch ([`hosts_effect`]).
    #[reload(by = hosts_effect)]
    pub hosts: Vec<String>,
    /// Host running the engine and ranks whose configuration omits a host.
    /// Unset uses the leader's host. The engine can move to another
    /// node of `hosts` through an epoch change; the daemon stays on its node.
    #[reload(epoch)]
    pub engine_host: Option<String>,
    /// Rank device kind and ordering shorthand (`device_config`).
    #[reload(fields, rename = "device_config")]
    pub device: DeviceConfig,
}

impl Default for NodeTopology {
    fn default() -> Self {
        Self {
            tensor_parallel_size: NonZeroUsize::MIN,
            data_parallel_size: NonZeroUsize::MIN,
            worker_groups: None,
            replicas: Vec::new(),
            hosts: Vec::new(),
            engine_host: None,
            device: DeviceConfig::default(),
        }
    }
}

/// Engine module provenance, capacity budgets, scheduling, and runtime execution options.
#[derive(Debug, Clone, PartialEq, Reload)]
pub struct EngineOptions {
    /// The deployment's root package as the engines build it, set by the base when it reads
    /// the package ([`crate::package::Package`]) and never stated: its directory and the digest
    /// of its source. A package that does not depend on the interface crate has none. Another
    /// digest is a kernel generation: the serving engines open the model in the new module
    /// beside the serving one, capture every graph with it, and switch to it whole at a step
    /// boundary.
    #[reload(generation)]
    pub package: Option<proto::config::Package>,
    /// The built-in packages the engines serve beside the deployment's
    /// (`proto::config::EngineConfig::builtins`), set by the base when it reads the package and
    /// never stated: `packages/builtins` of the HLSE source tree the executable was built
    /// from, and the digest of its source. Another digest, an edit of a built-in model, layer or
    /// kernel, is a kernel generation, as another digest of the deployment's package is. None
    /// for a configuration no package was read for: its engines run the built-in packages their
    /// executable compiled in.
    #[reload(generation)]
    pub builtins: Option<proto::config::Package>,
    /// Concurrently running requests, clamped to what the workers hold.
    #[reload(epoch)]
    pub max_running_requests: NonZeroUsize,
    /// Token work admitted in one scheduling step, 8192 when unset; token
    /// models only. It bounds the prefill tiers the ranks capture, so a wider
    /// budget takes a new epoch ([`budget_effect`]).
    #[reload(by = budget_effect)]
    pub max_num_batched_tokens: Option<NonZeroUsize>,
    /// The most likely tokens a request may ask for at a generated or a
    /// prompt position (`top_logprobs`, `prompt_logprobs`), which every
    /// sampling graph computes; a request asking for more is refused. Token
    /// models only. A change is a kernel generation: the serving engines
    /// capture every graph again for the new candidates in the background and
    /// switch to them whole.
    #[reload(generation)]
    pub max_logprobs: u32,
    /// Each rank's share of its device's total storage for weights, static
    /// allocations and the KV cache, in (0, 1]. Required in every deployment
    /// package (`[package.metadata.hlse]`). A deployment group's
    /// `mem_fraction_static` overrides it. Lowered, it takes effect in the serving engines: the
    /// KV cache gives back its tail, the blocks it evicts demoted to the host tier first, and
    /// every rank reserves under the lower share; raised, it takes a new epoch, whose ranks
    /// divide the larger share ([`optional_fraction_effect`]).
    #[reload(by = optional_fraction_effect)]
    pub mem_fraction_static: Option<f64>,
    /// KV cache tiering and prefix caching options (`kv_cache_config`).
    #[reload(fields, rename = "kv_cache_config")]
    pub kv_cache: KvCacheConfig,
    /// Scheduler batching and admission options (`scheduler_config`).
    #[reload(fields, rename = "scheduler_config")]
    pub scheduler: SchedulerConfig,
    /// Speculative decoding options (`speculative_config`). `None` when the table is omitted (no
    /// speculation); `Some(...)` when `[speculative_config]` is stated (if `num_speculative_tokens`
    /// is omitted inside the table, the leader resolves it from the checkpoint's native draft block
    /// size).
    #[reload(generation, rename = "speculative_config")]
    pub speculative: Option<SpeculativeConfig>,
    /// Mixture-of-experts parallelism options (`moe_config`).
    #[reload(fields, rename = "moe_config")]
    pub moe: MoeConfig,
    /// CUDA graph capture ladder options (`cuda_graph_config`).
    #[reload(generation, rename = "cuda_graph_config")]
    pub cuda_graph: CudaGraphConfig,
    /// The kernel and module builder every engine process compiles and finds its kernels' modules
    /// through (`builder_config`): its read-only roots, its writable root and the bounds of its
    /// build jobs. An engine reads it once, at its start.
    #[reload(epoch, rename = "builder_config")]
    pub builder: proto::config::BuilderConfig,
    /// Worker watchdog, reporting, and device-check options (`worker_config`).
    #[reload(fields, rename = "worker_config")]
    pub worker: WorkerConfig,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            package: None,
            builtins: None,
            max_running_requests: positive(proto::config::DEFAULT_MAX_RUNNING_REQUESTS),
            max_num_batched_tokens: None,
            // The most the OpenAI API admits per position (`top_logprobs` lies in 0..=20), so
            // every request of that API is served.
            max_logprobs: 20,
            mem_fraction_static: None,
            kv_cache: KvCacheConfig::default(),
            scheduler: SchedulerConfig::default(),
            speculative: None,
            moe: MoeConfig::default(),
            cuda_graph: CudaGraphConfig::default(),
            builder: proto::config::BuilderConfig::default(),
            worker: WorkerConfig::default(),
        }
    }
}

/// Daemon HTTP/admin listeners, Storage Server settings, update policy, and logging options.
#[derive(Debug, Clone, Default, PartialEq, Reload)]
pub struct ServiceOptions {
    /// Client HTTP server behavior (`server_config`).
    #[reload(step, rename = "server_config")]
    pub server: ServerConfig,
    /// The daemon's listeners (`admin_config`): the client API's address and
    /// the admin API's Unix sockets. How the HTTP server responds is
    /// `server_config`'s.
    #[reload(daemon, rename = "admin_config")]
    pub admin: AdminConfig,
    /// The settings of the deployment's Storage Server on every node it serves on
    /// (`storage_config`). A change of the settings a running server reads when it acts takes
    /// effect at the next step, in the running servers; one of the settings fixed when a server's
    /// processes start replaces every node's server, and the engines follow as an epoch
    /// ([`storage_effect`]).
    #[reload(by = storage_effect, rename = "storage_config")]
    pub storage: storage::ServerSettings,
    /// In-flight request migration options (`migration_config`).
    #[reload(step, rename = "migration_config")]
    pub migration: MigrationConfig,
    /// Update trial, transfer throttling, and switchover options (`update_config`).
    #[reload(step, rename = "update_config")]
    pub update: UpdateConfig,
    /// Daemon and engine log verbosity options (`logging_config`).
    #[reload(daemon, rename = "logging_config")]
    pub logging: LoggingConfig,
}

/// Pre-switch sanitizer, CUPTI profiling, and external KV-event telemetry options.
#[derive(Debug, Clone, Default, PartialEq, Reload)]
pub struct DiagnosticsOptions {
    /// Pre-switch colocated sanitizer configuration (`sanitizer_config`).
    #[reload(fields, rename = "sanitizer_config")]
    pub sanitizer: proto::config::SanitizerConfig,
    /// CUPTI counters and kernel-record profiling options (`profiling_config`).
    #[reload(fields, rename = "profiling_config")]
    pub profiling: ProfilingConfig,
    /// The KV events the schedulers publish in SGLang's ZMQ format (`kv_events_config`).
    #[reload(fields, rename = "kv_events_config")]
    pub kv_events: proto::config::KvEventsConfig,
}

/// Live operator control state applied at step boundaries without restarting engines.
#[derive(Debug, Clone, Default, PartialEq, Reload)]
pub struct ServingControls {
    /// Whether new requests wait in the daemon instead of reaching an engine; the requests in
    /// flight go on. A change takes effect from the next request on.
    #[reload(step)]
    pub paused: bool,
    /// Whether the engines give back their KV cache and CUDA graph storage and keep their
    /// weights. While asleep new requests wait; once awake again, the token requests that were
    /// in flight are recomputed and the video requests continue from their stored step. A
    /// change takes effect at the engines' next step boundary.
    #[reload(step)]
    pub asleep: bool,
    /// How many times the prefix cache was flushed: each change of the number revokes every
    /// cached prefix page at the engines' next step boundary, the requests in flight keeping
    /// the pages they hold.
    #[reload(step)]
    pub flush: u64,
    /// The LoRA adapters the workers hold (`[adapters]`), each the directory of an adapter
    /// under the name a request states as its model to compute with it. A change loads the
    /// adapters it adds into free slots of the workers' adapter pool and unloads the ones it
    /// removes, from the next request on; an engine that starts later loads every one of them.
    #[reload(step)]
    pub adapters: std::collections::BTreeMap<String, String>,
}

/// The daemon's listeners (`admin_config`): the address its HTTP server serves the client API
/// on and the port the leader joins the deployment's other nodes at. The admin API is served
/// apart from them, on the Unix socket `admin.sock` of the daemon's instance directory, whose
/// file permissions (its owner alone) are its access. The daemon binds every listener when it
/// starts and states their endpoints in its readiness record, which is where a caller finds
/// them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdminConfig {
    /// TCP address the server listens on.
    pub host: String,
    /// TCP port the server listens on; 0, the default, picks a free one.
    pub port: u16,
    /// Unix domain socket to listen on instead of TCP; a stale socket file
    /// is replaced and the socket file is removed at shutdown.
    pub uds: Option<String>,
    /// The TCP port the leader accepts the deployment's other nodes on, on every interface,
    /// and the port they join it at on the first host of `hosts`; bound only by a deployment
    /// of several nodes.
    pub join: u16,
    /// The lease under which every other node runs the deployment's processes
    /// (`crate::supervision::lease`): a node that has not had a heartbeat renewed for a third of
    /// it ends them, and the leader takes the processes of a node it lost as ended once the
    /// whole lease passed since it last heard the node. At least [`MIN_NODE_LEASE`].
    #[serde(with = "values::duration")]
    pub node_lease: Duration,
}

impl Default for AdminConfig {
    fn default() -> Self {
        Self {
            host: proto::DEFAULT_ADMIN_HOST.to_owned(),
            port: 0,
            uds: None,
            join: JOIN_PORT,
            node_lease: DEFAULT_NODE_LEASE,
        }
    }
}

/// How long the processes of an ending session have after `SIGTERM` to end in order (an engine
/// closes its workers and destroys its NCCL communicators, releasing `/dev/shm/nccl-*` segments)
/// before the session is sent `SIGKILL`.
pub(crate) const TERMINATE_GRACE: Duration = Duration::from_secs(10);

/// The least lease a deployment of several nodes may state: three times the grace the
/// supervisor gives a process between `SIGTERM` and `SIGKILL` ([`TERMINATE_GRACE`]), which
/// leaves a third of the lease for the kernel to reap what was killed and for the clocks to
/// drift.
pub const MIN_NODE_LEASE: Duration = Duration::from_secs(3 * TERMINATE_GRACE.as_secs());

/// The lease a deployment states when it states none (`admin_config.node_lease`).
pub const DEFAULT_NODE_LEASE: Duration = MIN_NODE_LEASE;

/// The default `admin_config.join`: a fixed port, since the other nodes of a deployment reach the
/// leader at it before they can read anything the leader reports.
pub const JOIN_PORT: u16 = 29700;

/// How the deployment moves to a new configuration in a generation or another epoch
/// (`update_config`): how long the trial lasts before it commits, how the transfers yield to the
/// serving epoch, and how the requests in flight continue across the switch. When a trial rolls
/// back by itself is the deployment's `trial` controller's decision (`packages/controllers/trial`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UpdateConfig {
    /// How long a trial lasts: an update that no fault and no controller rolled back by then
    /// commits, and the kept side is released.
    #[serde(with = "values::duration")]
    pub trial: Duration,
    /// How the requests an epoch's switch migrates continue on the target: `keep`, finding
    /// their committed blocks by their keys, or `recompute`, computing their state again.
    pub in_flight: InFlight,
    /// How much longer than before the change a serving scheduler's step
    /// may take while the next image prepares, as a fraction (`0.1` for
    /// 10%), past which the leader halves the byte budgets of the links the
    /// change's transfers use, and restores them once the steps are back
    /// within it. Steps are compared within their batch-size range. Like the
    /// trial controller's thresholds it has no default: it is measured on the target
    /// hardware and workload (`docs/configuration.md`); unset, the transfers
    /// take their links' whole budgets.
    pub transfer_slowdown: Option<f64>,
    /// The span of serving steps before a preparation that each scheduler's
    /// baseline step times are read from (`transfer_slowdown`), and before a
    /// switch that a trial's baseline of the kept side is read from.
    #[serde(with = "values::duration")]
    pub baseline: Duration,
    /// The fewest batches of one batch-size range that make a scheduler's
    /// baseline step time in that range, so that a range the load visited
    /// for a few steps sets none.
    pub baseline_batches: NonZeroU32,
    /// The fraction of the new requests of the replicas an epoch update moves that its targets
    /// take, in `[0, 1]`: `1` routes every new request to the targets once they serve, and the
    /// previous epoch drains (`hlse_core::updater::EpochPlan::share`). Every update refuses a
    /// share below `1`: a generation's update moves every request at once, and an epoch update
    /// hands every request over at one step boundary (`crate::leader::updates::beside_refusal`).
    pub share: f64,
    /// A directory the leader's daemon records its trace of convergence in: every input its
    /// updater and the deployment's revisions act on, with what it sent and the state it left,
    /// one file per daemon process (`crate::updates::trace`), which
    /// `tools/verification/convergence` checks against its model. Unset, nothing is recorded.
    pub trace: Option<PathBuf>,
    /// Consecutive post-commit engine losses (`Stalled`, fatal `Fault`, or `ProcessExit` on a
    /// serving revision without an intervening completed healthy request) before the leader
    /// automatically rolls back to the most recent earlier converged revision (`0` disables
    /// automatic post-commit rollback).
    pub post_commit_stall_rollback_count: u32,
}

/// The default `update_config.trial`: half a minute of serving on the new, within which a fault
/// or a threshold of the deployment's trial controller rolls it back.
pub const TRIAL: Duration = Duration::from_secs(30);

/// The default `update_config.baseline`: a minute of a serving epoch's steps,
/// which holds every scheduler's steps of the batch sizes its load visits.
pub const BASELINE: Duration = Duration::from_secs(60);

/// The default `update_config.baseline_batches`: enough batches of one size
/// that a few steps the load passed through set no baseline.
pub const BASELINE_BATCHES: NonZeroU32 = NonZeroU32::new(20).unwrap();

impl Default for UpdateConfig {
    fn default() -> Self {
        Self {
            trial: TRIAL,
            in_flight: InFlight::Keep,
            transfer_slowdown: None,
            baseline: BASELINE,
            baseline_batches: BASELINE_BATCHES,
            share: 1.0,
            trace: None,
            post_commit_stall_rollback_count: 0,
        }
    }
}

/// The chat options the epoch's processors read (`hlse::checkpoint::Checkpoint::chat`):
/// `chat_config` with its template as its text, read here from a template file, so every engine
/// of the epoch renders the template the leader read, wherever it runs, and no engine reads a
/// file of the configuration.
///
/// # Errors
///
/// A template file that does not read.
fn chat(config: &ChatConfig) -> anyhow::Result<hlse::processor::ChatOptions> {
    use hlse::processor::ChatOptions;

    let template = match &config.template {
        None => None,
        Some(proto::config::ChatTemplateSource::Inline(source)) => Some(source.clone()),
        Some(proto::config::ChatTemplateSource::File(path)) => Some(
            std::fs::read_to_string(path)
                .with_context(|| format!("reading `chat_config.template` {}", path.display()))?,
        ),
    };

    Ok(ChatOptions {
        template,
        template_kwargs: config
            .template_kwargs
            .iter()
            .flatten()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect(),
        content_format: config.template_content_format,
        reasoning_parser: config.reasoning_parser,
    })
}

/// The configuration this deployment's epoch engines are built from.
///
/// The engines' build is the one this daemon's image starts with this daemon's sysroot
/// ([`builder::sysroot::engine_build`]): a daemon starts every engine from its own image, in its
/// own environment. An epoch a daemon of another image or sysroot started states the build its
/// engines reported, so a configuration of this build differs from it and triggers an epoch
/// update.
pub fn engine_config(config: &Config) -> anyhow::Result<proto::config::EngineConfig> {
    let engine_host = config
        .placement
        .engine_host
        .clone()
        .or_else(|| {
            config
                .placement
                .worker_groups
                .as_ref()
                .and_then(|groups| groups.iter().flat_map(|group| group.ranks.iter()).next())
                .map(|rank| rank.host.trim())
                .filter(|host| !host.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| leader_host(config));
    let worker_groups = match &config.placement.worker_groups {
        Some(stated) => proto::config::WorkerGroupConfig::place(stated.clone(), &engine_host)
            .context("placing `worker_groups`")?,
        None => proto::config::WorkerGroupConfig::shorthand(
            &engine_host,
            &config.placement.device,
            config.placement.tensor_parallel_size.get(),
            config.placement.data_parallel_size.get(),
        )?,
    };
    let mem_fraction_static = config.engine.mem_fraction_static.ok_or_else(|| {
        anyhow::anyhow!(
            "the package sets no `mem_fraction_static`: set `mem_fraction_static` in (0, 1] \
             in its `[package.metadata.hlse]`"
        )
    })?;
    let engine = proto::config::EngineConfig {
        executable: builder::sysroot::engine_build(),
        model: proto::config::ModelConfig {
            // The stated sources; the leader resolves each to the directory its engines
            // open when it resolves the checkpoint (`leader::prepare::prepare_engine`).
            model: model(config).to_owned(),
            root: None,
            locks: proto::checkpoint::Locks::default(),
            base: None,
            lora_path: stated(
                config.checkpoint.lora.as_deref(),
                config.checkpoint.lora_dir.as_deref(),
            )
            .map(str::to_owned),
            max_model_len: config.checkpoint.max_model_len.map_or(0, NonZeroU32::get),
            dtype: config.checkpoint.dtype,
            generation_limits: Default::default(),
            bos: 0,
            eos: Vec::new(),
        },
        parallel: proto::config::ParallelConfig {
            tensor_parallel_size: config.placement.tensor_parallel_size,
            data_parallel_size: config.placement.data_parallel_size,
            engine_host,
            worker_groups,
            role: proto::config::ReplicaRole::Unified,
            replicas: config.placement.replicas.clone(),
        },
        max_running_requests: config.engine.max_running_requests,
        max_num_batched_tokens: config.engine.max_num_batched_tokens,
        max_logprobs: config.engine.max_logprobs,
        device: config.placement.device.clone(),
        scheduler: config.engine.scheduler.clone(),
        media: config.checkpoint.media.clone(),
        mem_fraction_static,
        load: {
            let mut load = config.checkpoint.load.clone();
            if let Some(format) = &config.checkpoint.load_format {
                load.format = format.clone();
            }
            load
        },
        kv_cache: config.engine.kv_cache.clone(),
        moe: config.engine.moe.clone(),
        cuda_graph: config.engine.cuda_graph.clone(),
        builder: config.engine.builder.clone(),
        worker: config.engine.worker.clone(),
        sanitizer: config.diagnostics.sanitizer,
        speculative: config.engine.speculative.clone().unwrap_or_default(),
        video: config.checkpoint.video.clone(),
        processor_options: config.checkpoint.mm_processor_kwargs.clone(),
        chat: chat(&config.checkpoint.chat)?,
        profiling: config.diagnostics.profiling.clone(),
        kv_events: config.diagnostics.kv_events.clone(),
        package: config.engine.package.clone().map(std::sync::Arc::new),
        // A configuration no package was read for (one an earlier executable handed over, whose
        // engines run the built-in packages it compiled in, or a test's) names no built-in
        // packages: the empty package, which differs from every package read from a source tree.
        builtins: std::sync::Arc::new(config.engine.builtins.clone().unwrap_or_default()),
    };
    refuse_split_union(&engine)?;
    Ok(engine)
}

/// Validates that a scheduler-based expert union (`data_parallel_size > 1` with
/// `moe_config.expert_parallel` and no dedicated expert group) partitions cleanly into one or
/// more contiguous, equal-sized intra-host expert unions (`>= 2` ranks per host).
///
/// Within each host, the union's schedulers exchange routed tokens over NVLink peers
/// (`ops::collective::expert_exchange`) inside one engine process; across hosts, each host runs
/// an independent intra-node expert union replica (e.g., 2-node `DEP4 + DEP4`) that migrates KV
/// across replicas through the existing disaggregation / Fabric path.
///
/// # Errors
///
/// When a multi-host scheduler expert union interleaves hosts, places unequal rank counts across
/// hosts, or assigns fewer than 2 ranks to a host.
fn refuse_split_union(engine: &proto::config::EngineConfig) -> anyhow::Result<()> {
    if !engine.parallel.replicas.is_empty() {
        let _ = engine.expand_replicas()?;
        return Ok(());
    }
    let _ = engine.expert_union_host_partitions()?;
    Ok(())
}

/// The configured model as it is stated: the repository (`model`) or the
/// directory (`model_dir`).
///
/// Empty while unstated; [`validate`] refuses that.
pub fn model(config: &Config) -> &str {
    stated(
        config.checkpoint.model.as_deref(),
        config.checkpoint.model_dir.as_deref(),
    )
    .unwrap_or_default()
}

/// Whether the configuration states a model, as a repository or a directory.
fn states_model(config: &Config) -> bool {
    config.checkpoint.model.is_some() || config.checkpoint.model_dir.is_some()
}

/// The single model name the API serves: `served_model_name`, else the model.
pub fn served_model_name(config: &Config) -> &str {
    config
        .checkpoint
        .served_model_name
        .as_deref()
        .unwrap_or_else(|| model(config))
}

/// Checks the rules the option types cannot express on their own.
///
/// `stated` records the paths the operator set, so the rank layout
/// shorthand is refused beside `worker_groups`. Rules that need the
/// served model's family run at startup instead
/// ([`refuse_foreign_options`]).
///
/// # Errors
///
/// Fails when `model` or `mem_fraction_static` is unset, `mem_fraction_static` lies outside
/// (0, 1], a rank layout-shorthand option is stated with `worker_groups`, the
/// server host or Unix socket path is blank,
/// `video_config.max_seconds` lies outside the durations the video API
/// admits, or a deployment that caches prefixes without a host tier states no
/// `kv_cache_config.host_gib` ([`validate_kv_cache`]).
pub fn validate(config: &Config, stated: &ExplicitKeys) -> anyhow::Result<()> {
    validate_checkpoints_and_adapters(config)?;
    validate_network_and_hosts(config)?;
    validate_compute_and_graphs(config, stated)?;
    validate_kv_cache(config)?;
    validate_timeouts_and_updates(config)?;
    Ok(())
}

/// Validates that a deployment that caches prefixes without a steady host tier
/// (`kv_cache_config.prefix_caching` with `host_tier = false`) states the host
/// memory its KV may take on each host (`kv_cache_config.host_gib`). Its
/// updates offload the cached blocks a GPU memory shortfall gives up to
/// temporary host storage instead of dropping them, and `host_gib` is the only
/// statement of how much host memory that storage may take: no share of the
/// host's memory stands in for it. A deployment with a host tier sizes it by
/// `host_ratio` when `host_gib` is unset, and one that caches no prefix keeps
/// nothing on the host, so neither needs it.
fn validate_kv_cache(config: &Config) -> anyhow::Result<()> {
    let kv = &config.engine.kv_cache;
    if let Some(block_size) = kv.block_size {
        anyhow::ensure!(
            block_size.get().is_power_of_two(),
            "invalid `kv_cache_config.block_size`: {} must be a power of two",
            block_size.get()
        );
    }
    anyhow::ensure!(
        kv.host_ratio.is_finite() && kv.host_ratio > 0.0,
        "invalid `kv_cache_config.host_ratio`: {} must be finite and positive",
        kv.host_ratio
    );
    anyhow::ensure!(
        !kv.prefix_caching || kv.host_tier || kv.host_gib.is_some(),
        "the package caches prefixes without a host tier (`kv_cache_config.host_tier = false`) \
         and sets no `kv_cache_config.host_gib`: set `host_gib` in its \
         `[package.metadata.hlse.kv_cache_config]` to the host memory, in GiB, the deployment's \
         KV may take on each host, which an update's switch offloads the cached blocks a GPU \
         memory shortfall gives up to"
    );
    Ok(())
}

/// Validates checkpoint source mutual exclusion (`model`/`model_dir`, `lora`/`lora_dir`) and
/// static LoRA adapter entries.
fn validate_checkpoints_and_adapters(config: &Config) -> anyhow::Result<()> {
    anyhow::ensure!(
        states_model(config),
        "the package names no model: set `model` or `model_dir` in its `[package.metadata.hlse]`"
    );
    // A checkpoint is stated once; the resolver checks a repository's name when it resolves
    // the checkpoint (`api::model::assets::model_source`).
    for (name, repository, directory) in [
        (
            "model",
            config.checkpoint.model.is_some(),
            config.checkpoint.model_dir.is_some(),
        ),
        (
            "lora",
            config.checkpoint.lora.is_some(),
            config.checkpoint.lora_dir.is_some(),
        ),
    ] {
        anyhow::ensure!(
            !(repository && directory),
            "`{name}` and `{name}_dir` both state one checkpoint: state one of them"
        );
    }
    // An adapter is named as a request's model, which the served model's name already is.
    for (name, path) in &config.controls.adapters {
        anyhow::ensure!(
            !name.is_empty(),
            "`adapters` names an adapter by an empty name"
        );
        anyhow::ensure!(
            name != served_model_name(config),
            "`adapters.{name}` is the served model's name: name the adapter otherwise"
        );
        anyhow::ensure!(
            !path.is_empty(),
            "`adapters.{name}` states no directory of the adapter"
        );
    }
    Ok(())
}

/// Validates cluster `hosts`, daemon admin listener/lease settings, KV-events endpoints, and
/// outbound egress/auth rules.
fn validate_network_and_hosts(config: &Config) -> anyhow::Result<()> {
    // Every scheduler binds the KV events' endpoints offset by its number from the first's.
    let events = &config.diagnostics.kv_events;
    for (name, endpoint) in [
        ("endpoint", &events.endpoint),
        ("replay_endpoint", &events.replay_endpoint),
    ] {
        if let Some(endpoint) = endpoint {
            anyhow::ensure!(
                proto::config::KvEventsConfig::offset(endpoint, 0).is_some(),
                "`kv_events_config.{name}` {endpoint} is no `tcp://<host>:<port>` endpoint"
            );
        }
    }
    let mut hosts = std::collections::BTreeSet::new();
    for host in &config.placement.hosts {
        anyhow::ensure!(!host.trim().is_empty(), "`hosts` names an empty host");
        anyhow::ensure!(hosts.insert(host), "`hosts` names {host} twice");
    }
    anyhow::ensure!(
        config.placement.hosts.len() < 2 || config.service.admin.join != 0,
        "`admin_config.join` is the port the other nodes reach the leader at: a deployment of \
         several nodes states a fixed one"
    );
    // A dial names one destination of the allowlist exactly, so an entry is one address.
    for address in &config.service.server.egress {
        anyhow::ensure!(
            proto::config::dialable(address),
            "`server_config.egress` entry {address:?} is no `<host>:<port>` or `unix:<path>` address"
        );
    }
    // A stated key is the token itself: an empty one would admit an empty bearer token.
    anyhow::ensure!(
        config
            .service
            .server
            .api_key
            .as_ref()
            .is_none_or(|key| !key.is_empty()),
        "`server_config.api_key` must not be empty"
    );
    // The daemon binds `admin_config`'s address, so an empty one fails here rather than at bind.
    let admin = &config.service.admin;
    anyhow::ensure!(
        admin.node_lease >= MIN_NODE_LEASE,
        "`admin_config.node_lease` must be at least {:?}: a node ends its processes a third of the \
         lease after its last renewed heartbeat and kills them {:?} later, which must leave a \
         third of the lease before the leader takes them as ended; got {:?}",
        MIN_NODE_LEASE,
        MIN_NODE_LEASE / 3,
        admin.node_lease
    );
    match &admin.uds {
        Some(path) => anyhow::ensure!(
            !path.trim().is_empty(),
            "`admin_config.uds` must not be empty"
        ),
        None => anyhow::ensure!(
            !admin.host.trim().is_empty(),
            "`admin_config.host` must not be empty"
        ),
    }
    Ok(())
}

/// Validates GPU placement, memory fraction, CUDA graph/video ladders, profiling counters, and
/// speculative decoding configuration.
fn validate_compute_and_graphs(config: &Config, stated: &ExplicitKeys) -> anyhow::Result<()> {
    // A kernel's records are CUPTI's, which a process whose counters are off never loads.
    let profiling = &config.diagnostics.profiling;
    anyhow::ensure!(
        profiling.counters || profiling.kernel_records.is_none(),
        "`profiling_config.kernel_records` is recorded by CUPTI, which `profiling_config.counters \
         = false` keeps unloaded: switch the counters on or leave the records unset"
    );
    let graphs = &config.engine.cuda_graph;
    increasing(
        "cuda_graph_config.decode_batch_sizes",
        &graphs.decode_batch_sizes,
    )?;
    increasing(
        "cuda_graph_config.prefill_token_sizes",
        &graphs.prefill_token_sizes,
    )?;
    increasing(
        "video_config.text_capacities",
        &config.checkpoint.video.text_capacities,
    )?;
    // The shorthand puts its ranks, in rank order, on the CUDA devices
    // the order names (the engine refuses two ranks of a host on one).
    let devices = &config.placement.device.devices;
    if !devices.is_empty() {
        let ranks =
            config.placement.tensor_parallel_size.get() * config.placement.data_parallel_size.get();
        anyhow::ensure!(
            config.placement.device.device == proto::config::DeviceKind::Cuda,
            "`device_config.devices` orders CUDA devices: `device_config.device` is `{}`",
            config.placement.device.device
        );
        anyhow::ensure!(
            devices.len() == ranks,
            "`device_config.devices` names {} devices for the {ranks} ranks of \
             `tensor_parallel_size` × `data_parallel_size`",
            devices.len()
        );
    }
    if let Some(speculative) = &config.engine.speculative {
        speculative.check().map_err(anyhow::Error::msg)?;
    }
    // Each rank grants itself this share of every device's total
    // storage, so every package states a finite value in (0, 1].
    let Some(fraction) = config.engine.mem_fraction_static else {
        anyhow::bail!(
            "the package sets no `mem_fraction_static`: set `mem_fraction_static` in (0, 1] \
             in its `[package.metadata.hlse]`"
        );
    };
    anyhow::ensure!(
        fraction.is_finite() && fraction > 0.0 && fraction <= 1.0,
        "invalid `mem_fraction_static`: {fraction} must be finite and in (0, 1]"
    );
    if config.placement.worker_groups.is_some()
        && let Some((option, _)) = scoped_options()
            .find(|(path, scope)| *scope == Scope::Shorthand && stated.contains(path))
    {
        anyhow::bail!(
            "`{option}` places ranks without a deployment layout; the stated `worker_groups` \
             place their own ranks"
        );
    }
    // The model holds the capacity to its own bounds when its processor
    // is bound; a duration that is no positive number admits nothing.
    if let Some(seconds) = config.checkpoint.video.max_seconds {
        anyhow::ensure!(
            seconds.is_finite() && seconds > 0.0,
            "`video_config.max_seconds` must be a positive number of seconds, got {seconds}"
        );
    }
    for (index, replica) in config.placement.replicas.iter().enumerate() {
        if let Some(graphs) = &replica.cuda_graph {
            increasing(
                &format!("replicas[{index}].cuda_graph_config.decode_batch_sizes"),
                &graphs.decode_batch_sizes,
            )?;
            increasing(
                &format!("replicas[{index}].cuda_graph_config.prefill_token_sizes"),
                &graphs.prefill_token_sizes,
            )?;
        }
        if let Some(speculative) = &replica.speculative {
            speculative.check().map_err(anyhow::Error::msg)?;
        }
        if let Some(fraction) = replica.mem_fraction_static {
            anyhow::ensure!(
                fraction.is_finite() && fraction > 0.0 && fraction <= 1.0,
                "invalid `replicas[{index}].mem_fraction_static`: {fraction} must be finite and \
                 in (0, 1]"
            );
        }
        if let Some(scheduler) = &replica.scheduler {
            if let Some(starvation) = scheduler.starvation_timeout {
                anyhow::ensure!(
                    !starvation.is_zero(),
                    "invalid `replicas[{index}].scheduler_config.starvation_timeout`: it must be \
                     positive when set"
                );
            }
            anyhow::ensure!(
                scheduler.balance_rel_threshold.is_finite()
                    && scheduler.balance_rel_threshold >= 0.0,
                "invalid `replicas[{index}].scheduler_config.balance_rel_threshold`: {} must be \
                 finite and non-negative",
                scheduler.balance_rel_threshold
            );
        }
        if let Some(device) = &replica.device
            && !device.devices.is_empty()
        {
            anyhow::ensure!(
                device.device == proto::config::DeviceKind::Cuda,
                "`replicas[{index}].device_config.devices` orders CUDA devices: `device` is `{}`",
                device.device
            );
            if replica.worker_groups.is_none() {
                let tp = replica
                    .tensor_parallel_size
                    .unwrap_or(config.placement.tensor_parallel_size)
                    .get();
                let dp = replica
                    .data_parallel_size
                    .unwrap_or(config.placement.data_parallel_size)
                    .get();
                anyhow::ensure!(
                    device.devices.len() == tp * dp,
                    "`replicas[{index}].device_config.devices` names {} devices for the {} ranks \
                     of `tensor_parallel_size` × `data_parallel_size`",
                    device.devices.len(),
                    tp * dp
                );
            }
        }
    }
    Ok(())
}

/// Validates worker, server, media, and update timing bounds and cross-timeout invariants.
fn validate_timeouts_and_updates(config: &Config) -> anyhow::Result<()> {
    config
        .engine
        .builder
        .validate()
        .map_err(anyhow::Error::msg)?;
    config
        .diagnostics
        .sanitizer
        .validate()
        .map_err(anyhow::Error::msg)?;
    // Zero worker/scheduler/KV/storage bounds would trip watchdogs, rendezvous, or staging
    // immediately.
    for (name, value) in [
        ("watchdog_timeout", config.engine.worker.watchdog_timeout),
        ("report_period", config.engine.worker.report_period),
    ] {
        if let Some(value) = value {
            anyhow::ensure!(
                !value.is_zero(),
                "invalid `worker_config.{name}`: it must be positive when set"
            );
        }
    }
    anyhow::ensure!(
        !config.engine.worker.join_timeout.is_zero(),
        "invalid `worker_config.join_timeout`: it must be positive"
    );
    if let Some(starvation) = config.engine.scheduler.starvation_timeout {
        anyhow::ensure!(
            !starvation.is_zero(),
            "invalid `scheduler_config.starvation_timeout`: it must be positive when set"
        );
    }
    let balance_rel = config.engine.scheduler.balance_rel_threshold;
    anyhow::ensure!(
        balance_rel.is_finite() && balance_rel >= 0.0,
        "invalid `scheduler_config.balance_rel_threshold`: {balance_rel} must be finite and non-negative"
    );
    if let Some(lease) = config.engine.kv_cache.lease {
        anyhow::ensure!(
            !lease.is_zero(),
            "invalid `kv_cache_config.lease`: it must be positive when set"
        );
    }
    let storage = &config.service.storage;
    anyhow::ensure!(
        storage.host_reserve_percent <= 100,
        "invalid `storage_config.host_reserve_percent`: {} must be in 0..=100",
        storage.host_reserve_percent
    );
    for (name, value) in [
        ("transfer_chunk_us", storage.transfer_chunk_us),
        ("transfer_progress_ms", storage.transfer_progress_ms),
        ("transfer_deadline_s", storage.transfer_deadline_s),
        ("put_deadline_s", storage.put_deadline_s),
        ("child_restart_s", storage.child_restart_s),
        ("shoot_down_s", storage.shoot_down_s),
    ] {
        anyhow::ensure!(
            value > 0,
            "invalid `storage_config.{name}`: it must be positive"
        );
    }
    anyhow::ensure!(
        !storage.handoff_transports.is_empty(),
        "invalid `storage_config.handoff_transports`: must name at least one transport"
    );
    anyhow::ensure!(
        storage.child_restart_max_s >= storage.child_restart_s,
        "invalid `storage_config.child_restart_max_s` ({}): must be at least \
         `storage_config.child_restart_s` ({})",
        storage.child_restart_max_s,
        storage.child_restart_s
    );
    if let Some(bytes) = storage.peer_staging_bytes {
        anyhow::ensure!(
            bytes > 0,
            "invalid `storage_config.peer_staging_bytes`: it must be positive when set"
        );
    }
    anyhow::ensure!(
        config.service.server.retry_after >= Duration::from_secs(1)
            && config.service.server.retry_after.subsec_nanos() == 0,
        "invalid `server_config.retry_after` ({:?}): must be at least 1s in whole seconds",
        config.service.server.retry_after
    );
    if let Some(request_timeout) = config.service.server.request_timeout {
        anyhow::ensure!(
            !request_timeout.is_zero(),
            "invalid `server_config.request_timeout`: it must be positive when set"
        );
    }
    for (name, value) in [
        ("timeout", config.checkpoint.media.timeout),
        ("connect_timeout", config.checkpoint.media.connect_timeout),
        ("probe_timeout", config.checkpoint.media.probe_timeout),
    ] {
        anyhow::ensure!(
            !value.is_zero(),
            "invalid `media_config.{name}`: it must be positive"
        );
    }
    anyhow::ensure!(
        config.checkpoint.media.connect_timeout <= config.checkpoint.media.timeout,
        "invalid `media_config.connect_timeout` ({:?}): it must not exceed `media_config.timeout` \
         ({:?})",
        config.checkpoint.media.connect_timeout,
        config.checkpoint.media.timeout
    );
    if let Some(slowdown) = config.service.update.transfer_slowdown {
        anyhow::ensure!(
            slowdown.is_finite() && slowdown > 0.0,
            "invalid `update_config.transfer_slowdown`: {slowdown} must be positive"
        );
    }
    anyhow::ensure!(
        !config.service.update.baseline.is_zero(),
        "invalid `update_config.baseline`: a baseline spans some time"
    );
    let share = config.service.update.share;
    anyhow::ensure!(
        (0.0..=1.0).contains(&share),
        "invalid `update_config.share`: {share} must be in [0, 1]"
    );
    Ok(())
}

/// This node's place in the deployment: the entry of `hosts` it was started as (`stated`,
/// `hlse serve --node`), else the one entry that resolves to an address of this host
/// ([`node::find`]); for a deployment that lists no hosts, the one node on this host.
///
/// # Errors
///
/// Fails when `hosts` lists hosts and this node is none of them, or several of them by address
/// and it was started as none; when it was started as an entry of a deployment that lists no
/// hosts; and when the entry of a node of several resolves to no address.
pub fn identity(config: &Config, stated: Option<&str>) -> anyhow::Result<Identity> {
    if config.placement.hosts.is_empty() {
        anyhow::ensure!(
            stated.is_none(),
            "this node was started as {}, and the deployment lists no `hosts`: a node is started \
             as one of its deployment's hosts",
            stated.unwrap_or_default()
        );
        return Identity::of(&[], &this_host(), config.service.admin.join);
    }
    let interfaces = node::LocalAddresses::of_host()?;
    let entry = node::find(&config.placement.hosts, stated, node::resolve, &interfaces)?;
    Identity::placed(config, &entry, &interfaces)
}

/// The leader's place in the deployment, on the leader: the node that serves the deployment's
/// API is its first host, which a later package of the deployment names first too.
///
/// # Errors
///
/// Fails when the first host of a deployment of several nodes resolves to no address.
pub fn leader_identity(config: &Config) -> anyhow::Result<Identity> {
    let interfaces = if config.placement.hosts.len() > 1 {
        node::LocalAddresses::of_host()?
    } else {
        node::LocalAddresses::default()
    };
    Identity::placed(config, &leader_host(config), &interfaces)
}

/// The leader's name in the deployment: the first of `hosts`, or this host's for a deployment
/// that lists none.
pub fn leader_host(config: &Config) -> String {
    config
        .placement
        .hosts
        .first()
        .cloned()
        .unwrap_or_else(this_host)
}

/// How a change of `storage_config` from `previous` to `next` takes effect: at the next step when
/// the running storage servers take every changed setting (`storage::ServerSettings::restarts`),
/// otherwise across an exec of the daemons that serve them, which a start always is.
fn storage_effect(
    previous: Option<&storage::ServerSettings>,
    next: &storage::ServerSettings,
) -> proto::reload::UpdateKind {
    match previous {
        Some(previous) if !previous.restarts(next) => proto::reload::UpdateKind::Step,
        _ => proto::reload::UpdateKind::Daemon,
    }
}

/// How a change of `hosts` from `previous` to `next` takes effect:
/// - `UpdateKind::Daemon` when a single-node deployment grows to several nodes (in-place exec on the
///   current leader to bind its join and process sockets), or when `hosts[0]` moves to another
///   joined node (planned leader handover to the new first host).
/// - `UpdateKind::Epoch` otherwise, when the same leader adds or removes other nodes.
pub fn hosts_effect(previous: Option<&Vec<String>>, next: &[String]) -> proto::reload::UpdateKind {
    match previous {
        Some(previous) if previous.len() < 2 && next.len() > 1 => proto::reload::UpdateKind::Daemon,
        Some(previous) if leader_switchover_target(previous, next).is_some() => {
            proto::reload::UpdateKind::Daemon
        }
        _ => proto::reload::UpdateKind::Epoch,
    }
}

/// Returns the target host (`next[0]`) when changing `hosts` from `previous` to `next` switches
/// leadership to a different node; `None` when the leader stays the same or no host is named.
pub fn leader_switchover_target(previous: &[String], next: &[String]) -> Option<String> {
    let current = previous.first()?;
    let named = next.first()?;
    (current != named).then(|| named.clone())
}

/// Refuses a change of `hosts` from `previous` to `next` that cannot be applied safely: handing
/// leadership (`hosts[0]`) to a host that is not already a member in `previous[1..]`.
///
/// # Errors
///
/// Fails, naming both nodes, when `next[0]` differs from `previous[0]` and is not already a
/// member listed in `previous[1..]`.
pub fn check_hosts_change(previous: &[String], next: &[String]) -> anyhow::Result<()> {
    let Some(leader) = previous.first() else {
        return Ok(());
    };
    let Some(named) = next.first() else {
        return Ok(());
    };
    if leader == named {
        return Ok(());
    }
    anyhow::ensure!(
        previous.len() >= 2 && previous[1..].iter().any(|host| host == named),
        "the deployment's leader is {leader}, and {named} is not a joined member of `hosts`: \
         first add {named} to `hosts` beside {leader} so its node joins, then move {named} first"
    );
    Ok(())
}

/// How a change of `mem_fraction_static` from `previous` to `next` takes effect, delegating to
/// the single authoritative [`proto::config::fraction_effect`] rule once both values are stated.
fn optional_fraction_effect(
    previous: Option<&Option<f64>>,
    next: &Option<f64>,
) -> proto::reload::UpdateKind {
    match (previous, next) {
        (Some(Some(previous)), Some(next)) => fraction_effect(Some(previous), next),
        _ => proto::reload::UpdateKind::Epoch,
    }
}

/// How a change of `worker_groups` from `previous` to `next` takes effect, delegating to the
/// single authoritative [`proto::config::worker_groups_effect`] rule.
fn groups_effect(
    previous: Option<&Option<Vec<proto::config::WorkerGroupConfig>>>,
    next: &Option<Vec<proto::config::WorkerGroupConfig>>,
) -> proto::reload::UpdateKind {
    match (previous, next) {
        (Some(Some(previous)), Some(next)) => worker_groups_effect(Some(previous), next),
        (Some(None), None) => proto::reload::UpdateKind::Step,
        _ => proto::reload::UpdateKind::Epoch,
    }
}

/// A node's place in its deployment: no option states it; it follows from the package's
/// `hosts` and the entry of them the node is ([`identity`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identity {
    /// This node's entry of `hosts`, which names it in the deployment: the ranks a layout places
    /// on it name it, and so does every record of its processes.
    pub host: String,
    /// This node's position in `hosts`; the leader is 0.
    pub rank: u32,
    /// The deployment's nodes.
    pub nodes: u32,
    /// The endpoint the leader accepts the other nodes on (`admin_config.join` on the first
    /// host), for a deployment of several nodes.
    pub join: Option<service::Endpoint>,
    /// The address the other nodes reach this node at, its entry resolved
    /// ([`node::address`]), for a deployment of several nodes.
    pub address: Option<std::net::IpAddr>,
}

impl Identity {
    /// The place of the node `this` in a deployment of `hosts` whose leader accepts the others
    /// at port `join`, without the address it is reached at.
    ///
    /// # Errors
    ///
    /// Fails when `hosts` lists hosts and `this` is not one of them.
    pub fn of(hosts: &[String], this: &str, join: u16) -> anyhow::Result<Self> {
        let Some(leader) = hosts.first() else {
            return Ok(Self {
                host: this.to_owned(),
                rank: 0,
                nodes: 1,
                join: None,
                address: None,
            });
        };
        let rank = hosts.iter().position(|host| host == this).with_context(|| {
            format!(
                "this host, {this}, is not one of the deployment's hosts ({}): serve the package \
                 on one of them",
                hosts.join(", ")
            )
        })?;
        let nodes = u32::try_from(hosts.len()).context("the deployment lists too many hosts")?;
        Ok(Self {
            host: this.to_owned(),
            rank: u32::try_from(rank).context("the deployment lists too many hosts")?,
            nodes,
            join: (nodes > 1).then(|| service::Endpoint::Tcp {
                host: leader.clone(),
                port: join,
            }),
            address: None,
        })
    }

    /// The place of the node `entry` in the deployment of `config`, with the address of a node
    /// of several, as this host, whose addresses `interfaces` lists, resolves its entry.
    ///
    /// # Errors
    ///
    /// Fails when `entry` is not one of `hosts`, or the entry of a node of several resolves to
    /// no address.
    fn placed(
        config: &Config,
        entry: &str,
        interfaces: &node::LocalAddresses,
    ) -> anyhow::Result<Self> {
        let mut identity = Self::of(&config.placement.hosts, entry, config.service.admin.join)?;
        if identity.nodes > 1 {
            identity.address = Some(node::address(entry, &node::resolve(entry), interfaces)?);
        }
        Ok(identity)
    }

    /// Whether this node is the leader, which serves the API, applies every package and runs
    /// the engines' control.
    pub fn leads(&self) -> bool {
        self.rank == 0
    }
}

/// This host's name, `uname(2)`'s node name: the name of the one node of a deployment that lists
/// no `hosts`, which names no other node.
fn this_host() -> String {
    rustix::system::uname()
        .nodename()
        .to_string_lossy()
        .into_owned()
}

/// Checks that a stated capture or capacity list is strictly increasing: the workers capture or
/// size each entry once, in order.
fn increasing(path: &str, values: &Option<Vec<NonZeroU32>>) -> anyhow::Result<()> {
    if let Some(values) = values {
        anyhow::ensure!(
            values.windows(2).all(|pair| pair[0] < pair[1]),
            "`{path}` must be strictly increasing, got {values:?}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_config() -> Config {
        let mut config = Config::default();
        config.checkpoint.model = Some("org/model".to_owned());
        config.engine.mem_fraction_static = Some(0.7);
        config
    }

    /// A package that caches prefixes without a host tier is refused unless it states
    /// `kv_cache_config.host_gib`, which bounds what its switches offload to the host; one with a
    /// host tier, or one that caches no prefix, needs none.
    #[test]
    fn validate_requires_host_gib_for_prefix_caching_without_a_host_tier() {
        let stated = ExplicitKeys::default();

        let mut unbudgeted = valid_config();
        unbudgeted.engine.kv_cache.host_tier = false;
        let err = validate(&unbudgeted, &stated).unwrap_err().to_string();
        assert!(err.contains("kv_cache_config.host_gib"), "{err}");

        let mut budgeted = unbudgeted.clone();
        budgeted.engine.kv_cache.host_gib = Some(std::num::NonZeroU64::MIN);
        validate(&budgeted, &stated).expect("a stated host_gib bounds the switch's host storage");

        let mut uncached = unbudgeted.clone();
        uncached.engine.kv_cache.prefix_caching = false;
        validate(&uncached, &stated).expect("a deployment that caches no prefix keeps no host KV");

        validate(&valid_config(), &stated).expect("a host tier is sized by host_ratio");
    }

    #[test]
    fn validate_and_engine_config_require_explicit_mem_fraction_static() {
        let stated = ExplicitKeys::default();
        let mut missing = Config::default();
        missing.checkpoint.model = Some("org/model".to_owned());

        let err = validate(&missing, &stated).unwrap_err().to_string();
        assert!(err.contains("mem_fraction_static"), "{err}");

        let err = engine_config(&missing).unwrap_err().to_string();
        assert!(err.contains("mem_fraction_static"), "{err}");
    }

    #[test]
    fn validate_enforces_timeout_bounds_and_media_ordering() {
        let stated = ExplicitKeys::default();
        validate(&valid_config(), &stated).expect("default config with model is valid");

        let mut zero_join = valid_config();
        zero_join.engine.worker.join_timeout = Duration::ZERO;
        let err = validate(&zero_join, &stated).unwrap_err().to_string();
        assert!(err.contains("worker_config.join_timeout"), "{err}");

        let mut zero_watchdog = valid_config();
        zero_watchdog.engine.worker.watchdog_timeout = Some(Duration::ZERO);
        let err = validate(&zero_watchdog, &stated).unwrap_err().to_string();
        assert!(err.contains("worker_config.watchdog_timeout"), "{err}");

        let mut zero_report = valid_config();
        zero_report.engine.worker.report_period = Some(Duration::ZERO);
        let err = validate(&zero_report, &stated).unwrap_err().to_string();
        assert!(err.contains("worker_config.report_period"), "{err}");

        let mut zero_starvation = valid_config();
        zero_starvation.engine.scheduler.starvation_timeout = Some(Duration::ZERO);
        let err = validate(&zero_starvation, &stated).unwrap_err().to_string();
        assert!(err.contains("scheduler_config.starvation_timeout"), "{err}");

        let mut zero_lease = valid_config();
        zero_lease.engine.kv_cache.lease = Some(Duration::ZERO);
        let err = validate(&zero_lease, &stated).unwrap_err().to_string();
        assert!(err.contains("kv_cache_config.lease"), "{err}");

        let mut zero_staging = valid_config();
        zero_staging.service.storage.peer_staging_bytes = Some(0);
        let err = validate(&zero_staging, &stated).unwrap_err().to_string();
        assert!(err.contains("storage_config.peer_staging_bytes"), "{err}");

        let mut zero_request = valid_config();
        zero_request.service.server.request_timeout = Some(Duration::ZERO);
        let err = validate(&zero_request, &stated).unwrap_err().to_string();
        assert!(err.contains("server_config.request_timeout"), "{err}");

        let mut zero_probe = valid_config();
        zero_probe.checkpoint.media.probe_timeout = Duration::ZERO;
        let err = validate(&zero_probe, &stated).unwrap_err().to_string();
        assert!(err.contains("media_config.probe_timeout"), "{err}");

        let mut connect_gt_total = valid_config();
        connect_gt_total.checkpoint.media.timeout = Duration::from_secs(5);
        connect_gt_total.checkpoint.media.connect_timeout = Duration::from_secs(10);
        let err = validate(&connect_gt_total, &stated)
            .unwrap_err()
            .to_string();
        assert!(err.contains("media_config.connect_timeout"), "{err}");

        for bad_ratio in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad_host_ratio = valid_config();
            bad_host_ratio.engine.kv_cache.host_ratio = bad_ratio;
            let err = validate(&bad_host_ratio, &stated).unwrap_err().to_string();
            assert!(err.contains("kv_cache_config.host_ratio"), "{err}");
        }

        let mut bad_reserve = valid_config();
        bad_reserve.service.storage.host_reserve_percent = 101;
        let err = validate(&bad_reserve, &stated).unwrap_err().to_string();
        assert!(err.contains("storage_config.host_reserve_percent"), "{err}");

        let mut zero_chunk = valid_config();
        zero_chunk.service.storage.transfer_chunk_us = 0;
        let err = validate(&zero_chunk, &stated).unwrap_err().to_string();
        assert!(err.contains("storage_config.transfer_chunk_us"), "{err}");

        let mut bad_restart = valid_config();
        bad_restart.service.storage.child_restart_s = 30;
        bad_restart.service.storage.child_restart_max_s = 10;
        let err = validate(&bad_restart, &stated).unwrap_err().to_string();
        assert!(err.contains("storage_config.child_restart_max_s"), "{err}");

        let mut bad_block_size = valid_config();
        bad_block_size.engine.kv_cache.block_size = std::num::NonZeroU32::new(48);
        let err = validate(&bad_block_size, &stated).unwrap_err().to_string();
        assert!(err.contains("kv_cache_config.block_size"), "{err}");

        let mut empty_handoff = valid_config();
        empty_handoff.service.storage.handoff_transports.clear();
        let err = validate(&empty_handoff, &stated).unwrap_err().to_string();
        assert!(err.contains("storage_config.handoff_transports"), "{err}");

        for bad_retry in [
            Duration::ZERO,
            Duration::from_millis(500),
            Duration::from_millis(1500),
        ] {
            let mut bad_retry_cfg = valid_config();
            bad_retry_cfg.service.server.retry_after = bad_retry;
            let err = validate(&bad_retry_cfg, &stated).unwrap_err().to_string();
            assert!(err.contains("server_config.retry_after"), "{err}");
        }

        let mut bad_replica_sched = valid_config();
        bad_replica_sched
            .placement
            .replicas
            .push(proto::config::ReplicaConfig {
                scheduler: Some(proto::config::SchedulerConfig {
                    starvation_timeout: Some(Duration::ZERO),
                    ..Default::default()
                }),
                ..Default::default()
            });
        let err = validate(&bad_replica_sched, &stated)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("replicas[0].scheduler_config.starvation_timeout"),
            "{err}"
        );
    }

    #[test]
    fn engine_config_preserves_unset_kv_cache_lease_without_substituting_node_lease() {
        let mut config = valid_config();
        config.service.admin.node_lease = Duration::from_secs(42);
        config.engine.kv_cache.lease = None;
        let engine = engine_config(&config).expect("default engine config");
        assert_eq!(engine.kv_cache.lease, None);
        assert_eq!(proto::config::Tuning::of(&engine, 1).lease, None);

        // An explicit `kv_cache_config.lease` is preserved unchanged.
        config.engine.kv_cache.lease = Some(Duration::from_secs(75));
        let explicit = engine_config(&config).expect("explicit lease engine config");
        assert_eq!(explicit.kv_cache.lease, Some(Duration::from_secs(75)));
        assert_eq!(
            proto::config::Tuning::of(&explicit, 2).lease,
            Some(Duration::from_secs(75))
        );
    }
}
