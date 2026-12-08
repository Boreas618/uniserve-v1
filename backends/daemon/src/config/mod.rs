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

use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context as _;
use proto::reload::Reload;
use proto::request::ModelDtype;
pub use proto::request::StandbyStorage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use args::{Stated, parse, parse_printed, parse_table, printed};
use proto::admin::InFlight;
pub use proto::config::{
    ChatConfig, ChatTemplateContentFormat, CudaGraphConfig, DeviceConfig, KvCacheConfig,
    LoadConfig, LoggingConfig, MediaConfig, MigrationConfig, MoeConfig, ProfilingConfig,
    ReasoningParser, SchedulerConfig, SchedulerOptions, ServerConfig, SpeculativeConfig,
    VideoConfig, WorkerConfig,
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

/// Classifies every field of a struct of the configuration, by its path: it expands to an
/// exhaustive pattern of the struct, so a field added to it does not compile until it is
/// classified here, and to each field's path (`prefix` and its name) with its scope.
macro_rules! classified {
    ($type:path, $prefix:literal, { $($field:ident: $scope:expr),* $(,)? }) => {{
        #[allow(dead_code, reason = "the pattern is the completeness check, never run")]
        fn exhaustive(value: &$type) {
            let $type { $($field: _),* } = value;
        }
        [$((concat!($prefix, stringify!($field)), $scope)),*]
    }};
}

/// The scope of every option that is not every deployment's, by configuration path: the
/// classification of every field of the configuration, and of the tables classified field
/// by field.
fn scoped_options() -> impl Iterator<Item = (&'static str, Scope)> {
    use Scope::{Every, Kind as Of, Shorthand};
    let top = classified!(Config, "", {
        model: Every,
        model_dir: Every,
        served_model_name: Every,
        max_model_len: Every,
        lora: Of(Kind::Video),
        lora_dir: Of(Kind::Video),
        dtype: Every,
        load_format: Every,
        mm_processor_kwargs: Every,
        package: Every,
        builtins: Every,
        max_running_requests: Every,
        max_num_batched_tokens: Of(Kind::Chat),
        max_logprobs: Every,
        mem_fraction_static: Every,
        tensor_parallel_size: Shorthand,
        data_parallel_size: Every,
        worker_groups: Every,
        hosts: Every,
        engine_host: Every,
        server_config: Every,
        admin_config: Every,
        storage_config: Every,
        load_config: Every,
        kv_cache_config: Every,
        // Classified field by field below.
        scheduler_config: Every,
        speculative_config: Of(Kind::Chat),
        migration_config: Every,
        update_config: Every,
        // Classified field by field below.
        device_config: Every,
        moe_config: Of(Kind::Chat),
        cuda_graph_config: Every,
        builder_config: Every,
        worker_config: Every,
        sanitizer_config: Every,
        profiling_config: Every,
        kv_events_config: Of(Kind::Chat),
        logging_config: Every,
        chat_config: Of(Kind::Chat),
        video_config: Of(Kind::Video),
        media_config: Of(Kind::Video),
        paused: Every,
        asleep: Every,
        flush: Every,
        adapters: Of(Kind::Chat),
    });
    let scheduler = classified!(SchedulerOptions, "scheduler_config.", {
        max_queued_requests: Every,
        chunked_prefill_size: Of(Kind::Chat),
        max_batch: Every,
        schedule_fuel: Every,
        starvation_timeout: Every,
        prefetch_min_tokens: Every,
    });
    let devices = classified!(DeviceConfig, "device_config.", {
        device: Shorthand,
        devices: Shorthand,
        worker_hosts: Shorthand,
        queue_depth: Shorthand,
    });
    top.into_iter()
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
    stated: &Stated,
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

/// Every serving option.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Reload)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// The Hugging Face checkpoint the deployment serves, `<owner>/<name>[@<revision>][/<folder>]`:
    /// a repository at its default branch or at a branch, tag or commit, and the folder of it that
    /// holds the checkpoint when it is not the root, read from the standard cache's snapshot of
    /// the revision; this or `model_dir` is required.
    #[reload(epoch)]
    pub model: Option<String>,
    /// A local checkpoint directory the deployment serves, read in place, instead of a
    /// repository (`model`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(epoch)]
    pub model_dir: Option<PathBuf>,
    /// The single model name the API serves; `model` when unset. A change renames the
    /// deployment's API from the next request on: a request naming the former name is refused,
    /// and the requests in flight under it end as they would have.
    #[reload(step)]
    pub served_model_name: Option<String>,
    /// Longest sequence a request may reach, in tokens. Unset, a checkpoint
    /// with a root `config.json` uses its `max_position_embeddings` (8192
    /// when it declares none) and a video pipeline its family's default
    /// prompt bound.
    #[reload(epoch)]
    pub max_model_len: Option<NonZeroU32>,
    /// A weight adapter fused into the checkpoint's weights at load, for
    /// every request of the deployment: the Hugging Face repository, or the
    /// folder of one (`<owner>/<name>[@<revision>][/<folder>]`, as `model`),
    /// that holds the adapter in its family's declared file beside the
    /// contract of the student it is. Video families only.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(epoch)]
    pub lora: Option<String>,
    /// The adapter (`lora`) as a local directory holding it, read in place.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(epoch)]
    pub lora_dir: Option<PathBuf>,
    /// Element type of parameters and activations.
    #[reload(epoch)]
    pub dtype: ModelDtype,
    /// Weight load format selecting `load/<load_format>/<dtype>` (`"safetensors"`, `"dummy"`,
    /// etc.). Overrides `load_config.format` when set.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(epoch)]
    pub load_format: Option<String>,
    /// Options of the model's multimodal processor; the processor refuses
    /// one it does not take. The engines' processor sizes requests by them, and an engine
    /// profiles the largest requests they admit at its start.
    #[reload(epoch)]
    pub mm_processor_kwargs: serde_json::Map<String, Value>,
    /// The deployment's root package as the engines build it, set by the base when it reads
    /// the package ([`crate::package::Package`]) and never stated: its directory and the digest
    /// of its source. A package that does not depend on the interface crate has none. Another
    /// digest is a kernel generation: the serving engines open the model in the new module
    /// beside the serving one, capture every graph with it, and switch to it whole at a step
    /// boundary.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(generation)]
    pub package: Option<proto::config::Package>,
    /// The built-in packages the engines serve beside the deployment's
    /// (`proto::config::EngineConfig::builtins`), set by the base when it reads the package and
    /// never stated: `packages/builtins` of the HLSE source tree the executable was built
    /// from, and the digest of its source. Another digest, an edit of a built-in model, layer or
    /// kernel, is a kernel generation, as another digest of the deployment's package is. None
    /// for a configuration no package was read for: its engines run the built-in packages their
    /// executable compiled in.
    #[serde(skip_serializing_if = "Option::is_none")]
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
    /// allocations and the KV cache, in (0, 1]. A deployment group's
    /// `mem_fraction_static` overrides it. Lowered, it takes effect in the serving engines: the
    /// KV cache gives back its tail, the blocks it evicts demoted to the host tier first, and
    /// every rank reserves under the lower share; raised, it takes a new epoch, whose ranks
    /// divide the larger share ([`fraction_effect`]).
    #[reload(by = fraction_effect)]
    pub mem_fraction_static: f64,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(by = groups_effect)]
    pub worker_groups: Option<Vec<proto::config::WorkerGroupConfig>>,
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
    #[reload(step)]
    pub server_config: ServerConfig,
    /// The daemon's listeners (`admin_config`): the client API's address and
    /// the admin API's Unix sockets. How the HTTP server responds is
    /// `server_config`'s.
    #[reload(daemon)]
    pub admin_config: AdminConfig,
    /// The settings of the deployment's Storage Server on every node it serves on
    /// (`storage_config`). A change of the settings a running server reads when it acts takes
    /// effect at the next step, in the running servers; one of the settings fixed when a server's
    /// processes start replaces every node's server, and the engines follow as an epoch
    /// ([`storage_effect`]).
    #[reload(by = storage_effect)]
    pub storage_config: storage::ServerSettings,
    #[reload(epoch)]
    pub load_config: LoadConfig,
    #[reload(fields)]
    pub kv_cache_config: KvCacheConfig,
    #[reload(fields)]
    pub scheduler_config: SchedulerOptions,
    #[reload(fields)]
    pub speculative_config: SpeculativeConfig,
    #[reload(step)]
    pub migration_config: MigrationConfig,
    #[reload(step)]
    pub update_config: UpdateConfig,
    #[reload(fields)]
    pub device_config: DeviceConfig,
    #[reload(fields)]
    pub moe_config: MoeConfig,
    #[reload(generation)]
    pub cuda_graph_config: CudaGraphConfig,
    /// The kernel and module builder every engine process compiles and finds its kernels' modules
    /// through (`builder_config`): its read-only roots, its writable root and the bounds of its
    /// build jobs. An engine reads it once, at its start.
    #[reload(epoch)]
    pub builder_config: proto::config::BuilderConfig,
    #[reload(fields)]
    pub worker_config: WorkerConfig,
    /// Pre-switch colocated sanitizer configuration (`sanitizer_config`).
    #[reload(fields)]
    pub sanitizer_config: proto::config::SanitizerConfig,
    #[reload(fields)]
    pub profiling_config: ProfilingConfig,
    /// The KV events the schedulers publish in SGLang's ZMQ format (`kv_events_config`).
    #[reload(fields)]
    pub kv_events_config: proto::config::KvEventsConfig,
    #[reload(daemon)]
    pub logging_config: LoggingConfig,
    #[reload(epoch)]
    pub chat_config: ChatConfig,
    #[reload(epoch)]
    pub video_config: VideoConfig,
    #[reload(daemon)]
    pub media_config: MediaConfig,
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
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    #[reload(step)]
    pub adapters: std::collections::BTreeMap<String, String>,
}

impl Default for Config {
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
            mm_processor_kwargs: serde_json::Map::new(),
            package: None,
            builtins: None,
            max_running_requests: positive(128),
            max_num_batched_tokens: None,
            // The most the OpenAI API admits per position (`top_logprobs` lies in 0..=20), so
            // every request of that API is served.
            max_logprobs: 20,
            mem_fraction_static: 0.7,
            tensor_parallel_size: NonZeroUsize::MIN,
            data_parallel_size: NonZeroUsize::MIN,
            worker_groups: None,
            hosts: Vec::new(),
            engine_host: None,
            server_config: ServerConfig::default(),
            admin_config: AdminConfig::default(),
            storage_config: storage::ServerSettings::default(),
            load_config: LoadConfig::default(),
            kv_cache_config: KvCacheConfig::default(),
            scheduler_config: SchedulerOptions::default(),
            speculative_config: SpeculativeConfig::default(),
            migration_config: MigrationConfig::default(),
            update_config: UpdateConfig::default(),
            device_config: DeviceConfig::default(),
            moe_config: MoeConfig::default(),
            cuda_graph_config: CudaGraphConfig::default(),
            builder_config: proto::config::BuilderConfig::default(),
            worker_config: WorkerConfig::default(),
            sanitizer_config: proto::config::SanitizerConfig::default(),
            profiling_config: ProfilingConfig::default(),
            kv_events_config: proto::config::KvEventsConfig::default(),
            logging_config: LoggingConfig::default(),
            chat_config: ChatConfig::default(),
            video_config: VideoConfig::default(),
            media_config: MediaConfig::default(),
            paused: false,
            asleep: false,
            flush: 0,
            adapters: std::collections::BTreeMap::new(),
        }
    }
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
    use hlse::processor::{ChatOptions, ContentFormat};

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
        content_format: config.template_content_format.map(|format| match format {
            ChatTemplateContentFormat::String => ContentFormat::String,
            ChatTemplateContentFormat::OpenAi => ContentFormat::OpenAi,
            ChatTemplateContentFormat::Preserve => ContentFormat::Preserve,
        }),
        reasoning_parser: match config.reasoning_parser {
            ReasoningParser::Auto => hlse::processor::ReasoningParser::Auto,
            ReasoningParser::None => hlse::processor::ReasoningParser::None,
        },
    })
}

/// The configuration this deployment's epoch engines are built from.
///
/// The engines' build is the one this daemon's image starts with this daemon's sysroot
/// ([`builder::sysroot::engine_build`]): a daemon starts every engine from its own image, in its
/// own environment. An epoch a daemon of another image or sysroot started states the build its
/// engines reported, so a configuration of this build differs from it (`epoch::change`).
pub fn engine_config(config: &Config) -> anyhow::Result<proto::config::EngineConfig> {
    let engine_host = config
        .engine_host
        .clone()
        .or_else(|| {
            config
                .worker_groups
                .as_ref()
                .and_then(|groups| groups.iter().flat_map(|group| group.ranks.iter()).next())
                .map(|rank| rank.host.trim())
                .filter(|host| !host.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| leader_host(config));
    let worker_groups = match &config.worker_groups {
        Some(stated) => proto::config::WorkerGroupConfig::place(stated.clone(), &engine_host)
            .context("placing `worker_groups`")?,
        None => proto::config::WorkerGroupConfig::shorthand(
            &engine_host,
            &config.device_config,
            config.tensor_parallel_size.get(),
            config.data_parallel_size.get(),
        )?,
    };
    let engine = proto::config::EngineConfig {
        executable: builder::sysroot::engine_build(),
        model: proto::config::ModelConfig {
            // The stated sources; the leader resolves each to the directory its engines
            // open when it resolves the checkpoint (`leader::prepare::prepare_engine`).
            model: model(config).to_owned(),
            root: None,
            locks: proto::checkpoint::Locks::default(),
            base: None,
            lora_path: stated(config.lora.as_deref(), config.lora_dir.as_deref())
                .map(str::to_owned),
            max_model_len: config.max_model_len.map_or(0, NonZeroU32::get),
            dtype: config.dtype,
            generation_limits: Default::default(),
            bos: 0,
            eos: Vec::new(),
        },
        parallel: proto::config::ParallelConfig {
            tensor_parallel_size: config.tensor_parallel_size,
            data_parallel_size: config.data_parallel_size,
            engine_host,
            worker_groups,
        },
        max_running_requests: config.max_running_requests,
        max_num_batched_tokens: config.max_num_batched_tokens,
        max_logprobs: config.max_logprobs,
        device: config.device_config.clone(),
        scheduler: config.scheduler_config.clone().into(),
        media: config.media_config.clone(),
        mem_fraction_static: config.mem_fraction_static,
        load: {
            let mut load = config.load_config.clone();
            if let Some(format) = &config.load_format {
                load.format = format.clone();
            }
            load
        },
        kv_cache: config.kv_cache_config.clone(),
        moe: config.moe_config.clone(),
        cuda_graph: config.cuda_graph_config.clone(),
        builder: config.builder_config.clone(),
        worker: config.worker_config.clone(),
        sanitizer: config.sanitizer_config,
        speculative: config.speculative_config.clone(),
        video: config.video_config.clone(),
        processor_options: config.mm_processor_kwargs.clone(),
        chat: chat(&config.chat_config)?,
        profiling: config.profiling_config.clone(),
        kv_events: config.kv_events_config.clone(),
        package: config.package.clone(),
        // A configuration no package was read for (one an earlier executable handed over, whose
        // engines run the built-in packages it compiled in, or a test's) names no built-in
        // packages: the empty package, which differs from every package read from a source tree.
        builtins: config.builtins.clone().unwrap_or_default(),
    };
    refuse_split_union(&engine)?;
    Ok(engine)
}

/// Refuses an expert union of schedulers (`data_parallel_size` above one with
/// `moe_config.expert_parallel` and no dedicated expert group) whose ranks lie on several hosts.
///
/// The schedulers' workers exchange every routed layer's tokens over NVLink peers
/// (`ops::collective::expert_exchange`), so the union runs in one engine process on one host, which
/// holds every member: a host's engine refuses a share of the union. Refused here, the
/// deployment or the update names the layout before any process starts, rather than failing
/// once its engines meet.
///
/// # Errors
///
/// When such a union's ranks lie on more than one host.
fn refuse_split_union(engine: &proto::config::EngineConfig) -> anyhow::Result<()> {
    let groups = &engine.parallel.worker_groups;
    let dedicated = groups
        .iter()
        .any(|group| group.role == proto::config::WorkerGroupRole::Experts);
    if !engine.expert_union() || dedicated {
        return Ok(());
    }

    let hosts: std::collections::BTreeSet<&str> = groups
        .iter()
        .flat_map(|group| group.ranks.iter())
        .map(|rank| rank.host.as_str())
        .collect();
    anyhow::ensure!(
        hosts.len() == 1,
        "the {} schedulers share their routed experts (`moe_config.expert_parallel`) over ranks \
         on {} hosts ({}): an expert union of schedulers exchanges tokens over one host's \
         NVLink peers, so its ranks lie on one host",
        engine.parallel.data_parallel_size,
        hosts.len(),
        hosts.into_iter().collect::<Vec<_>>().join(", ")
    );
    Ok(())
}

/// The configured model as it is stated: the repository (`model`) or the
/// directory (`model_dir`).
///
/// Empty while unstated; [`validate`] refuses that.
pub fn model(config: &Config) -> &str {
    stated(config.model.as_deref(), config.model_dir.as_deref()).unwrap_or_default()
}

/// Whether the configuration states a model, as a repository or a directory.
fn states_model(config: &Config) -> bool {
    config.model.is_some() || config.model_dir.is_some()
}

/// The single model name the API serves: `served_model_name`, else the model.
pub fn served_model_name(config: &Config) -> &str {
    config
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
/// Fails when `model` is unset, `mem_fraction_static` lies outside
/// (0, 1], a rank layout-shorthand option is stated with `worker_groups`, the
/// server host or Unix socket path is blank, or
/// `video_config.max_seconds` lies outside the durations the video API
/// admits.
pub fn validate(config: &Config, stated: &Stated) -> anyhow::Result<()> {
    validate_checkpoints_and_adapters(config)?;
    validate_network_and_hosts(config)?;
    validate_compute_and_graphs(config, stated)?;
    validate_timeouts_and_updates(config)?;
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
        ("model", config.model.is_some(), config.model_dir.is_some()),
        ("lora", config.lora.is_some(), config.lora_dir.is_some()),
    ] {
        anyhow::ensure!(
            !(repository && directory),
            "`{name}` and `{name}_dir` both state one checkpoint: state one of them"
        );
    }
    // An adapter is named as a request's model, which the served model's name already is.
    for (name, path) in &config.adapters {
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
    let events = &config.kv_events_config;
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
    for host in &config.hosts {
        anyhow::ensure!(!host.trim().is_empty(), "`hosts` names an empty host");
        anyhow::ensure!(hosts.insert(host), "`hosts` names {host} twice");
    }
    anyhow::ensure!(
        config.hosts.len() < 2 || config.admin_config.join != 0,
        "`admin_config.join` is the port the other nodes reach the leader at: a deployment of \
         several nodes states a fixed one"
    );
    // A dial names one destination of the allowlist exactly, so an entry is one address.
    for address in &config.server_config.egress {
        anyhow::ensure!(
            proto::config::dialable(address),
            "`server_config.egress` entry {address:?} is no `<host>:<port>` or `unix:<path>` address"
        );
    }
    // A stated key is the token itself: an empty one would admit an empty bearer token.
    anyhow::ensure!(
        config
            .server_config
            .api_key
            .as_ref()
            .is_none_or(|key| !key.is_empty()),
        "`server_config.api_key` must not be empty"
    );
    // The daemon binds `admin_config`'s address, so an empty one fails here rather than at bind.
    let admin = &config.admin_config;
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
fn validate_compute_and_graphs(config: &Config, stated: &Stated) -> anyhow::Result<()> {
    // A kernel's records are CUPTI's, which a process whose counters are off never loads.
    let profiling = &config.profiling_config;
    anyhow::ensure!(
        profiling.counters || profiling.kernel_records.is_none(),
        "`profiling_config.kernel_records` is recorded by CUPTI, which `profiling_config.counters \
         = false` keeps unloaded: switch the counters on or leave the records unset"
    );
    let graphs = &config.cuda_graph_config;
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
        &config.video_config.text_capacities,
    )?;
    // The shorthand puts its ranks, in rank order, on the CUDA devices
    // the order names (the engine refuses two ranks of a host on one).
    let devices = &config.device_config.devices;
    if !devices.is_empty() {
        let ranks = config.tensor_parallel_size.get() * config.data_parallel_size.get();
        anyhow::ensure!(
            config.device_config.device == proto::config::DeviceKind::Cuda,
            "`device_config.devices` orders CUDA devices: `device_config.device` is `{}`",
            config.device_config.device
        );
        anyhow::ensure!(
            devices.len() == ranks,
            "`device_config.devices` names {} devices for the {ranks} ranks of \
             `tensor_parallel_size` × `data_parallel_size`",
            devices.len()
        );
    }
    config
        .speculative_config
        .check()
        .map_err(anyhow::Error::msg)?;
    // Each rank grants itself this share of every device's total
    // storage, so any finite value in (0, 1] is meaningful.
    anyhow::ensure!(
        config.mem_fraction_static.is_finite()
            && config.mem_fraction_static > 0.0
            && config.mem_fraction_static <= 1.0,
        "invalid `mem_fraction_static`: {} must be finite and in (0, 1]",
        config.mem_fraction_static
    );
    if config.worker_groups.is_some()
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
    if let Some(seconds) = config.video_config.max_seconds {
        anyhow::ensure!(
            seconds.is_finite() && seconds > 0.0,
            "`video_config.max_seconds` must be a positive number of seconds, got {seconds}"
        );
    }
    Ok(())
}

/// Validates worker, server, media, and update timing bounds and cross-timeout invariants.
fn validate_timeouts_and_updates(config: &Config) -> anyhow::Result<()> {
    // Zero worker bounds would trip watchdogs, rendezvous, or control-loop reports immediately.
    for (name, value) in [
        ("watchdog_timeout", config.worker_config.watchdog_timeout),
        ("report_period", config.worker_config.report_period),
        ("join_timeout", config.worker_config.join_timeout),
    ] {
        anyhow::ensure!(
            !value.is_zero(),
            "invalid `worker_config.{name}`: it must be positive"
        );
    }
    if let Some(request_timeout) = config.server_config.request_timeout {
        anyhow::ensure!(
            !request_timeout.is_zero(),
            "invalid `server_config.request_timeout`: it must be positive when set"
        );
    }
    for (name, value) in [
        ("timeout", config.media_config.timeout),
        ("connect_timeout", config.media_config.connect_timeout),
        ("probe_timeout", config.media_config.probe_timeout),
    ] {
        anyhow::ensure!(
            !value.is_zero(),
            "invalid `media_config.{name}`: it must be positive"
        );
    }
    anyhow::ensure!(
        config.media_config.connect_timeout <= config.media_config.timeout,
        "invalid `media_config.connect_timeout` ({:?}): it must not exceed `media_config.timeout` \
         ({:?})",
        config.media_config.connect_timeout,
        config.media_config.timeout
    );
    if let Some(slowdown) = config.update_config.transfer_slowdown {
        anyhow::ensure!(
            slowdown.is_finite() && slowdown > 0.0,
            "invalid `update_config.transfer_slowdown`: {slowdown} must be positive"
        );
    }
    anyhow::ensure!(
        !config.update_config.baseline.is_zero(),
        "invalid `update_config.baseline`: a baseline spans some time"
    );
    let share = config.update_config.share;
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
    if config.hosts.is_empty() {
        anyhow::ensure!(
            stated.is_none(),
            "this node was started as {}, and the deployment lists no `hosts`: a node is started \
             as one of its deployment's hosts",
            stated.unwrap_or_default()
        );
        return Identity::of(&[], &this_host(), config.admin_config.join);
    }
    let interfaces = node::Interfaces::of_host()?;
    let entry = node::find(&config.hosts, stated, node::resolve, &interfaces)?;
    Identity::placed(config, &entry, &interfaces)
}

/// The leader's place in the deployment, on the leader: the node that serves the deployment's
/// API is its first host, which a later package of the deployment names first too.
///
/// # Errors
///
/// Fails when the first host of a deployment of several nodes resolves to no address.
pub fn leader_identity(config: &Config) -> anyhow::Result<Identity> {
    let interfaces = if config.hosts.len() > 1 {
        node::Interfaces::of_host()?
    } else {
        node::Interfaces::default()
    };
    Identity::placed(config, &leader_host(config), &interfaces)
}

/// The leader's name in the deployment: the first of `hosts`, or this host's for a deployment
/// that lists none.
pub fn leader_host(config: &Config) -> String {
    config.hosts.first().cloned().unwrap_or_else(this_host)
}

/// How a change of `storage_config` from `previous` to `next` takes effect: at the next step when
/// the running storage servers take every changed setting (`storage::ServerSettings::restarts`),
/// otherwise across an exec of the daemons that serve them, which a start always is.
fn storage_effect(
    previous: Option<&storage::ServerSettings>,
    next: &storage::ServerSettings,
) -> proto::reload::Effect {
    match previous {
        Some(previous) if !previous.restarts(next) => proto::reload::Effect::Step,
        _ => proto::reload::Effect::Daemon,
    }
}

/// How a change of `hosts` from `previous` to `next` takes effect:
/// - `Effect::Daemon` when a single-node deployment grows to several nodes (in-place exec on the
///   current leader to bind its join and process sockets), or when `hosts[0]` moves to another
///   joined node (planned leader handover to the new first host).
/// - `Effect::Epoch` otherwise, when the same leader adds or removes other nodes.
pub fn hosts_effect(previous: Option<&Vec<String>>, next: &[String]) -> proto::reload::Effect {
    match previous {
        Some(previous) if previous.len() < 2 && next.len() > 1 => proto::reload::Effect::Daemon,
        Some(previous) if leader_switchover_target(previous, next).is_some() => {
            proto::reload::Effect::Daemon
        }
        _ => proto::reload::Effect::Epoch,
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

/// How a change of `worker_groups` from `previous` to `next` takes effect, delegating to the
/// single authoritative [`proto::config::worker_groups_effect`] rule.
fn groups_effect(
    previous: Option<&Option<Vec<proto::config::WorkerGroupConfig>>>,
    next: &Option<Vec<proto::config::WorkerGroupConfig>>,
) -> proto::reload::Effect {
    match (previous, next) {
        (Some(Some(previous)), Some(next)) => worker_groups_effect(Some(previous), next),
        (Some(None), None) => proto::reload::Effect::Step,
        _ => proto::reload::Effect::Epoch,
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
    fn placed(config: &Config, entry: &str, interfaces: &node::Interfaces) -> anyhow::Result<Self> {
        let mut identity = Self::of(&config.hosts, entry, config.admin_config.join)?;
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
        Config {
            model: Some("org/model".to_owned()),
            ..Config::default()
        }
    }

    #[test]
    fn validate_enforces_timeout_bounds_and_media_ordering() {
        let stated = Stated::default();
        validate(&valid_config(), &stated).expect("default config with model is valid");

        let mut zero_join = valid_config();
        zero_join.worker_config.join_timeout = Duration::ZERO;
        let err = validate(&zero_join, &stated).unwrap_err().to_string();
        assert!(err.contains("worker_config.join_timeout"), "{err}");

        let mut zero_request = valid_config();
        zero_request.server_config.request_timeout = Some(Duration::ZERO);
        let err = validate(&zero_request, &stated).unwrap_err().to_string();
        assert!(err.contains("server_config.request_timeout"), "{err}");

        let mut zero_probe = valid_config();
        zero_probe.media_config.probe_timeout = Duration::ZERO;
        let err = validate(&zero_probe, &stated).unwrap_err().to_string();
        assert!(err.contains("media_config.probe_timeout"), "{err}");

        let mut connect_gt_total = valid_config();
        connect_gt_total.media_config.timeout = Duration::from_secs(5);
        connect_gt_total.media_config.connect_timeout = Duration::from_secs(10);
        let err = validate(&connect_gt_total, &stated)
            .unwrap_err()
            .to_string();
        assert!(err.contains("media_config.connect_timeout"), "{err}");
    }
}
