//! The configuration sections every process of a deployment reads, one type each.
//!
//! Each type is the section of the deployment file named after it (`kv_cache_config` is
//! [`KvCacheConfig`]): the daemon parses the file into it, and the same type travels to the
//! frontend and the engine processes. Every type refuses a field it does not know, so a key no
//! section knows fails the parse instead of being ignored.

pub mod block;
mod device;
mod engine;
mod media;
mod serving;
pub mod values;
pub mod worker_group;

pub use block::{
    BlockConfig, BlockConfigError, BlockDistribution, BlockWeights, HeadProjection,
    SequenceParallel,
};
pub use device::{
    CompileConfig, CudaGraphConfig, DEFAULT_BESIDE_ROWS, DEFAULT_COMPARE_TIMEOUT,
    DEFAULT_COMPARE_TOLERANCE, DEFAULT_COPY_BUDGET, DEFAULT_HOST_QUEUE_DEPTH, DEFAULT_JOIN_TIMEOUT,
    DEFAULT_QUEUE_DEPTH, DEFAULT_REPORT_PERIOD, DEFAULT_WATCHDOG_TIMEOUT, DeviceConfig, DeviceKind,
    GraphOptions, Kernels, MoeConfig, Package, PeakMemory, RankDevice, WorkerConfig, positive,
};
pub use engine::{
    BuildPart, DEFAULT_MAX_BATCH, DEFAULT_MAX_NUM_BATCHED_TOKENS, DEFAULT_MAX_RUNNING_REQUESTS,
    DEFAULT_PREFETCH_MIN_TOKENS, DEFAULT_SCHEDULE_FUEL, DEFAULT_STARVATION_TIMEOUT, EngineArgs,
    EngineConfig, Layout, ModelConfig, ParallelConfig, SchedulerConfig, SchedulerOptions, Sockets,
    Tuning, World, fraction_effect, worker_groups_effect,
};
pub use media::{
    ChatConfig, ChatTemplateContentFormat, ChatTemplateSource, ConditionMedia,
    DEFAULT_FIRST_TEXT_CAPACITY, DEFAULT_LATENT_PAGE_BYTES, DEFAULT_TEXT_CAPACITY_STEP,
    MediaConfig, MediaDefaults, MediaSources, ReasoningParser, VideoConfig,
};
pub use serving::{
    DEFAULT_BLOCK_SIZE, DEFAULT_BOUNDARY_INTERVAL, DEFAULT_HOST_RATIO, DEFAULT_LEASE,
    DEFAULT_LOAD_FORMAT, DEFAULT_MAX_MIGRATIONS, DEFAULT_PREFETCH_TIMEOUT_BASE,
    DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN, DEFAULT_REPLAY_BATCHES, DEFAULT_SPAN_WINDOW,
    DEFAULT_STATE_INTERVAL, KvCacheConfig, KvEventsConfig, LoadConfig, LoggingConfig,
    MigrationConfig, ProfilingConfig, REQUEST_BODY_BYTES, REQUEST_HEAD_BYTES, REQUEST_ID_BYTES,
    RETRY_AFTER, RejectionSampleMethod, STATS_LOG_INTERVAL, STREAM_KEEP_ALIVE, ServerConfig,
    SpeculativeConfig, VIDEO_JOBS, VideoJobs, chunked_body_bytes, dialable, request_buffer_bytes,
    switched_off, video_body_bytes,
};
/// The precision policy a deployment states (`quantization`), which a model package reads too.
pub use evoserve::options::{PrecisionMode, Quantization, WeightFormat};
pub use worker_group::{
    DEFAULT_BLOCK, WorkerGroupConfig, WorkerGroupId, WorkerGroupRole, WorkerRank,
};
