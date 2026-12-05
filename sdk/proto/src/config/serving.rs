//! Server, loader, KV cache, scheduler, speculative, logging, profiling, KV events, and migration sections.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::media::MediaConfig;
use super::values::{self, nonzero};
use crate::request::PrefixCacheDtype;

/// The largest request head the HTTP server reads when the deployment states none
/// (`server_config.max_request_head`), in bytes: a head of the API's routes is a few hundred
/// bytes, and 64 KiB bounds what one connection buffers before its head parses, as the default
/// head limits of common HTTP servers do.
pub const REQUEST_HEAD_BYTES: usize = 64 << 10;

/// The largest request body the HTTP server reads when the deployment states none
/// (`server_config.max_request_body`), in bytes: room for a chat request that carries its
/// images inline as base64 data URIs.
pub const REQUEST_BODY_BYTES: usize = 64 << 20;

/// The largest body a video submission (`POST /v1/videos`, `POST /v1/videos/sync`) may carry, in
/// bytes: `max_request_body`, which holds the request's own fields, plus the base64 encoding (four
/// bytes per three) of the `media.max_request_bytes` of media a request may carry in `data:`
/// URIs; `max_request_body` alone when the media table states no request total. A
/// `max_request_body` of 0 bounds no body, of any route.
///
/// Every layer that bounds a request's bytes derives its limit from this one route policy: the
/// engine's HTTP framing refuses a body past its route's limit, and the daemon's unread buffer
/// holds the largest request any route takes ([`request_buffer_bytes`]).
pub fn video_body_bytes(max_request_body: usize, media: &MediaConfig) -> usize {
    if max_request_body == 0 {
        return 0;
    }
    let encoded = media.max_request_bytes.map_or(0, |total| {
        usize::try_from(total.div_ceil(3).saturating_mul(4)).unwrap_or(usize::MAX)
    });
    max_request_body.saturating_add(encoded)
}

/// The most bytes a chunked body of at most `body` decoded bytes spans on the wire: the body,
/// each chunk's size line and delimiters (bounded at an eighth of the body, which chunks of 64
/// bytes or more stay within), and the last chunk's line. A body of 0 bytes (no cap) spans no
/// bound.
pub fn chunked_body_bytes(body: usize) -> usize {
    if body == 0 {
        return 0;
    }
    body.saturating_add(body / 8).saturating_add(4096)
}

/// The most unread bytes the daemon buffers for one request on a connection: the head, the
/// largest route's body as a chunked body spans it ([`video_body_bytes`],
/// [`chunked_body_bytes`]) and a trailer section as large as a head. The engine's HTTP framing
/// enforces each route's own limit within it; 0 (no body cap) buffers without bound.
pub fn request_buffer_bytes(server: &ServerConfig, media: &MediaConfig) -> usize {
    let body = chunked_body_bytes(video_body_bytes(server.max_request_body, media));
    if body == 0 {
        return 0;
    }
    body.saturating_add(server.max_request_head.saturating_mul(2))
}

/// How long a server-sent-events response waits for its next event before a comment keeps its
/// connection alive, when the deployment states none (`server_config.stream_keep_alive`): below
/// the idle timeout of common proxies and load balancers (60 s), so a stream that waits through
/// a long prefill is not cut by one.
pub const STREAM_KEEP_ALIVE: Duration = Duration::from_secs(15);

/// The longest client `X-Request-Id` the server takes as a request's ID when the deployment
/// states none (`server_config.max_request_id`), in bytes: a generated ID is 32 characters and
/// correlation IDs are short, and the bound caps the client data that enters the logs and the
/// echoed header.
pub const REQUEST_ID_BYTES: usize = 128;

/// The `Retry-After` a request shed by the concurrency limit is responded to with when the
/// deployment states none (`server_config.retry_after`): a permit frees as soon as one response
/// ends, so the header's resolution, one second.
pub const RETRY_AFTER: Duration = Duration::from_secs(1);

/// The records the leader daemon keeps of background requests, video jobs
/// (`server_config.video_jobs`), when the deployment states none: as many records as a client
/// lists at once, the retained videos of a few dozen five-second jobs, and an hour to download
/// each.
pub const VIDEO_JOBS: VideoJobs = VideoJobs {
    max_jobs: 1024,
    max_retained_bytes: 1 << 30,
    retention: Duration::from_secs(3600),
};

/// The bounds of the records the leader daemon keeps of background requests (video jobs): each
/// record lives from its creation until it is cancelled or, once its job finished, until its
/// retention ends; the daemon holds a finished job's media in memory with its record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VideoJobs {
    /// Records kept at once, of running and finished jobs alike; a creation beyond them is
    /// refused with 429 (`job_capacity_exceeded`) until a record is cancelled or expires.
    pub max_jobs: usize,
    /// Bytes of media the records of completed jobs keep, together; a job whose media does not
    /// fit beside theirs fails with 507 (`artifact_capacity_exceeded`).
    #[serde(with = "values::byte_count")]
    pub max_retained_bytes: usize,
    /// How long a finished job's record and media are kept after it finished.
    #[serde(with = "values::duration")]
    pub retention: Duration,
}

impl Default for VideoJobs {
    fn default() -> Self {
        VIDEO_JOBS
    }
}

/// How the HTTP server responds (`server_config`); where it listens is the daemon's
/// `admin_config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Bearer token every route but `/health` and `/metrics` requires; a
    /// stated key is not empty. Never printed.
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Time until a response head is sent, responded with 504 when it
    /// expires; streamed bodies are not bounded.
    #[serde(with = "values::optional_duration")]
    pub request_timeout: Option<Duration>,
    /// In-flight chat and synchronous video requests above
    /// which requests are shed with 503.
    pub max_concurrent_requests: Option<NonZeroU64>,
    /// Longest drain of in-flight requests at shutdown; zero stops at once.
    #[serde(with = "values::duration")]
    pub shutdown_timeout: Duration,
    /// Add an `X-Request-Id` header to every HTTP response with the ID the
    /// request ran under: the client's `X-Request-Id` that `max_request_id`
    /// admits, else one the server generates, which the request then runs
    /// under (and is named by, in place of an ID its body states).
    pub request_id_headers: bool,
    /// Largest request head (request line and headers), and largest trailer
    /// section of a chunked request body; a larger head is responded to with 431.
    #[serde(with = "values::byte_count")]
    pub max_request_head: usize,
    /// Largest request body of every route but the video submissions, which
    /// take what `media_config.max_request_bytes` of base64 media needs on top
    /// of it ([`video_body_bytes`]); a larger body is responded to with 413.
    #[serde(with = "values::byte_count")]
    pub max_request_body: usize,
    /// Time a server-sent-events response waits for its next event, once its
    /// head is sent, before a comment keeps the connection alive; zero sends
    /// none.
    #[serde(with = "values::duration")]
    pub stream_keep_alive: Duration,
    /// Longest client `X-Request-Id` taken as the request's ID; a longer one
    /// is replaced by a generated ID.
    #[serde(with = "values::byte_count")]
    pub max_request_id: usize,
    /// `Retry-After` of a request the concurrency limit sheds, in whole
    /// seconds.
    #[serde(with = "values::duration")]
    pub retry_after: Duration,
    /// The records of background requests the leader daemon keeps.
    pub video_jobs: VideoJobs,
    /// The addresses a package may dial over a `Connection`, each `<host>:<port>` or
    /// `unix:<path>`, as a Kubernetes NetworkPolicy's egress rules admit destinations: the daemon
    /// refuses a dial of any other address. Empty, no package dials.
    pub egress: Vec<String>,
}

/// Whether `address` names a destination a dial can reach: `<host>:<port>` with a non-empty host
/// that names no scheme or path and a port from 1 to 65535, or `unix:<path>` with an absolute
/// path.
pub fn dialable(address: &str) -> bool {
    if let Some(path) = address.strip_prefix("unix:") {
        return path.starts_with('/');
    }
    address.rsplit_once(':').is_some_and(|(host, port)| {
        !host.is_empty() && !host.contains('/') && port.parse::<u16>().is_ok_and(|p| p > 0)
    })
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            request_timeout: None,
            max_concurrent_requests: None,
            shutdown_timeout: Duration::from_secs(30),
            request_id_headers: false,
            max_request_head: REQUEST_HEAD_BYTES,
            max_request_body: REQUEST_BODY_BYTES,
            stream_keep_alive: STREAM_KEEP_ALIVE,
            max_request_id: REQUEST_ID_BYTES,
            retry_after: RETRY_AFTER,
            video_jobs: VIDEO_JOBS,
            egress: Vec::new(),
        }
    }
}

/// Default weight load format (`safetensors`).
pub const DEFAULT_LOAD_FORMAT: &str = "safetensors";

fn default_load_format() -> String {
    DEFAULT_LOAD_FORMAT.to_owned()
}

/// Checkpoint loading (`load_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoadConfig {
    /// Weight loader format selecting the `load/<format>/<dtype>` kernel (`"safetensors"`,
    /// `"dummy"`, etc.).
    #[serde(default = "default_load_format")]
    pub format: String,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self {
            format: default_load_format(),
        }
    }
}

/// Tokens per KV page when a deployment states no `kv_cache_config.block_size`: the largest page
/// the paged-attention packages read, which keeps a request's page table narrowest. A block of the
/// buffer pool's KV classes is one page.
pub const DEFAULT_BLOCK_SIZE: u32 = 64;

/// The host KV cache's tokens per device KV cache token when a deployment states neither
/// `kv_cache_config.host_ratio` nor `host_gib`: a ratio, SGLang's `--hicache-ratio` default, so
/// a prefix the device cache evicted is found on the host for as long again as the device held
/// it.
pub const DEFAULT_HOST_RATIO: f64 = 2.0;

/// Default share of the dual-arena device KV cache reserved for mutable state (active tail
/// blocks, live recurrent states, and uncommitted trial blocks) when `write_protection = "always"`.
pub const DEFAULT_MUTABLE_FRACTION: f64 = 0.15;

/// Default periodic recurrent-state checkpoint interval in positions
/// (`kv_cache_config.checkpoint_interval`), matching [`DEFAULT_BLOCK_SIZE`].
pub const DEFAULT_CHECKPOINT_INTERVAL: NonZeroU32 = nonzero(64);

/// Hardware write-protection mode for the device KV cache (`kv_cache_config.write_protection`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteProtection {
    /// Continuous hardware read-only protection via dual `[ImmutableArena | GuardHole | MutableArena]`
    /// mapping, `TableRing`, and stream-ordered batched SM `Publisher` (default).
    #[default]
    Always,
    /// Steady-state single RW arena (zero publish copies, zero split); on entering `Trial`,
    /// evacuates active tail blocks and live recurrent pages to `Spare`, drains the compute stream
    /// once, protects the main arena `ReadOnly`, and restores `ReadWrite` on commit or rollback.
    Trial,
    /// Disables KV and table dual-mapping while retaining RO weights, host-RAM `WriteAheadLog`
    /// zero-copy hard-fault restart, and `Sanitizer`.
    Off,
}

impl WriteProtection {
    /// Canonical lowercase configuration spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::Trial => "trial",
            Self::Off => "off",
        }
    }
}

impl std::fmt::Display for WriteProtection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The KV cache (`kv_cache_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct KvCacheConfig {
    /// The bytes of each rank's device arena, which every context's pages lie in and the
    /// deployment's allocator places them in (`hlse::allocator`); the device memory left once
    /// the weights, the kernels' workspaces and the graphs are in place when unset. The arena is
    /// mapped when an epoch opens, so a change of it is an epoch's.
    #[reload(epoch)]
    pub arena_bytes: Option<NonZeroU64>,
    /// Tokens per page of the cache group with the widest token rows, a
    /// power of two the attention kernels read; [`DEFAULT_BLOCK_SIZE`] when
    /// unset ([`KvCacheConfig::block_tokens`]).
    #[reload(epoch)]
    pub block_size: Option<NonZeroU32>,
    /// Element type (`float16`, `bfloat16`, `float32` or `float8_e4m3fn`);
    /// each layer's compute type when unset.
    #[reload(epoch)]
    pub dtype: Option<PrefixCacheDtype>,
    /// The element type of the contexts of one kind, in place of `dtype` for them (vLLM's
    /// `--kv-cache-dtype-skip-layers`): a model's sliding-window layers kept in BF16 beside
    /// global layers in E4M3, say. A kind stated nowhere here takes `dtype`. The kinds are
    /// facts of the model's declarations ([`ContextKind`]), so a deployment states them without
    /// knowing its model's context names. Empty unless stated; the arena is laid out by it, so a
    /// change of it is an epoch's.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    #[reload(epoch)]
    pub dtypes: BTreeMap<ContextKind, PrefixCacheDtype>,
    /// Reuse and retain cached prompt prefixes across requests. Switched off, the schedulers
    /// neither read nor write cached prefixes from their next step on, and the cached pages
    /// leave by eviction; switched on, a new epoch builds what an epoch that caches prefixes
    /// lays out beside the device cache (the host tier's region) ([`switched_off`]).
    #[reload(by = switched_off)]
    pub prefix_caching: bool,
    /// Offload full prompt pages to the host KV cache of each host's Storage
    /// Server and load them back on a later prefix match the device cache
    /// no longer holds: every published page of a full-attention group, and
    /// a sliding-window group's window before each aligned boundary.
    /// Applies with `prefix_caching`. Switched off, the schedulers offload no page from their
    /// next step on; switched on, a new epoch opens the host region ([`switched_off`]).
    #[reload(by = switched_off)]
    pub host_tier: bool,
    /// The host KV cache's token count over the device KV cache's, the
    /// same on every rank of an epoch (as SGLang's `--hicache-ratio`); the
    /// epoch's session lowers the host regions together to a quarter of the host
    /// memory available when it opens beside the graphs its warm-up captures, so a
    /// target epoch of another layout's regions fit beside them within half of it.
    /// [`DEFAULT_HOST_RATIO`] unless stated. The host region is created at its size when an epoch of the deployment first
    /// opens it, under a name its size is no part of, and each later epoch's open keeps its
    /// numbering, so a change of it is an epoch's.
    #[reload(epoch)]
    pub host_ratio: f64,
    /// The deployment's host KV cache on each host, in GiB, over the ranks
    /// there, in place of `host_ratio` (as SGLang's `--hicache-size`); sized as `host_ratio`
    /// is, so a change of it is an epoch's.
    #[reload(epoch)]
    pub host_gib: Option<NonZeroU64>,
    /// Keep every page of the host KV cache in Mooncake, the KV storage,
    /// through the Mooncake connector of each host's Storage Server, and
    /// prefetch long hits back. Applies with `host_tier`; none when unset.
    #[reload(epoch)]
    pub mooncake: Option<storage::connector::Settings>,
    /// The pages of the largest block size between the aligned boundaries
    /// a long prompt offloads its sliding windows before
    /// ([`DEFAULT_BOUNDARY_INTERVAL`] unless stated).
    #[reload(step)]
    pub boundary_interval: NonZeroU32,
    /// The time a copy of cached blocks the scheduler asks for may take
    /// whatever its size, before it gives the copy up and the request
    /// computes those tokens instead (as SGLang's `prefetch_timeout_base`):
    /// a prefetch from the remote store, a copy between the
    /// host and the device, and a stored trajectory's restore
    /// ([`DEFAULT_PREFETCH_TIMEOUT_BASE`] unless stated).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub prefetch_timeout_base: Duration,
    /// The time such a copy may take beyond `prefetch_timeout_base` for
    /// every 1024 tokens it moves (as SGLang's
    /// `prefetch_timeout_per_ki_token`)
    /// ([`DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN`] unless stated).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub prefetch_timeout_per_ki_token: Duration,
    /// How long a prefill replica keeps the KV of a request it transferred for the decode
    /// replica to import, at most: the decode replica's import returns it earlier
    /// ([`DEFAULT_LEASE`] unless stated).
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub lease: Duration,
    /// Hardware write-protection mode for the device KV cache (`"always"`, `"trial"`, or `"off"`).
    /// Changes the device arena mapping structure, so a change takes effect on a new epoch.
    /// Omitted from serialized JSON when equal to the default (`"always"`) so rolling back to an
    /// earlier engine binary sees no unknown field.
    #[serde(skip_serializing_if = "is_default_write_protection")]
    #[reload(epoch)]
    pub write_protection: WriteProtection,
    /// Share of the device KV cache physical segments allocated to `MutableArena` when
    /// `write_protection = "always"` ([`DEFAULT_MUTABLE_FRACTION`] unless stated). Must be finite
    /// and strictly inside `(0.0, 1.0)`. Omitted when equal to the default for rollback
    /// compatibility.
    #[serde(skip_serializing_if = "is_default_mutable_fraction")]
    #[reload(epoch)]
    pub mutable_fraction: f64,
    /// Periodic recurrent-state checkpoint interval in positions
    /// ([`DEFAULT_CHECKPOINT_INTERVAL`] unless stated). Omitted when equal to the default for
    /// rollback compatibility.
    #[serde(skip_serializing_if = "is_default_checkpoint_interval")]
    #[reload(step)]
    pub checkpoint_interval: NonZeroU32,
}

fn is_default_write_protection(mode: &WriteProtection) -> bool {
    *mode == WriteProtection::Always
}

fn is_default_mutable_fraction(fraction: &f64) -> bool {
    fraction.to_bits() == DEFAULT_MUTABLE_FRACTION.to_bits()
}

fn is_default_checkpoint_interval(interval: &NonZeroU32) -> bool {
    *interval == DEFAULT_CHECKPOINT_INTERVAL
}

/// How a switch of a capability the epoch lays out storage for takes effect: switched off at the
/// schedulers' next step, which stop using it; switched on, or stated by a start, by a new epoch,
/// which lays the storage out.
pub fn switched_off(previous: Option<&bool>, next: &bool) -> crate::reload::Effect {
    match previous {
        Some(true) if !*next => crate::reload::Effect::Step,
        Some(previous) if previous == next => crate::reload::Effect::Step,
        _ => crate::reload::Effect::Epoch,
    }
}

/// How long a prefill replica keeps a handoff's KV for its import when the deployment states no
/// `kv_cache_config.lease`: thirty seconds, beyond the time a decode replica takes to admit a
/// request whose prompt another replica computed.
pub const DEFAULT_LEASE: Duration = Duration::from_secs(30);

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            arena_bytes: None,
            block_size: None,
            dtype: None,
            dtypes: BTreeMap::new(),
            prefix_caching: true,
            host_tier: true,
            host_ratio: DEFAULT_HOST_RATIO,
            host_gib: None,
            mooncake: None,
            boundary_interval: DEFAULT_BOUNDARY_INTERVAL,
            prefetch_timeout_base: DEFAULT_PREFETCH_TIMEOUT_BASE,
            prefetch_timeout_per_ki_token: DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN,
            lease: DEFAULT_LEASE,
            write_protection: WriteProtection::Always,
            mutable_fraction: DEFAULT_MUTABLE_FRACTION,
            checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
        }
    }
}

impl KvCacheConfig {
    /// The tokens one KV page holds: the stated `block_size`, or [`DEFAULT_BLOCK_SIZE`].
    pub fn block_tokens(&self) -> u32 {
        self.block_size.map_or(DEFAULT_BLOCK_SIZE, NonZeroU32::get)
    }

    /// The element type stated for the contexts of `kind`: its entry in `dtypes`, else `dtype`;
    /// `None` when neither states one, and the model's compute type stores them.
    pub fn dtype_of(&self, kind: ContextKind) -> Option<PrefixCacheDtype> {
        self.dtypes.get(&kind).copied().or(self.dtype)
    }
}

/// What an appended context of a model's keeps, as its declaration states it
/// (`hlse::context::Context`), by which a deployment states a cache element type for every
/// context of a kind (`kv_cache_config.dtypes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextKind {
    /// A context that keeps every position of the request: a full-attention layer's keys and
    /// values.
    FullAttention,
    /// A context that keeps the last positions of a window only (`Context::window`): a
    /// sliding-window layer's keys and values.
    SlidingWindow,
    /// The model's draft cache (`Context::draft`), which only its drafter writes, whatever its
    /// window.
    Draft,
}

impl ContextKind {
    /// The kind's name, as a deployment states it under `kv_cache_config.dtypes`.
    pub fn name(self) -> &'static str {
        match self {
            Self::FullAttention => "full_attention",
            Self::SlidingWindow => "sliding_window",
            Self::Draft => "draft",
        }
    }
}

/// The pages of the largest block size between two aligned boundaries a long prompt offloads its
/// sliding windows before, when the deployment states none (`kv_cache_config.boundary_interval`):
/// 64, a policy between the windows a long prompt stores to the host (one per interval) and the
/// part of an offloaded prompt a continuation of it reuses (whole intervals).
pub const DEFAULT_BOUNDARY_INTERVAL: NonZeroU32 = nonzero(64);

/// The time a copy may take whatever its size, when the deployment states none
/// (`kv_cache_config.prefetch_timeout_base`): one second, SGLang's default.
pub const DEFAULT_PREFETCH_TIMEOUT_BASE: Duration = Duration::from_secs(1);

/// The time a copy may take for every 1024 tokens it moves, when the deployment states none
/// (`kv_cache_config.prefetch_timeout_per_ki_token`): a quarter second, SGLang's default.
pub const DEFAULT_PREFETCH_TIMEOUT_PER_KI_TOKEN: Duration = Duration::from_millis(250);

/// Speculative decoding with the model's drafter (`speculative_config`).
///
/// A deployment that speculates verifies each running request's draft
/// tokens, which the model's drafter proposes from its draft cache, in one
/// forward. A request whose draft cache is missing, such as one an epoch
/// change moved, verifies none while its draft cache is refilled with the
/// idle prefill budget of the steps, when the refill policy finds it worth
/// its cost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct SpeculativeConfig {
    /// The most draft tokens one verification carries per request; zero
    /// does not speculate. A change is a kernel generation, whose graphs the
    /// serving engines capture in the background: the verification buckets
    /// hold the drafts, the generation loads or releases the drafter's
    /// weights beside the serving ones, and a model that keeps a recurrent
    /// state lays it out for the drafts beside the serving one. The draft
    /// cache is laid out whatever the drafts.
    #[reload(generation)]
    pub num_draft_tokens: u32,
    /// How a verification decides which drafts stand (vLLM's
    /// `rejection_sample_method`). The model reads the rule when it opens
    /// (its acceptance rates, [`SpeculativeConfig::synthetic_conditional_rates`]),
    /// so a change is a kernel generation whose model opens with the new
    /// rule and whose graphs are captured for it.
    #[reload(generation)]
    pub rejection_sample_method: RejectionSampleMethod,
    /// How the drafter chooses each draft (vLLM's `draft_sample_method`): its argmax, or a draw
    /// from its own distribution, which the verification then reads. The model reads it when it
    /// opens, as the rule: a change is a kernel generation. Omitted when greedy (the default) so
    /// handoffs and launches that do not use sampled drafts remain readable by earlier builds.
    #[serde(skip_serializing_if = "DraftSampleMethod::is_default")]
    #[reload(generation)]
    pub draft_sample_method: DraftSampleMethod,
    /// The mean tokens a verification commits under synthetic rejection
    /// sampling, in `[1, num_draft_tokens + 1]` (vLLM's
    /// `synthetic_acceptance_length`): resolved to vLLM's minimum-variance
    /// per-offset acceptance rates ([`SpeculativeConfig::synthetic_conditional_rates`]).
    /// Stated exactly when `rejection_sample_method` is `"synthetic"`. Read
    /// when the model opens, as the method is: a change is a kernel generation.
    #[reload(generation)]
    pub synthetic_acceptance_length: Option<f32>,
    /// The drafter released as a Hugging Face checkpoint of its own (vLLM's
    /// `speculative_config.model`), `<owner>/<name>[@<revision>][/<folder>]`, resolved as the
    /// top-level `model` is: the leader resolves the revision to its commit and reads the
    /// standard Hugging Face cache's snapshot of it. Unset, the model drafts with the drafter
    /// its own checkpoint carries (Qwen3.6's MTP layer, DeepSeek-V4.1's DSpark). The engines
    /// open the drafter's files as the `drafter` component of the model's checkpoint
    /// (`hlse::checkpoint::DRAFTER`). In an engine configuration the leader resolved, the
    /// reference is unset and `model_dir` names the snapshot. A change loads the model again
    /// beside the serving weights with the other drafter's: a kernel generation, as a change of
    /// the drafts is.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(generation)]
    pub model: Option<String>,
    /// The drafter as a local checkpoint directory, read in place, instead of a repository
    /// (`model`); stating both is refused ([`SpeculativeConfig::check`]). The directory the
    /// engines open the drafter from once the leader resolved the configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[reload(generation)]
    pub model_dir: Option<PathBuf>,
}

/// How a verification decides which of a request's drafts stand
/// (`speculative_config.rejection_sample_method`, vLLM 0.34.0's names).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionSampleMethod {
    /// A draft stands when the token the target samples at its position is the draft itself:
    /// the rejection rule of a drafter that proposes its argmax, which keeps the target's
    /// distribution.
    #[default]
    Standard,
    /// The draft at offset `i` stands when every earlier one stood and the request's acceptance
    /// draw at its position is below the offset's conditional rate, whatever the tokens: a
    /// verification commits as many tokens on average as `synthetic_acceptance_length` states,
    /// the measurement setting of vLLM's `"synthetic"` method. The committed tokens are the
    /// drafts that stand and the target's token after them, as under the standard rule.
    Synthetic,
    /// Block verification (Sun et al., 2024): a chain's drafts are judged together, keeping the
    /// longest prefix a draw admits under the block's joint acceptance, and the token after them
    /// is drawn from the block's residual. It reads the target's distribution at every position
    /// and the drafter's at every parent (one-hot for a drafter that proposes its argmax), keeps
    /// the target's distribution, and keeps at least as many drafts in expectation as the
    /// standard rule over sampled drafts (vLLM's `"block"`).
    Block,
}

/// How a drafter chooses each draft (`speculative_config.draft_sample_method`, vLLM's names).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftSampleMethod {
    /// Its most likely token at every depth.
    #[default]
    Greedy,
    /// A draw from its own distribution at every depth, under the request's temperature, which
    /// the verification reads: under the standard rule a draft then stands by speculative
    /// sampling, `min(1, p(x) / q(x))`, and the token after the drafts that stand is drawn from
    /// `max(p - q, 0)` normalized.
    Probabilistic,
}

impl DraftSampleMethod {
    /// Whether this is the default (`Greedy`), omitted during serialization for wire compatibility
    /// with earlier daemons whose `SpeculativeConfig` rejects unknown fields.
    pub fn is_default(&self) -> bool {
        *self == Self::Greedy
    }
}

impl SpeculativeConfig {
    /// Checks the options against each other: the drafter's checkpoint is stated once, as a
    /// repository or a directory; and, as vLLM 0.34.0's `SpeculativeConfig` checks the rejection
    /// sampling options against the drafts, the synthetic method states its acceptance length,
    /// in `[1, num_draft_tokens + 1]`, and the standard method states none.
    ///
    /// # Errors
    ///
    /// A message naming the broken rule.
    pub fn check(&self) -> Result<(), String> {
        // The drafter's checkpoint is stated once, as the top-level model's is.
        if self.model.is_some() && self.model_dir.is_some() {
            return Err(
                "`speculative_config.model` and `speculative_config.model_dir` both state one \
                 drafter checkpoint: state one of them"
                    .to_owned(),
            );
        }

        let drafts = self.num_draft_tokens;
        match (
            self.rejection_sample_method,
            self.synthetic_acceptance_length,
        ) {
            (RejectionSampleMethod::Synthetic, None) => Err(
                "`speculative_config.rejection_sample_method = \"synthetic\"` requires \
                 `speculative_config.synthetic_acceptance_length`"
                    .to_owned(),
            ),
            (RejectionSampleMethod::Synthetic, Some(length)) => {
                // A NaN length fails both comparisons and is refused with the range.
                let ceiling = f64::from(drafts) + 1.0;
                if (1.0..=ceiling).contains(&f64::from(length)) {
                    Ok(())
                } else {
                    Err(format!(
                        "`speculative_config.synthetic_acceptance_length` must be in \
                         [1, {ceiling}] (`num_draft_tokens + 1`), got {length}"
                    ))
                }
            }
            (RejectionSampleMethod::Standard | RejectionSampleMethod::Block, Some(_)) => Err(
                "`speculative_config.synthetic_acceptance_length` is only valid with \
                 `speculative_config.rejection_sample_method = \"synthetic\"`"
                    .to_owned(),
            ),
            (RejectionSampleMethod::Standard | RejectionSampleMethod::Block, None) => Ok(()),
        }
    }

    /// The directory of the drafter released as a checkpoint of its own, as an engine
    /// configuration the leader resolved names it (`model_dir`); `None` for a model that drafts
    /// with the drafter its own checkpoint carries.
    pub fn drafter(&self) -> Option<&Path> {
        self.model_dir.as_deref()
    }

    /// The drafter's checkpoint as this configuration names it: the directory (`model_dir`), or
    /// the repository (`model`) a configuration the leader has not resolved states; `None` for a
    /// model that drafts with the drafter its own checkpoint carries. What a kernel generation's
    /// graph options carry (`GraphOptions::drafter`), which the leader's targets state resolved.
    pub fn drafter_source(&self) -> Option<String> {
        match (&self.model_dir, &self.model) {
            (Some(directory), _) => Some(directory.to_string_lossy().into_owned()),
            (None, model) => model.clone(),
        }
    }

    /// States `directory`, where the leader resolved the stated drafter checkpoint (`model` or
    /// `model_dir`) to, as the directory the engines open, in place of the stated reference.
    pub fn resolve_drafter(&mut self, directory: PathBuf) {
        self.model = None;
        self.model_dir = Some(directory);
    }

    /// The conditional acceptance rate of each draft offset, `num_draft_tokens` of them, under
    /// synthetic rejection sampling; empty under the standard method.
    ///
    /// The length resolves to vLLM's minimum-variance unconditional rates
    /// (`SpeculativeConfig._acceptance_length_to_rates`): with `a = length − 1` drafts expected
    /// to stand, the first `⌊a⌋` offsets stand always, the next with probability `a − ⌊a⌋`, the
    /// rest never. Offset `i`'s conditional rate is its unconditional rate over the one before it
    /// (`unconditional_to_conditional_rates`, zero after an offset that never stands), the
    /// probability a verification's rule tests once every earlier draft stood. A configuration
    /// [`SpeculativeConfig::check`] refuses resolves as the standard method.
    pub fn synthetic_conditional_rates(&self) -> Vec<f32> {
        let (RejectionSampleMethod::Synthetic, Some(length)) = (
            self.rejection_sample_method,
            self.synthetic_acceptance_length,
        ) else {
            return Vec::new();
        };

        // The unconditional rates, in f64 as vLLM's Python floats, of the drafts to stand.
        let drafts = self.num_draft_tokens as usize;
        let standing = f64::from(length) - 1.0;
        let whole = standing.floor().max(0.0) as usize;
        let unconditional: Vec<f64> = (0..drafts)
            .map(|offset| match offset.cmp(&whole) {
                std::cmp::Ordering::Less => 1.0,
                std::cmp::Ordering::Equal => standing - whole as f64,
                std::cmp::Ordering::Greater => 0.0,
            })
            .collect();

        let mut before = 1.0;
        unconditional
            .iter()
            .map(|&rate| {
                let conditional = if before > 0.0 { rate / before } else { 0.0 };
                before = rate;
                conditional as f32
            })
            .collect()
    }
}

/// What the server logs about its serving (`logging_config`). A process's
/// log levels are options of the binary that runs it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingConfig {
    /// Log a summary line for each completed request.
    pub log_requests: bool,
    /// Log engine statistics periodically.
    pub log_stats: bool,
    /// Interval of the statistics log line: the throughput it states is
    /// averaged over it.
    #[serde(with = "values::duration")]
    pub stats_interval: Duration,
}

/// The interval of the statistics log line when the deployment states none
/// (`logging_config.stats_interval`): an operator's reading cadence, long
/// enough that each line averages many scheduler reports.
pub const STATS_LOG_INTERVAL: Duration = Duration::from_secs(10);

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            log_requests: false,
            log_stats: true,
            stats_interval: STATS_LOG_INTERVAL,
        }
    }
}

/// What the engine's host ranges and the request timelines show (`profiling_config`,
/// `docs/admin.md`, Observation). What a deployment measures of its own calls, kernels and
/// functions is its probes', which its package registers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct ProfilingConfig {
    /// Whether the engine's NVTX ranges (the `hlse.worker` domain and the scheduler's and
    /// control thread's ranges) are emitted, for a profiler that records them, such as Nsight
    /// Systems. They are host ranges no graph captures: every main process switches them with
    /// its engine's next step values ([`Tuning`](crate::config::Tuning)).
    #[reload(step)]
    pub nvtx_ranges: bool,
    /// The directory each main process writes CUPTI's record of every kernel its ranks run to,
    /// while set: `kernel-records-<pid>.jsonl`, started anew each time the value is set
    /// (`engine::profiling::kernel_records`). A graph launch's kernels are recorded one by one,
    /// so while set every graph executable is instantiated again for node records and each
    /// kernel pays its timestamps; unset, the executables are instantiated again for whole-graph
    /// records. Every main process switches it with its engine's next step values.
    #[reload(step)]
    pub kernel_records: Option<PathBuf>,
    /// How far back a read of the `span` events reaches: the spans that ended longer ago are not
    /// read, whatever the processes' rings still hold. Read by the leader at each query.
    #[serde(with = "values::duration")]
    #[reload(step)]
    pub span_window: Duration,
    /// Whether each main process that serves on devices subscribes to CUPTI at its start for the
    /// counters it reports beside its batches: the driver calls that made its threads wait for
    /// the device and its streams' device time (`engine::profiling::counters`). Off, the process
    /// never loads CUPTI, for neither the counters nor NVTX's injection, and serves without
    /// them; `kernel_records` then has nothing to record with and is refused. A process
    /// subscribes only as it starts, so a change starts a new epoch.
    #[reload(epoch)]
    pub counters: bool,
}

/// How far back a read of the `span` events reaches by default: five minutes.
pub const DEFAULT_SPAN_WINDOW: Duration = Duration::from_secs(300);

impl Default for ProfilingConfig {
    fn default() -> Self {
        Self {
            nvtx_ranges: false,
            kernel_records: None,
            span_window: DEFAULT_SPAN_WINDOW,
            counters: true,
        }
    }
}

/// The KV events every scheduler publishes (`kv_events_config`): which pages its cache holds
/// on which medium, in SGLang's ZMQ format (`packages/protocols/kv-events`), for KV-aware
/// routers outside the deployment (`sgl-router`, Mooncake's conductor, Dynamo's SGLang
/// adapter). Each field takes effect at the schedulers' next step: a scheduler that starts
/// publishing states the pages it commits from then on, and one whose endpoint changes
/// publishes at the new one from its next step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, crate::reload::Reload)]
#[serde(default, deny_unknown_fields)]
pub struct KvEventsConfig {
    /// The `tcp://<host>:<port>` endpoint of the schedulers' publishers: the deployment's
    /// scheduler `n` (the schedulers numbered across its replicas in order,
    /// [`EngineArgs::replica`](crate::config::EngineArgs::replica)) publishes at the port plus
    /// `n`, as SGLang's data-parallel rank `n` does. A wildcard host (`*`, or an IPv6 one, `::`)
    /// is bound on the leader's node and subscribers dial it; any other host is a subscriber's
    /// bound socket the publisher dials, which `server_config.egress` lists ([`Self::binds`]), as
    /// SGLang decides. Unset, no scheduler publishes.
    #[reload(step)]
    pub endpoint: Option<String>,
    /// The endpoint each publisher's replay socket binds, offset as `endpoint` is: a subscriber
    /// that missed batches asks it for those from a sequence number on. Unset, there is none.
    #[reload(step)]
    pub replay_endpoint: Option<String>,
    /// The topic every batch is published under; empty unless stated, as SGLang's.
    #[reload(step)]
    pub topic: String,
    /// The batches a publisher keeps for its replay socket ([`DEFAULT_REPLAY_BATCHES`] unless
    /// stated, as SGLang's `buffer_steps`).
    #[reload(step)]
    pub buffer_steps: NonZeroUsize,
}

/// The batches a KV event publisher keeps for replay when the deployment states none
/// (`kv_events_config.buffer_steps`): SGLang's 10000.
pub const DEFAULT_REPLAY_BATCHES: NonZeroUsize = match NonZeroUsize::new(10_000) {
    Some(count) => count,
    None => NonZeroUsize::MIN,
};

impl Default for KvEventsConfig {
    fn default() -> Self {
        Self {
            endpoint: None,
            replay_endpoint: None,
            topic: String::new(),
            buffer_steps: DEFAULT_REPLAY_BATCHES,
        }
    }
}

impl KvEventsConfig {
    /// `endpoint` with its port offset by `ordinal` and `*` bound as every interface: what
    /// scheduler `ordinal` of the deployment binds. `None` for an endpoint that is no
    /// `tcp://<host>:<port>` or whose offset port leaves the port range.
    pub fn offset(endpoint: &str, ordinal: u32) -> Option<String> {
        let address = endpoint.strip_prefix("tcp://")?;
        let (host, port) = address.rsplit_once(':')?;
        let port = port.parse::<u16>().ok()?;
        let port = u16::try_from(u32::from(port).checked_add(ordinal)?).ok()?;
        let host = if host == "*" { "0.0.0.0" } else { host };
        Some(format!("tcp://{host}:{port}"))
    }

    /// Whether a publisher binds `endpoint` (its subscribers dial it) rather than dialing it:
    /// SGLang's and vLLM's rule, a wildcard host (`*`) or an IPv6 one (`::`) binds.
    pub fn binds(endpoint: &str) -> bool {
        endpoint.contains('*') || endpoint.contains("::")
    }

    /// [`Self::offset`] as the `<host>:<port>` a package listens on or dials.
    pub fn address(endpoint: &str, ordinal: u32) -> Option<String> {
        let offset = Self::offset(endpoint, ordinal)?;
        offset.strip_prefix("tcp://").map(str::to_owned)
    }
}

/// The migrations caused by losses a request survives when the deployment states none
/// (`migration_config.max_migrations`): a policy bound, so that a request whose own content
/// fails every engine it reaches fails after a few attempts instead of taking each engine down in
/// turn.
pub const DEFAULT_MAX_MIGRATIONS: u32 = 3;

/// Moving token requests between engines (`migration_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MigrationConfig {
    /// Migrations caused by lost workers, a lost engine process or a failed
    /// epoch on trial that a request survives; it fails on the next.
    /// Migrations of an epoch change or a rollback are not counted.
    pub max_migrations: u32,
}

impl Default for MigrationConfig {
    fn default() -> Self {
        Self {
            max_migrations: DEFAULT_MAX_MIGRATIONS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deployment states a cache element type per context kind by the kind's name, each in
    /// place of `dtype` for the contexts of its kind, every other kind taking `dtype`; a name
    /// that is no kind is refused. A different stated type is a different epoch layout.
    #[test]
    fn a_cache_type_stated_for_a_context_kind_overrides_dtype_for_it_alone() {
        let kv: KvCacheConfig = toml::from_str(
            r#"
            dtype = "float8_e4m3fn"
            [dtypes]
            sliding_window = "bfloat16"
            "#,
        )
        .unwrap();

        assert_eq!(
            kv.dtype_of(ContextKind::SlidingWindow),
            Some(PrefixCacheDtype::BFloat16)
        );
        for kind in [ContextKind::FullAttention, ContextKind::Draft] {
            assert_eq!(kv.dtype_of(kind), Some(PrefixCacheDtype::Float8E4m3Fn));
        }
        assert_eq!(KvCacheConfig::default().dtype_of(ContextKind::Draft), None);

        let unknown = toml::from_str::<KvCacheConfig>("[dtypes]\nlocal = \"bfloat16\"\n");
        assert!(unknown.is_err(), "{unknown:?}");

        let changes = crate::reload::changes(Some(&KvCacheConfig::default()), &kv);
        assert_eq!(
            crate::reload::Effects::of(&changes).heaviest(),
            Some(crate::reload::Effect::Epoch)
        );
    }

    /// A video submission takes `max_request_body` plus the base64 size of the media total, a
    /// deployment without a media total takes `max_request_body`, and the daemon's buffer holds
    /// the video route's chunked body between a head and a trailer section.
    #[test]
    fn the_video_route_takes_the_base64_media_allowance_above_the_request_body() {
        let server = ServerConfig {
            max_request_head: 1 << 10,
            max_request_body: 1 << 20,
            ..ServerConfig::default()
        };
        let media = MediaConfig {
            max_request_bytes: Some(3 << 20),
            ..MediaConfig::default()
        };
        assert_eq!(
            video_body_bytes(server.max_request_body, &media),
            (1 << 20) + (4 << 20)
        );

        let unbounded_media = MediaConfig {
            max_request_bytes: None,
            ..MediaConfig::default()
        };
        assert_eq!(
            video_body_bytes(server.max_request_body, &unbounded_media),
            1 << 20
        );

        let video = (1 << 20) + (4 << 20);
        assert_eq!(
            request_buffer_bytes(&server, &media),
            video + video / 8 + 4096 + (2 << 10)
        );

        // No body cap stays no cap at every layer.
        assert_eq!(video_body_bytes(0, &media), 0);
        let uncapped = ServerConfig {
            max_request_body: 0,
            ..server
        };
        assert_eq!(request_buffer_bytes(&uncapped, &media), 0);
    }

    /// A speculating configuration of `drafts` drafts under `method`, stating `length`.
    fn speculative(
        drafts: u32,
        method: RejectionSampleMethod,
        length: Option<f32>,
    ) -> SpeculativeConfig {
        SpeculativeConfig {
            num_draft_tokens: drafts,
            rejection_sample_method: method,
            synthetic_acceptance_length: length,
            ..SpeculativeConfig::default()
        }
    }

    /// The synthetic length resolves to the conditional rates vLLM 0.34.0's
    /// `unconditional_to_conditional_rates(_acceptance_length_to_rates(length, n))` gives, and
    /// the standard method to none.
    #[test]
    fn a_synthetic_length_resolves_to_vllms_minimum_variance_rates() {
        let synthetic = RejectionSampleMethod::Synthetic;
        for (drafts, length, rates) in [
            (3, 3.25, vec![1.0, 1.0, 0.25]),
            (3, 2.5, vec![1.0, 0.5, 0.0]),
            (3, 4.0, vec![1.0, 1.0, 1.0]),
            (3, 1.0, vec![0.0, 0.0, 0.0]),
            (4, 1.75, vec![0.75, 0.0, 0.0, 0.0]),
            (3, 2.0, vec![1.0, 0.0, 0.0]),
        ] {
            let config = speculative(drafts, synthetic, Some(length));
            assert_eq!(config.check(), Ok(()));
            assert_eq!(
                config.synthetic_conditional_rates(),
                rates,
                "{length} over {drafts}"
            );
        }

        let standard = speculative(3, RejectionSampleMethod::Standard, None);
        assert_eq!(standard.check(), Ok(()));
        assert!(standard.synthetic_conditional_rates().is_empty());
    }

    /// vLLM's rules: the synthetic method states a length within `[1, drafts + 1]`, the standard
    /// method none.
    #[test]
    fn the_rejection_sampling_options_are_checked_as_vllm_checks_them() {
        let synthetic = RejectionSampleMethod::Synthetic;
        for length in [0.5, 4.5, f32::NAN] {
            let refused = speculative(3, synthetic, Some(length)).check();
            assert!(
                refused
                    .as_ref()
                    .is_err_and(|message| message.contains("must be in [1, 4]")),
                "{length}: {refused:?}"
            );
        }
        assert!(
            speculative(3, synthetic, None)
                .check()
                .is_err_and(|message| message.contains("requires"))
        );
        assert!(
            speculative(3, RejectionSampleMethod::Standard, Some(3.25))
                .check()
                .is_err_and(|message| message.contains("only valid"))
        );
    }

    /// The recipe's options, vLLM's spelling: sampled drafts verified by block verification,
    /// which states no synthetic length; a change of either is a kernel generation.
    #[test]
    fn sampled_drafts_under_block_verification_are_a_generation_s_options() {
        let speculative: SpeculativeConfig = toml::from_str(
            r#"
            num_draft_tokens = 8
            draft_sample_method = "probabilistic"
            rejection_sample_method = "block"
            "#,
        )
        .unwrap();
        assert_eq!(
            speculative.draft_sample_method,
            DraftSampleMethod::Probabilistic
        );
        assert_eq!(
            speculative.rejection_sample_method,
            RejectionSampleMethod::Block
        );
        assert_eq!(speculative.check(), Ok(()));
        assert!(speculative.synthetic_conditional_rates().is_empty());
        assert!(
            SpeculativeConfig {
                synthetic_acceptance_length: Some(3.0),
                ..speculative.clone()
            }
            .check()
            .is_err_and(|message| message.contains("only valid"))
        );

        let greedy = SpeculativeConfig {
            draft_sample_method: DraftSampleMethod::Greedy,
            ..speculative.clone()
        };
        let changes = crate::reload::changes(Some(&greedy), &speculative);
        assert_eq!(
            crate::reload::Effects::of(&changes).heaviest(),
            Some(crate::reload::Effect::Generation)
        );
    }

    /// A drafter released as a checkpoint of its own is stated as the top-level model is, by
    /// vLLM's name: a Hugging Face repository at a revision, or a local directory, never both.
    /// Another drafter is a kernel generation, as other drafts are, and a resolution states the
    /// directory the engines open in place of the reference.
    #[test]
    fn a_separate_drafter_is_stated_once_as_a_repository_or_a_directory() {
        let repository: SpeculativeConfig = toml::from_str(
            r#"
            num_draft_tokens = 7
            model = "Amazon-FMR/Ergo-dspark@dd6ea892"
            "#,
        )
        .unwrap();
        assert_eq!(
            repository.model.as_deref(),
            Some("Amazon-FMR/Ergo-dspark@dd6ea892")
        );
        assert_eq!(repository.check(), Ok(()));
        assert_eq!(
            repository.drafter(),
            None,
            "a reference is no directory yet"
        );

        let directory: SpeculativeConfig =
            toml::from_str("model_dir = \"/models/Ergo-dspark\"\n").unwrap();
        assert_eq!(directory.drafter(), Some(Path::new("/models/Ergo-dspark")));
        assert_eq!(directory.check(), Ok(()));

        let both: SpeculativeConfig = toml::from_str(
            "model = \"Amazon-FMR/Ergo-dspark\"\nmodel_dir = \"/models/Ergo-dspark\"\n",
        )
        .unwrap();
        assert!(
            both.check()
                .is_err_and(|message| message.contains("state one of them")),
            "{both:?}"
        );

        for (from, to) in [
            (SpeculativeConfig::default(), repository.clone()),
            (repository.clone(), directory.clone()),
        ] {
            let changes = crate::reload::changes(Some(&from), &to);
            assert_eq!(
                crate::reload::Effects::of(&changes).heaviest(),
                Some(crate::reload::Effect::Generation)
            );
        }

        let mut resolved = repository;
        resolved.resolve_drafter(PathBuf::from("/cache/snapshots/dd6ea892"));
        assert_eq!(resolved.model, None);
        assert_eq!(
            resolved.drafter(),
            Some(Path::new("/cache/snapshots/dd6ea892"))
        );
        assert_eq!(resolved.check(), Ok(()));
    }

    /// Default speculative options omit newly added wire fields so an older daemon with
    /// `deny_unknown_fields` can decode a handoff rollback or engine launch that never uses them.
    #[test]
    fn default_speculative_config_omits_optional_wire_fields() {
        let json = serde_json::to_value(SpeculativeConfig::default()).unwrap();
        let object = json.as_object().unwrap();
        assert!(!object.contains_key("draft_sample_method"), "{json}");
        assert!(!object.contains_key("model"), "{json}");
        assert!(!object.contains_key("model_dir"), "{json}");

        let probabilistic = SpeculativeConfig {
            num_draft_tokens: 8,
            draft_sample_method: DraftSampleMethod::Probabilistic,
            ..SpeculativeConfig::default()
        };
        let encoded = serde_json::to_string(&probabilistic).unwrap();
        assert!(encoded.contains("\"draft_sample_method\":\"probabilistic\""));
        let decoded: SpeculativeConfig = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, probabilistic);
    }
}
