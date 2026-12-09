//! Serializable scheduler, cache, and worker performance snapshots.
//!
//! A scheduler counts into one [`SchedulerStats`] as it works and sends it
//! once a second, starting the next interval's counts from zero, and the
//! daemon's `record_scheduler_stats` publishes it as Prometheus metrics:
//! interval deltas are added to counters, while gauges and lifetime values
//! are set. Each field's documentation says which kind it is when that is not
//! an interval delta. [`ForwardStats`] also travels from workers to the engine
//! in batch results that report it.
//!
//! A snapshot crosses the request interface as its Protobuf message
//! (`request.proto`'s `SchedulerStats`, converted by `wire`).

mod forward;
mod wire;

pub use forward::{BlockingCall, ForwardStats, KernelLaunch, StreamTime};
use serde::{Deserialize, Serialize};

/// Fixed slot indices in a local scheduler's shared-memory [`service::AtomicPage`].
///
/// Counter slots hold monotonic cumulative totals since scheduler creation; gauge slots hold the
/// scheduler's current occupancy. Local daemons map the page and fold live deltas onto their
/// observation store on `/metrics` scrapes without waiting for periodic `Output::Stats` reports
/// and without double-counting when reports fold into historical time buckets.
pub mod live {
    /// Total committed generation tokens (`generation_tokens_total`, monotonic counter).
    pub const GENERATION_TOKENS: usize = 0;
    /// Total committed prompt tokens (`prompt_tokens_total`, monotonic counter).
    pub const PROMPT_TOKENS: usize = 1;
    /// Requests currently running (`num_requests_running`, `hlse_scheduler_running_requests`, gauge).
    pub const NUM_RUNNING_REQS: usize = 2;
    /// Requests currently waiting (`num_requests_waiting`, `hlse_scheduler_waiting_requests`, gauge).
    pub const NUM_WAITING_REQS: usize = 3;
    /// Batches currently in flight (`hlse_scheduler_batches_in_flight`, gauge).
    pub const BATCHES_IN_FLIGHT: usize = 4;
    /// Total scheduler steps executed (`hlse_scheduler_steps_total`, monotonic counter).
    pub const STEPS: usize = 5;
    /// Total prefix-cache hit tokens (`hlse_prefix_cache_hit_tokens_total`, monotonic counter).
    pub const PREFIX_CACHE_HIT_TOKENS: usize = 6;
    /// Total prefix-cache queried tokens (`hlse_prefix_cache_queried_tokens_total`, monotonic counter).
    pub const PREFIX_CACHE_QUERIED_TOKENS: usize = 7;
    /// Total preempted requests (`hlse_scheduler_preempted_requests_total`, monotonic counter).
    pub const PREEMPTED_REQUESTS: usize = 8;
    /// Total speculative verification committed tokens
    /// (`hlse_spec_verify_committed_tokens_total`, monotonic counter).
    pub const SPEC_VERIFY_COMMITTED_TOKENS: usize = 9;
    /// Total speculative verification rows (`hlse_spec_verify_rows_total`, monotonic counter).
    pub const SPEC_VERIFY_ROWS: usize = 10;
    /// Total speculative verification accepted draft tokens
    /// (`hlse_spec_verify_accepted_tokens_total`, monotonic counter).
    pub const SPEC_VERIFY_ACCEPTED_TOKENS: usize = 11;
    /// Total speculative verification proposed draft tokens
    /// (`hlse_spec_verify_draft_tokens_total`, monotonic counter).
    pub const SPEC_VERIFY_DRAFT_TOKENS: usize = 12;
    /// Total number of `AtomicU64` slots in one scheduler's live counter page.
    pub const SLOTS: usize = 13;
}

/// Cache query and hit counters for one reporting interval.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BaseCacheStats {
    /// The number of requests in this update.
    pub requests: u64,
    /// The number of queries in these requests.
    pub queries: u64,
    /// The number of hits in these requests.
    pub hits: u64,
}

/// Prefix-cache counters, where query fields count tokens.
///
/// The engine's scheduler fills `base.queries`, `base.hits` and `host_hits`; it reports the
/// request and preemption counters as zero.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefixCacheStats {
    /// Embedded base cache counters.
    #[serde(flatten)]
    pub base: BaseCacheStats,
    /// The part of `base.hits` loaded from the host KV cache, in tokens.
    pub host_hits: u64,
    /// The number of requests preempted before this stats update.
    pub preempted_requests: u64,
    /// The `queries` number for preempted requests.
    pub preempted_queries: u64,
    /// The `hits` number for preempted requests.
    pub preempted_hits: u64,
}

/// Per-domain scheduler accounting for one stats update.
///
/// The engine aggregates call kinds into the `prefill`, `decode`, and `flow`
/// domains. `active_credits` is a gauge and `peak_credits` a lifetime maximum;
/// every other count and time field is an interval delta. The worker-reported
/// time fields (`launch_us`, `device_us`, `completion_us`) add, once per batch
/// result report that contains calls of the domain, the maximum over those
/// calls of each `TimingCounters` field they draw on. Batches of different
/// domains can overlap on a device, so time fields must not be summed
/// across domains to estimate aggregate GPU busy time.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainSchedulerStats {
    /// Stable execution-domain name.
    pub domain: String,
    /// Credits currently occupied by in-flight work.
    pub active_credits: u64,
    /// Highest active-credit count since the scheduler started.
    pub peak_credits: u64,
    /// Calls launched in the interval.
    pub launched_calls: u64,
    /// Call results in the interval, including predicated and error results.
    pub completed_calls: u64,
    /// Calls skipped by a false predicate.
    pub predicated_calls: u64,
    /// Calls that returned an error status or whose credit was reclaimed
    /// after an execution failure.
    pub error_calls: u64,
    /// Submission attempts rejected by worker backpressure.
    pub backpressure_events: u64,
    /// Scheduling credits returned on completion or execution failure.
    pub reclaimed_credits: u64,
    /// Batch result reports in the interval that contained calls of this
    /// domain.
    pub completed_batches: u64,
    /// Scheduler time from preparing a call to registering it in flight, in
    /// microseconds. Calls of diffusion media requests contribute zero.
    pub queue_us: u64,
    /// Worker-reported wait before execution (`TimingCounters::queued_us`),
    /// in microseconds.
    pub launch_us: u64,
    /// Device execution time in microseconds.
    pub device_us: u64,
    /// Worker completion copy plus host processing time
    /// (`TimingCounters::copy_us` and `host_us`), in microseconds.
    pub completion_us: u64,
}

/// Serializable scheduler snapshot for one reporting interval.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SchedulerStats {
    /// The configuration revision of the step values the scheduler last read
    /// (`config::Tuning`): the revision the interval's measurements ran under.
    pub revision: u64,
    /// Running token and media requests (gauge).
    pub num_running_reqs: u64,
    /// Token and media requests waiting for admission (gauge).
    pub num_waiting_reqs: u64,
    /// Batches the scheduler has submitted to its executor since it started,
    /// of every phase (a lifetime value, not a delta).
    pub step_counter: u64,
    /// Data-parallel wave number. The engine tracks no waves and reports zero.
    pub current_wave: u64,
    /// Fraction of usable cache blocks not free (gauge). `1.0` means 100% usage.
    pub prefix_cache_usage: f64,
    /// Requests admitted since the previous stats snapshot.
    pub num_admitted_reqs: u64,
    /// Average queue wait for requests admitted since the previous snapshot,
    /// in microseconds; zero when none was admitted.
    pub avg_queue_wait_us: u64,
    /// Total queue wait for requests admitted since the previous snapshot, in
    /// microseconds.
    pub queue_wait_us_total: u64,
    /// Maximum queue wait observed by the scheduler so far, in microseconds
    /// (a lifetime value, not a delta).
    pub max_queue_wait_us: u64,
    /// Local prefix-cache query and hit deltas, in tokens.
    pub prefix_cache_stats: PrefixCacheStats,
    /// Worker-local forward/kernel counters since the previous stats snapshot,
    /// or `None` when none of them changed.
    pub worker_forward_stats: Option<ForwardStats>,
    /// Worker-reported execution time accumulated in the interval, in microseconds.
    pub worker_exec_us: u64,
    /// Submit-to-result time of the interval's batches, accumulated, in microseconds: each
    /// batch's wait in its worker's queue, its device time, and its copy and host time
    /// (`TimingCounters`), from its submission to its output as its workers measured them.
    pub batch_roundtrip_us: u64,
    /// Completed batches represented by `worker_exec_us` and
    /// `batch_roundtrip_us` in this interval.
    pub batch_count: u64,
    /// Query tokens the `batch_count` batches computed. The scheduler counts them from the calls it
    /// prepared, so a report states the interval's throughput whatever its worker reports
    /// (`worker_forward_stats` is empty for a main process).
    pub batch_tokens: u64,
    /// Calls whose forward produced non-finite logits in the interval.
    pub numerical_faults: u64,
    /// Per-domain accounting, in `prefill`, `decode`, `flow` order.
    pub domain_stats: Vec<DomainSchedulerStats>,
    /// Calls left out of a step in the interval because blocks they write had not arrived from
    /// the buffer pool: the step's other rows were placed, and the call's `Grow` was still
    /// unanswered a step's device time (at least 1 ms) after the step asked it, so the step
    /// launched without it and a later step carries it.
    pub calls_without_blocks: u64,
    /// Imports of a handoff's lend that the buffer pool responded to with `Imported` in the interval: the
    /// prompts this replica continues from what a prefill replica computed.
    pub imports: u64,
    /// Imports the buffer pool responded to with `Failed` in the interval; each request computed its
    /// prompt again.
    pub failed_imports: u64,
    /// The blocks the interval's imports filled.
    pub imported_blocks: u64,
    /// The positions the records of the continuations admitted in the interval state their
    /// previous lives reached (`CacheResume::num_computed_tokens`).
    pub resumed_tokens: u64,
    /// The part of `resumed_tokens` the continuations' admissions found no block for, which they
    /// compute again.
    pub recomputed_tokens: u64,
    /// The values the deployment's schedule returned in the interval that the interface refused:
    /// a batch beyond the budget, a request it does not list or twice,
    /// a victim that does not run or a block the shortage did not state.
    pub schedule_refusals: u64,
    /// Running requests the scheduler preempted in the interval because a request's next call
    /// found no room: each ended as migratable (`Migratable { cause: Drain }`, a video request
    /// with its trajectory stored) for the daemon to resubmit, whether its policy named it or it
    /// was the last admitted of a shortage every running request shared.
    pub preempted_requests: u64,
    /// Cached blocks that left the scheduler's regions in the interval: each key a completion
    /// lists as evicted, once per region its request took blocks from (an allocation, a copy, a
    /// prefetch or a shrink taking the eviction order's head), and each key an `Evict` of the
    /// policy's victims removed.
    pub evicted_blocks: u64,
    /// Draft-cache blocks running requests gave up in the interval so that another request's next
    /// call had room, each request its whole draft table.
    pub given_up_draft_blocks: u64,
    /// The scheduler's steps since it started, each one decision of its policy (a lifetime
    /// value). The main process reports it as `Metrics::steps`, `step_counter` as
    /// `Metrics::batches` and the sum of `batch_tokens` as `Metrics::tokens`.
    pub steps: u64,
    /// The calls into the scheduler's schedule since it started, over every generation it served
    /// (a lifetime value).
    pub schedule_calls: u64,
    /// The prompt tokens the scheduler has yet to compute (gauge): every token of a waiting
    /// request's prompt and the uncomputed rest of a running request's, which a routing program
    /// reads as the replica's prefill queue.
    pub queued_tokens: u64,
    /// The batches the scheduler's worker groups hold in flight, submitted and not yet applied
    /// (gauge), summed over the groups: what their queue depth lets them overlap.
    pub batches_in_flight: u64,
    /// The most batches the scheduler's groups held in flight at once in the interval.
    pub peak_batches_in_flight: u64,
    /// The KV cache's pages on the device (gauge): in use, and the capacity of its regions.
    pub device_pages: Pages,
    /// The KV cache's pages on the host tier (gauge); zero without a host tier.
    pub host_pages: Pages,
    /// The values the engine's probes wrote in the interval, in the order written: the
    /// deployment's time series take them.
    pub samples: Vec<Sample>,
}

/// One value a probe wrote: a counter's increase (`kind` 0), a gauge's reading (1) or a
/// histogram's observation (2), under its metric's name and labels.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub kind: u32,
    pub name: String,
    pub labels: std::collections::BTreeMap<String, String>,
    pub value: f64,
}

/// The pages of one tier of a scheduler's KV cache: a page is a block of one cache class,
/// one unit of its region.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pages {
    /// Pages no allocation can take now: held by requests, cached, or retiring.
    pub used: u64,
    /// Pages the tier's regions hold.
    pub capacity: u64,
    /// Of `used`, the pages of cached blocks no running request holds: a shortage gives them
    /// up before any request gives way, so they are room for a request the scheduler admits.
    pub reclaimable: u64,
    /// The positions (tokens) a request the scheduler admits now can take on the tier: on its
    /// group with the most, those its free memory holds and those of the cached blocks no
    /// running request holds, counted where the scheduler knows how many positions a block of
    /// its classes takes. A page is a part of its region and holds as many blocks as fit, so
    /// pages are no measure of positions; the leader routes by this count.
    pub positions: u64,
}

impl Pages {
    /// The pages a request admitted now can take: those no allocation holds and those of the
    /// cached blocks a shortage gives up ([`Pages::reclaimable`]), within the capacity. A cache
    /// full of blocks no request holds is room, not a full cache: counting only unheld pages
    /// would keep a request out until a shortage freed them, and no shortage comes while no
    /// request is admitted.
    #[must_use]
    pub fn available(&self) -> u64 {
        self.capacity
            .saturating_sub(self.used)
            .saturating_add(self.reclaimable)
            .min(self.capacity)
    }
}
