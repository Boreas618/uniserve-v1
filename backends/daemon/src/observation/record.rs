//! The deployment's writers of the observation store: what its engines report, what its
//! processes entered, and which revision it runs.
//!
//! The daemon itself executes no wasm probes; probe samples reported by
//! engine schedulers (`SchedulerStats::samples`) are stored directly as time series.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use proto::admin::{ManagedProcess, Rates};
use proto::report::{DomainSchedulerStats, ForwardStats, Sample, SchedulerStats};
use proto::request::wire::DeviceMemory;
use proto::request::{Event, FinishReason};
use tracing::warn;

use super::log::StatsLog;
use super::{Error, Fields, Kind, Labels, Store};

/// The deployment's writer of the observation store; clones share one recorder.
#[derive(Clone)]
pub(crate) struct Recorder {
    inner: Arc<Shared>,
}

struct Shared {
    store: Store,
    /// The revision the deployment serves: the one the last change converged to.
    revision: Arc<AtomicU64>,
    /// What the statistics log line states.
    log: StatsLog,
    /// The names of the metrics probes wrote, reported by engine schedulers.
    probed: Arc<std::sync::Mutex<std::collections::BTreeSet<String>>>,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("revision", &self.revision())
            .finish_non_exhaustive()
    }
}

/// Records probe samples into `store` and registers their metric names in `probed`.
fn record_samples(
    store: &Store,
    probed: &std::sync::Mutex<std::collections::BTreeSet<String>>,
    labels: &Labels,
    revision: u64,
    samples: &[Sample],
) {
    if samples.is_empty() {
        return;
    }
    {
        let mut names = service::lock(probed);
        for sample in samples {
            if !names.contains(&sample.name) {
                names.insert(sample.name.clone());
            }
        }
    }
    let entries = samples.iter().filter_map(|sample| {
        if !sample.value.is_finite() {
            return None;
        }
        let mut at = labels.clone();
        at.extend(sample.labels.clone());
        match sample.kind {
            0 if sample.value > 0.0 => Some((
                sample.name.as_str(),
                at,
                super::Instrument::Counter,
                super::stats::Value::Number(sample.value),
            )),
            0 => None,
            1 => Some((
                sample.name.as_str(),
                at,
                super::Instrument::Gauge,
                super::stats::Value::Number(sample.value),
            )),
            _ => {
                let mut histogram = proto::histogram::Histogram::new();
                histogram.observe(sample.value);
                Some((
                    sample.name.as_str(),
                    at,
                    super::Instrument::Histogram,
                    super::stats::Value::Histogram(histogram),
                ))
            }
        }
    });
    written("probe_samples", store.record_batch(revision, entries));
}

/// Where in the deployment a scheduler's report was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scheduler {
    pub(crate) replica: u32,
    pub(crate) scheduler: u32,
}

impl Scheduler {
    fn labels(self) -> Labels {
        [
            ("replica".to_owned(), self.replica.to_string()),
            ("scheduler".to_owned(), self.scheduler.to_string()),
        ]
        .into()
    }
}

impl Recorder {
    /// The recorder of a deployment that writes `store` and starts at revision `revision`.
    pub(crate) fn new(store: Store, revision: u64) -> Self {
        Self {
            inner: Arc::new(Shared {
                store,
                revision: Arc::new(AtomicU64::new(revision)),
                log: StatsLog::default(),
                probed: Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new())),
            }),
        }
    }

    /// The names of the metrics probes wrote so far, in name order.
    pub(crate) fn probed(&self) -> Vec<String> {
        service::lock(&self.inner.probed).iter().cloned().collect()
    }

    /// The store the recorder writes.
    pub(crate) fn store(&self) -> &Store {
        &self.inner.store
    }

    /// The revision the deployment serves.
    pub(crate) fn revision(&self) -> u64 {
        self.inner.revision.load(Ordering::Relaxed)
    }

    /// What the statistics log line states.
    pub(crate) fn log(&self) -> &StatsLog {
        &self.inner.log
    }

    /// Records that `replicas` replicas of the deployment run revision `revision` from now on.
    pub(crate) fn serve(&self, revision: u64, replicas: usize) {
        self.inner.revision.store(revision, Ordering::Relaxed);
        for replica in 0..replicas {
            let labels = [("replica".to_owned(), replica.to_string())].into();
            self.set(
                "evoserve_replica_revision",
                &labels,
                revision,
                revision as f64,
            );
        }
    }

    fn add(&self, name: &str, labels: &Labels, revision: u64, delta: f64) {
        if delta > 0.0 {
            written(name, self.inner.store.add(name, labels, revision, delta));
        }
    }

    fn set(&self, name: &str, labels: &Labels, revision: u64, value: f64) {
        written(name, self.inner.store.set(name, labels, revision, value));
    }

    /// Records the values probes wrote as the deployment's time series.
    pub(crate) fn samples(&self, labels: &Labels, revision: u64, samples: &[Sample]) {
        record_samples(
            &self.inner.store,
            &self.inner.probed,
            labels,
            revision,
            samples,
        );
    }

    /// Records one scheduler's interval report under where it was measured.
    pub(crate) fn scheduler(&self, at: Scheduler, stats: &SchedulerStats) {
        self.inner.log.scheduler(at.replica, at.scheduler, stats);

        let labels = at.labels();
        let revision = stats.revision;
        self.samples(&labels, revision, &stats.samples);
        let seconds = |us: u64| us as f64 * 1e-6;

        for (name, value) in [
            (
                "evoserve_scheduler_running_requests",
                stats.num_running_reqs as f64,
            ),
            (
                "evoserve_scheduler_waiting_requests",
                stats.num_waiting_reqs as f64,
            ),
            ("evoserve_kv_cache_usage_ratio", stats.prefix_cache_usage),
            (
                "evoserve_scheduler_queue_wait_max_seconds",
                seconds(stats.max_queue_wait_us),
            ),
            (
                "evoserve_scheduler_queued_prompt_tokens",
                stats.queued_tokens as f64,
            ),
        ] {
            self.set(name, &labels, revision, value);
        }
        for (tier, pages) in [("device", stats.device_pages), ("host", stats.host_pages)] {
            let mut labels = labels.clone();
            labels.insert("tier".to_owned(), tier.to_owned());
            self.set(
                "evoserve_kv_cache_used_pages",
                &labels,
                revision,
                pages.used as f64,
            );
            self.set(
                "evoserve_kv_cache_pages",
                &labels,
                revision,
                pages.capacity as f64,
            );
        }

        let cache = &stats.prefix_cache_stats;
        for (name, delta) in [
            (
                "evoserve_scheduler_admitted_requests_total",
                stats.num_admitted_reqs as f64,
            ),
            (
                "evoserve_scheduler_queue_wait_seconds_total",
                seconds(stats.queue_wait_us_total),
            ),
            (
                "evoserve_prefix_cache_queried_tokens_total",
                cache.base.queries as f64,
            ),
            (
                "evoserve_prefix_cache_hit_tokens_total",
                cache.base.hits as f64,
            ),
            (
                "evoserve_prefix_cache_host_hit_tokens_total",
                cache.host_hits as f64,
            ),
            ("evoserve_request_imports_total", stats.imports as f64),
            (
                "evoserve_request_import_failures_total",
                stats.failed_imports as f64,
            ),
            (
                "evoserve_request_imported_blocks_total",
                stats.imported_blocks as f64,
            ),
            (
                "evoserve_request_resumed_tokens_total",
                stats.resumed_tokens as f64,
            ),
            (
                "evoserve_request_recomputed_tokens_total",
                stats.recomputed_tokens as f64,
            ),
            (
                "evoserve_schedule_refusals_total",
                stats.schedule_refusals as f64,
            ),
            (
                "evoserve_scheduler_calls_without_blocks_total",
                stats.calls_without_blocks as f64,
            ),
            (
                "evoserve_scheduler_preempted_requests_total",
                stats.preempted_requests as f64,
            ),
            (
                "evoserve_kv_cache_evicted_blocks_total",
                stats.evicted_blocks as f64,
            ),
            (
                "evoserve_scheduler_given_up_draft_blocks_total",
                stats.given_up_draft_blocks as f64,
            ),
            (
                "evoserve_batch_exec_seconds_total",
                seconds(stats.worker_exec_us),
            ),
            (
                "evoserve_batch_roundtrip_seconds_total",
                seconds(stats.batch_roundtrip_us),
            ),
            ("evoserve_batches_total", stats.batch_count as f64),
            ("evoserve_batch_tokens_total", stats.batch_tokens as f64),
            (
                "evoserve_numerical_faults_total",
                stats.numerical_faults as f64,
            ),
        ] {
            self.add(name, &labels, revision, delta);
        }

        for (name, batches) in [
            (
                "evoserve_scheduler_batches_in_flight",
                stats.batches_in_flight,
            ),
            (
                "evoserve_scheduler_peak_batches_in_flight",
                stats.peak_batches_in_flight,
            ),
        ] {
            self.set(name, &labels, revision, batches as f64);
        }
        for domain in &stats.domain_stats {
            self.domain(&labels, revision, domain);
        }
        if let Some(worker) = &stats.worker_forward_stats {
            self.worker(&labels, revision, worker);
        }
    }

    fn domain(&self, labels: &Labels, revision: u64, domain: &DomainSchedulerStats) {
        let mut at = labels.clone();
        at.insert("domain".to_owned(), domain.domain.clone());

        self.set(
            "evoserve_scheduler_domain_active_credits",
            &at,
            revision,
            domain.active_credits as f64,
        );
        self.set(
            "evoserve_scheduler_domain_peak_credits",
            &at,
            revision,
            domain.peak_credits as f64,
        );
        for (name, delta) in [
            (
                "evoserve_scheduler_domain_backpressure_total",
                domain.backpressure_events,
            ),
            (
                "evoserve_scheduler_domain_reclaimed_credits_total",
                domain.reclaimed_credits,
            ),
            (
                "evoserve_scheduler_domain_completed_batches_total",
                domain.completed_batches,
            ),
        ] {
            self.add(name, &at, revision, delta as f64);
        }
        for (status, calls) in [
            ("launched", domain.launched_calls),
            ("completed", domain.completed_calls),
            ("predicated", domain.predicated_calls),
            ("error", domain.error_calls),
        ] {
            let labels = with(&at, "status", status);
            self.add(
                "evoserve_scheduler_domain_calls_total",
                &labels,
                revision,
                calls as f64,
            );
        }
        for (phase, us) in [
            ("queue", domain.queue_us),
            ("launch", domain.launch_us),
            ("device", domain.device_us),
            ("completion", domain.completion_us),
        ] {
            let labels = with(&at, "phase", phase);
            self.add(
                "evoserve_scheduler_domain_seconds_total",
                &labels,
                revision,
                us as f64 * 1e-6,
            );
        }
    }

    fn worker(&self, labels: &Labels, revision: u64, worker: &ForwardStats) {
        let seconds = |us: u64| us as f64 * 1e-6;

        for (name, delta) in [
            (
                "evoserve_attention_launches_total",
                worker.attention_launches as f64,
            ),
            (
                "evoserve_attention_seconds_total",
                seconds(worker.attention_us),
            ),
            (
                "evoserve_graph_captures_total",
                worker.cuda_graph_captures as f64,
            ),
            (
                "evoserve_graph_replays_total",
                worker.cuda_graph_replays as f64,
            ),
            (
                "evoserve_graph_misses_total",
                worker.cuda_graph_misses as f64,
            ),
            (
                "evoserve_graph_fallbacks_total",
                worker.cuda_graph_fallbacks as f64,
            ),
            (
                "evoserve_graph_unpadded_tokens_total",
                worker.cuda_graph_unpadded_tokens as f64,
            ),
            (
                "evoserve_graph_padded_tokens_total",
                worker.cuda_graph_padded_tokens as f64,
            ),
            (
                "evoserve_decode_token_relay_hits_total",
                worker.text_decode_token_relay_hits as f64,
            ),
            (
                "evoserve_decode_token_relay_misses_total",
                worker.text_decode_token_relay_misses as f64,
            ),
            (
                "evoserve_decode_position_relay_hits_total",
                worker.text_decode_position_relay_hits as f64,
            ),
            (
                "evoserve_decode_position_relay_misses_total",
                worker.text_decode_position_relay_misses as f64,
            ),
            (
                "evoserve_spec_verify_rows_total",
                worker.spec_verify_rows as f64,
            ),
            (
                "evoserve_spec_verify_draft_tokens_total",
                worker.spec_verify_draft_tokens as f64,
            ),
            (
                "evoserve_spec_verify_accepted_tokens_total",
                worker.spec_verify_accepted_tokens as f64,
            ),
            (
                "evoserve_spec_verify_rejected_tokens_total",
                worker.spec_verify_rejected_tokens as f64,
            ),
            (
                "evoserve_spec_verify_committed_tokens_total",
                worker.spec_verify_committed_tokens as f64,
            ),
            (
                "evoserve_module_crossings_total",
                worker.module_crossings as f64,
            ),
        ] {
            self.add(name, labels, revision, delta);
        }
        if worker.spec_verify_rows > 0 {
            self.set(
                "evoserve_spec_decode_accepted_length",
                labels,
                revision,
                worker.spec_verify_committed_tokens as f64 / worker.spec_verify_rows as f64,
            );
        }

        let keyed = [
            ("evoserve_forwards_total", "mode", &worker.mode_counts, 1.0),
            (
                "evoserve_forward_tokens_total",
                "mode",
                &worker.mode_tokens,
                1.0,
            ),
            (
                "evoserve_forward_seconds_total",
                "mode",
                &worker.mode_us,
                1e-6,
            ),
            (
                "evoserve_graph_dispatches_total",
                "mode",
                &worker.cuda_graph_runtime_mode_counts,
                1.0,
            ),
            (
                "evoserve_attention_backend_launches_total",
                "backend",
                &worker.attention_backend_counts,
                1.0,
            ),
            (
                "evoserve_spec_verify_path_rows_total",
                "path",
                &worker.spec_verify_path_counts,
                1.0,
            ),
        ];
        for (name, key, values, unit) in keyed {
            for (value, &delta) in values {
                self.add(
                    name,
                    &with(labels, key, value),
                    revision,
                    delta as f64 * unit,
                );
            }
        }
        for (time, &us) in &worker.stream_us {
            let mut at = with(labels, "stream", &time.stream);
            at.insert("state".to_owned(), time.state.clone());
            self.add("evoserve_stream_seconds_total", &at, revision, seconds(us));
        }
        for (launch, &count) in &worker.kernel_launches {
            let mut at = with(labels, "op", &launch.operator);
            at.insert("kernel".to_owned(), launch.kernel.clone());
            self.add(
                "evoserve_kernel_launches_total",
                &at,
                revision,
                count as f64,
            );
        }
        if !worker.expert_tokens.is_empty() {
            let mut batch: Vec<(Labels, f64)> = Vec::new();
            for (layer, tokens) in &worker.expert_tokens {
                let at = with(labels, "layer", layer);
                for (expert, &count) in tokens.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    batch.push((with(&at, "expert", &expert.to_string()), count as f64));
                }
            }
            if !batch.is_empty() {
                if let Err(error) =
                    self.store()
                        .record_counters_batch("evoserve_expert_tokens_total", revision, &batch)
                {
                    tracing::warn!(
                        metric = "evoserve_expert_tokens_total",
                        %error,
                        "a batch of expert token observations was refused"
                    );
                }
            }
        }
        for (call, &count) in &worker.blocking_calls {
            let mut at = with(labels, "thread", &call.thread);
            at.insert("call".to_owned(), call.call.clone());
            self.add("evoserve_blocking_calls_total", &at, revision, count as f64);
        }
    }

    /// Records one report of replica `replica`'s main process: each device's budget and mapped
    /// pool bytes.
    /// Counts `refusals`, the routing answers of the deployment's schedule that engine `replica`'s
    /// main process refused in an interval, into the refusals its schedulers' steps count, under
    /// the engine's `replica` and no scheduler.
    pub(crate) fn routing_refusals(&self, replica: u32, refusals: u64) {
        let labels: Labels = [("replica".to_owned(), replica.to_string())].into();
        self.add(
            "evoserve_schedule_refusals_total",
            &labels,
            self.revision(),
            refusals as f64,
        );
    }

    /// Adds the requests that ended on an update's trial since its previous reading, and those
    /// of them that failed, to the trial's counters (`evoserve::controller::TRIAL_REQUESTS_ENDED`,
    /// `TRIAL_REQUESTS_FAILED`), which the trial controller reads over the trial.
    pub(crate) fn trial_requests(&self, ended: u64, failed: u64) {
        let revision = self.revision();
        let labels = Labels::new();
        self.add(
            evoserve::controller::TRIAL_REQUESTS_ENDED,
            &labels,
            revision,
            ended as f64,
        );
        self.add(
            evoserve::controller::TRIAL_REQUESTS_FAILED,
            &labels,
            revision,
            failed as f64,
        );
    }

    /// Records one statistics report of a scheduler of an update's target on trial, serving
    /// replica `replica`: its average step and, when its interval is known, its throughput
    /// (`evoserve::controller::TRIAL_STEP_SECONDS`, `TRIAL_TOKENS_PER_SECOND`), each observed
    /// beside the replica's `kept` rates before the switch when it has them
    /// (`TRIAL_KEPT_STEP_SECONDS`, `TRIAL_KEPT_TOKENS_PER_SECOND`), so that any window of the
    /// series pairs the target's readings with the baselines of the same replicas.
    pub(crate) fn trial_report(&self, replica: u32, target: Rates, kept: Option<Rates>) {
        use evoserve::controller::{
            TRIAL_KEPT_STEP_SECONDS, TRIAL_KEPT_TOKENS_PER_SECOND, TRIAL_STEP_SECONDS,
            TRIAL_TOKENS_PER_SECOND,
        };

        let revision = self.revision();
        let labels: Labels = [("replica".to_owned(), replica.to_string())].into();
        let store = &self.inner.store;
        let observe = |name: &str, value: f64| {
            written(name, store.observe(name, &labels, revision, value));
        };

        observe(TRIAL_STEP_SECONDS, target.step_us * 1e-6);
        if let Some(kept) = kept {
            observe(TRIAL_KEPT_STEP_SECONDS, kept.step_us * 1e-6);
        }
        if let Some(throughput) = target.tokens_per_second {
            observe(TRIAL_TOKENS_PER_SECOND, throughput);
            if let Some(kept) = kept.and_then(|kept| kept.tokens_per_second) {
                observe(TRIAL_KEPT_TOKENS_PER_SECOND, kept);
            }
        }
    }

    pub(crate) fn memory(&self, replica: u32, devices: &[DeviceMemory]) {
        let revision = self.revision();
        for device in devices {
            let labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("device".to_owned(), device.device.to_string()),
            ]
            .into();
            self.set(
                "evoserve_memory_budget_bytes",
                &labels,
                revision,
                device.budget as f64,
            );
            for pool in &device.pools {
                self.set(
                    "evoserve_memory_mapped_bytes",
                    &with(&labels, "pool", &pool.pool),
                    revision,
                    pool.mapped as f64,
                );
            }
        }
    }

    /// Records a state an engine process of the deployment entered on `host`.
    pub(crate) fn process(&self, host: &str, process: &ManagedProcess) {
        let labels = [
            ("host".to_owned(), host.to_owned()),
            ("group".to_owned(), process.group.clone()),
            ("rank".to_owned(), process.rank.to_string()),
        ]
        .into();
        let mut fields = match serde_json::to_value(process) {
            Ok(serde_json::Value::Object(fields)) => fields,
            _ => Fields::new(),
        };
        for label in ["group", "rank", "build"] {
            fields.remove(label);
        }
        self.inner
            .store
            .append(Kind::Process, labels, fields, self.revision());
    }
}

/// The `finish_reason` a request that ended for `reason` is recorded under
/// (`docs/admin.md`, Observation): `stop`, `length`, `repetition`, `cache_capacity`, `abort` or
/// `error`.
fn finish_reason(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Completed | FinishReason::Eos | FinishReason::Stop => "stop",
        FinishReason::MaxTokens => "length",
        FinishReason::Cancelled | FinishReason::Aborted => "abort",
        FinishReason::Repetition => "repetition",
        FinishReason::CacheCapacity => "cache_capacity",
        FinishReason::Error => "error",
    }
}

/// Seconds since the Unix epoch at `time`.
fn epoch_seconds(time: SystemTime) -> f64 {
    time.duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
}

/// Seconds from `from` to `to`, zero when the wall clock stepped back between them.
fn seconds_between(from: SystemTime, to: SystemTime) -> f64 {
    to.duration_since(from)
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
}

/// One engine request of a compute response (a choice of it), recorded once when it ends: its
/// `request` event and its count in `evoserve_requests_total` under its finish reason
/// (`docs/admin.md`, Observation). The daemon reads every event of the request as its response is
/// formatted ([`Request::observe`]); what it measures is on its own wall clock, from the
/// response's arrival.
///
/// A request is recorded under its finish reason when it finished, as `error` when it failed or
/// its stream ended without a terminal event, and as `abort` when its response stopped reading
/// it first (a client that disconnected): a record dropped unrecorded records an abort. A
/// rejected request, which the engine never computed, and one handed to the daemon's next image
/// across an exec ([`Request::hand_over`]), which that image records, are not recorded here.
pub(crate) struct Request {
    recorder: Recorder,
    /// Where it was served: its replica, and its scheduler when the engine named one.
    replica: u32,
    scheduler: Option<u32>,
    /// When its response arrived at the daemon.
    arrived: SystemTime,
    /// Its time in the engine's waiting queue at its first admission, in seconds.
    queue: Option<f64>,
    /// The prompt tokens its last admission found cached.
    cached_tokens: Option<usize>,
    /// When the daemon received its first output (a token or an artifact).
    first_output: Option<SystemTime>,
    recorded: bool,
}

impl Request {
    /// The record of a request served by `scheduler` of replica `replica`, whose response arrived
    /// at `arrived`.
    pub(crate) fn new(
        recorder: Recorder,
        (replica, scheduler): (u32, Option<u32>),
        arrived: SystemTime,
    ) -> Self {
        Self {
            recorder,
            replica,
            scheduler,
            arrived,
            queue: None,
            cached_tokens: None,
            first_output: None,
            recorded: false,
        }
    }

    /// Reads one event of the request as its response receives it, recording the request at its
    /// terminal event.
    pub(crate) fn observe(&mut self, event: &Event) {
        match event {
            Event::Scheduled {
                queued_at,
                scheduled_at,
                cached_tokens,
            } => {
                // The queue time is the first admission's; a request preempted and admitted
                // again states its final prefix hit at its last admission.
                self.queue
                    .get_or_insert((scheduled_at - queued_at).max(0.0));
                self.cached_tokens = Some(*cached_tokens);
            }
            Event::TextToken { .. } | Event::Artifact(_) => {
                self.first_output.get_or_insert_with(SystemTime::now);
            }
            Event::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
                ..
            } => self.record(
                finish_reason(reason),
                Some((*prompt_tokens, *completion_tokens)),
            ),
            Event::Error { .. } => self.record("error", None),
            Event::Rejected { .. } => self.recorded = true,
            _ => {}
        }
    }

    /// Records the request as ended for `reason` (a `finish_reason`), unless it was recorded
    /// already: its stream ended without a terminal event (`error`), or its response finished it
    /// before the engine did (`stop` for a stop condition the response's handler met, `error` for
    /// a response that failed).
    pub(crate) fn end(&mut self, reason: &'static str) {
        self.record(reason, None);
    }

    /// The request goes on in the daemon's next image, which records it.
    pub(crate) fn hand_over(&mut self) {
        self.recorded = true;
    }

    /// Writes the request's `request` event and counts it in `evoserve_requests_total`, once;
    /// `usage` is a finished request's prompt and output tokens.
    fn record(&mut self, reason: &'static str, usage: Option<(usize, usize)>) {
        if std::mem::replace(&mut self.recorded, true) {
            return;
        }
        let ended = SystemTime::now();
        let recorder = &self.recorder;
        let revision = recorder.revision();
        let mut labels: Labels = [("replica".to_owned(), self.replica.to_string())].into();
        if let Some(scheduler) = self.scheduler {
            labels.insert("scheduler".to_owned(), scheduler.to_string());
        }
        recorder.add(
            "evoserve_requests_total",
            &with(&labels, "finish_reason", reason),
            revision,
            1.0,
        );

        let mut fields = Fields::new();
        fields.insert("arrival".to_owned(), epoch_seconds(self.arrived).into());
        fields.insert("finish_reason".to_owned(), reason.into());
        fields.insert(
            "latency".to_owned(),
            seconds_between(self.arrived, ended).into(),
        );
        if let Some((prompt_tokens, output_tokens)) = usage {
            fields.insert("prompt_tokens".to_owned(), prompt_tokens.into());
            fields.insert(
                "cached_tokens".to_owned(),
                self.cached_tokens.unwrap_or(0).into(),
            );
            fields.insert("output_tokens".to_owned(), output_tokens.into());
            if let Some(queue) = self.queue {
                fields.insert("queue".to_owned(), queue.into());
            }
            if let Some(first) = self.first_output {
                fields.insert(
                    "ttft".to_owned(),
                    seconds_between(self.arrived, first).into(),
                );
                // The time per output token after the first, for a request of more than one.
                if output_tokens > 1 {
                    let rest = seconds_between(first, ended);
                    fields.insert(
                        "tpot".to_owned(),
                        (rest / (output_tokens - 1) as f64).into(),
                    );
                }
            }
        }
        recorder
            .inner
            .store
            .append(Kind::Request, labels, fields, revision);
    }
}

impl Drop for Request {
    /// Records a request whose response stopped reading it before its terminal event as aborted.
    fn drop(&mut self) {
        self.record("abort", None);
    }
}

fn with(labels: &Labels, key: &str, value: &str) -> Labels {
    let mut labels = labels.clone();
    labels.insert(key.to_owned(), value.to_owned());
    labels
}

fn written(name: &str, result: Result<(), Error>) {
    if let Err(error) = result {
        warn!(metric = name, "an observation was not recorded: {error}");
    }
}

/// How many requests ended since the daemon started, and how many of them failed.
pub(crate) struct Counters {
    pub(crate) ended: AtomicU64,
    pub(crate) failed: AtomicU64,
}

impl Counters {
    /// Records one completed request, counting it as failed when `failed` is true.
    pub(crate) fn record_completed(&self, failed: bool) {
        self.ended.fetch_add(1, Ordering::Relaxed);
        if failed {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records one completed HTTP wire reply, counting 5xx server errors as failed.
    pub(crate) fn record_http_reply(&self, response: &[u8]) {
        let failed = http_status_code(response).is_some_and(|status| status >= 500);
        self.record_completed(failed);
    }
}

/// Extracts the 3-digit HTTP status code from a status line (`HTTP/1.x NNN ...`).
fn http_status_code(response: &[u8]) -> Option<u16> {
    let rest = response
        .strip_prefix(b"HTTP/1.1 ")
        .or_else(|| response.strip_prefix(b"HTTP/1.0 "))?;
    if rest.len() < 3 {
        return None;
    }
    std::str::from_utf8(&rest[..3]).ok()?.parse::<u16>().ok()
}

/// Global request counters read by update trials.
pub(crate) static REQUESTS: Counters = Counters {
    ended: AtomicU64::new(0),
    failed: AtomicU64::new(0),
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use proto::report::{DomainSchedulerStats, ForwardStats, SchedulerStats};

    use super::*;
    use crate::observation::{Retention, System};

    fn recorder() -> Recorder {
        Recorder::new(
            Store::new(Arc::new(System), Retention::default()).unwrap(),
            7,
        )
    }

    #[test]
    fn a_schedulers_reports_become_its_series() {
        let recorder = recorder();
        let at = Scheduler {
            replica: 1,
            scheduler: 0,
        };
        let report = |running, admitted| SchedulerStats {
            revision: 3,
            num_running_reqs: running,
            num_admitted_reqs: admitted,
            ..SchedulerStats::default()
        };
        recorder.scheduler(at, &report(4, 2));
        recorder.scheduler(at, &report(6, 5));

        let stats = recorder.store().stats();
        let span = Duration::from_secs(60);
        let admitted = stats
            .series("evoserve_scheduler_admitted_requests_total")
            .label("replica", "1")
            .label("scheduler", "0")
            .revision(3)
            .window(span)
            .sum();
        assert_eq!(admitted, Some(7.0));

        let running = stats
            .series("evoserve_scheduler_running_requests")
            .window(span)
            .last();
        assert_eq!(running, Some(6.0));

        let moved = stats
            .series("evoserve_request_imports_total")
            .window(span)
            .sum();
        assert_eq!(moved, None);
    }

    #[test]
    fn breakdowns_and_probe_samples_are_labelled_by_their_keys() {
        let recorder = recorder();
        let observed = |value| Sample {
            kind: 2,
            name: "kernel_seconds".to_owned(),
            labels: [("kernel".to_owned(), "kernel::gemm".to_owned())].into(),
            value,
        };
        let stats = SchedulerStats {
            samples: vec![observed(0.002), observed(0.004)],
            revision: 1,
            domain_stats: vec![DomainSchedulerStats {
                domain: "decode".to_owned(),
                launched_calls: 3,
                device_us: 1_500_000,
                ..DomainSchedulerStats::default()
            }],
            worker_forward_stats: Some(ForwardStats {
                kernel_launches: [(
                    proto::report::KernelLaunch {
                        operator: "gemm".to_owned(),
                        kernel: "m128_n256".to_owned(),
                    },
                    96,
                )]
                .into(),
                expert_tokens: [("layers.3.mlp.experts".to_owned(), vec![5, 0, 2])].into(),
                ..ForwardStats::default()
            }),
            ..SchedulerStats::default()
        };
        recorder.scheduler(
            Scheduler {
                replica: 0,
                scheduler: 0,
            },
            &stats,
        );

        let view = recorder.store().stats();
        let span = Duration::from_secs(60);
        assert_eq!(
            view.series("evoserve_scheduler_domain_calls_total")
                .label("domain", "decode")
                .label("status", "launched")
                .window(span)
                .sum(),
            Some(3.0)
        );
        assert_eq!(
            view.series("evoserve_scheduler_domain_seconds_total")
                .label("phase", "device")
                .window(span)
                .sum(),
            Some(1.5)
        );
        assert_eq!(
            view.series("kernel_seconds")
                .label("kernel", "kernel::gemm")
                .label("replica", "0")
                .revision(1)
                .window(span)
                .count(),
            Some(2.0)
        );
        assert_eq!(
            view.series("evoserve_kernel_launches_total")
                .label("op", "gemm")
                .label("kernel", "m128_n256")
                .window(span)
                .sum(),
            Some(96.0)
        );
        let experts = view
            .series("evoserve_expert_tokens_total")
            .label("layer", "layers.3.mlp.experts")
            .by(span, "expert");
        assert_eq!(experts["0"].sum(), Some(5.0));
        assert_eq!(experts["2"].sum(), Some(2.0));
        assert!(!experts.contains_key("1"));
        assert_eq!(recorder.probed(), vec!["kernel_seconds".to_owned()]);
    }

    #[test]
    fn the_served_revision_is_a_gauge_per_replica() {
        let recorder = recorder();
        recorder.serve(9, 2);

        let view = recorder.store().stats();
        let span = Duration::from_secs(60);
        for replica in ["0", "1"] {
            assert_eq!(
                view.series("evoserve_replica_revision")
                    .label("replica", replica)
                    .window(span)
                    .last(),
                Some(9.0)
            );
        }
    }

    #[test]
    fn request_counters_track_completed_and_server_error_replies() {
        let counters = Counters {
            ended: AtomicU64::new(0),
            failed: AtomicU64::new(0),
        };
        counters.record_http_reply(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok");
        counters.record_http_reply(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n");
        counters.record_http_reply(b"HTTP/1.1 503 Service Unavailable\r\n\r\n");
        counters.record_completed(true);
        counters.record_completed(false);

        assert_eq!(counters.ended.load(Ordering::Relaxed), 5);
        assert_eq!(counters.failed.load(Ordering::Relaxed), 2);
    }
}
