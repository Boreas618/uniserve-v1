//! The deployment's writers of the observation store: what its engines report, what its
//! processes entered, and which revision it runs.
//!
//! Each engine target writes into its own partition (`target_id > 0`) inside the observation
//! [`Store`] with `epoch` attached to every series. Retiring an engine removes its live
//! partition in O(1) while preserving cumulative counter offsets on the deployment so monotonic
//! totals continue across epoch switches and restarts without resetting to zero.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use arc_swap::ArcSwap;
use proto::admin::{ManagedProcess, Rates};
use proto::report::{DomainSchedulerStats, ForwardStats, Sample, SchedulerStats};
use proto::request::wire::{Conformance, DeviceMemory, WeightLoad};
use proto::request::{Event, FinishReason};
use tracing::warn;

use super::core::{LIVE_COUNTERS, ROOT_TARGET, SchedulerReading, live_counter_index};
use super::log::StatsLog;
use super::{Error, ExportPolicy, Fields, Instrument, Kind, Labels, Store};

/// Per-target cold state tracking deduplicated conformance refusal log events.
#[derive(Default)]
struct TargetCold {
    /// How many of each checker's kept refusals this target appended as events, by epoch, host,
    /// and checker: an engine states every kept refusal in each report ([`Recorder::conformance`]).
    stated: BTreeMap<(u64, String, String), usize>,
}

/// The deployment's writer of the observation store; clones share one recorder.
#[derive(Clone)]
pub(crate) struct Recorder {
    inner: Arc<Shared>,
    /// Partition identifier of this writer (`0` for the deployment root, positive for each engine
    /// target created via [`Self::target`]).
    target_id: u64,
    /// Conformance event deduplication state for engine targets (`None` for root).
    cold: Option<Arc<Mutex<TargetCold>>>,
    /// RAII retirement guard shared across clones of an engine target (`None` for root) so a
    /// target dropped without emitting `Stats::Ended` (e.g. failed startup, crash, or
    /// `replica.engine == 0` switchover) drops its live gauges immediately and folds its
    /// cumulative counters into the deployment-owned offsets.
    _target_guard: Option<Arc<TargetGuard>>,
}

struct TargetGuard {
    store: Store,
    target_id: u64,
}

impl Drop for TargetGuard {
    fn drop(&mut self) {
        self.store.retire_target(self.target_id);
    }
}

struct Shared {
    store: Store,
    /// The revision the deployment serves: the one the last change converged to.
    revision: Arc<AtomicU64>,
    /// Monotonic counter assigning a unique partition ID to each engine target.
    next_target: AtomicU64,
    /// Periodic statistics log reading live occupancy directly from `store`.
    log: Arc<StatsLog>,
    /// The names of the metrics probes wrote, reported by engine schedulers (wait-free reads).
    probed: ArcSwap<BTreeSet<String>>,
    /// Cold-path lock taken only when a previously unseen probe metric name arrives.
    probed_lock: Mutex<()>,
    /// The deployment's inference requests that ended, which an update's trial reads.
    requests: Counters,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("revision", &self.revision())
            .finish_non_exhaustive()
    }
}

/// Registers any previously unseen probe metric names in `probed` without taking a mutex on the
/// steady-state fast path.
fn register_probed(
    probed: &ArcSwap<BTreeSet<String>>,
    probed_lock: &Mutex<()>,
    samples: &[Sample],
) {
    let current = probed.load();
    if samples.iter().all(|sample| current.contains(&sample.name)) {
        return;
    }
    drop(current);

    let _guard = service::lock(probed_lock);
    let current = probed.load();
    if samples.iter().all(|sample| current.contains(&sample.name)) {
        return;
    }
    let mut next = (**current).clone();
    for sample in samples {
        if !next.contains(&sample.name) {
            next.insert(sample.name.clone());
        }
    }
    probed.store(Arc::new(next));
}

/// Records probe samples into `store` under `target_id` and registers their metric names in
/// `probed`.
///
/// When `is_live` is `true` (a local engine scheduler already exposes its authoritative totals via
/// [`service::AtomicPage`]), unlabelled counter samples in [`LIVE_COUNTERS`] fold into historical
/// SQL buckets only so `/metrics` never double-counts.
fn record_samples(
    shared: &Shared,
    target_id: u64,
    labels: &Labels,
    revision: u64,
    samples: &[Sample],
    is_live: bool,
) {
    if samples.is_empty() {
        return;
    }
    register_probed(&shared.probed, &shared.probed_lock, samples);
    let entries = samples.iter().filter_map(|sample| {
        if !sample.value.is_finite() {
            return None;
        }
        if is_live
            && sample.kind == 0
            && sample.labels.is_empty()
            && live_counter_index(&sample.name).is_some()
        {
            if sample.value > 0.0 {
                written(
                    &sample.name,
                    shared.store.record_history_counter(
                        &sample.name,
                        labels,
                        revision,
                        sample.value,
                    ),
                );
            }
            return None;
        }
        let mut at = labels.clone();
        at.extend(sample.labels.clone());
        match sample.kind {
            0 if sample.value > 0.0 => Some((
                sample.name.as_str(),
                at,
                Instrument::Counter,
                super::stats::Value::Number(sample.value),
            )),
            0 => None,
            1 => Some((
                sample.name.as_str(),
                at,
                Instrument::Gauge,
                super::stats::Value::Number(sample.value),
            )),
            _ => {
                let mut histogram = proto::histogram::Histogram::new();
                histogram.observe(sample.value);
                Some((
                    sample.name.as_str(),
                    at,
                    Instrument::Histogram,
                    super::stats::Value::Histogram(histogram),
                ))
            }
        }
    });
    written(
        "probe_samples",
        shared.store.record_batch_for(target_id, revision, entries),
    );
}

/// Where in the deployment a scheduler's report was measured: its true replica ordinal, scheduler
/// index within that replica's engine, and serving epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Scheduler {
    pub(crate) replica: u32,
    pub(crate) scheduler: u32,
    pub(crate) epoch: u64,
}

impl Scheduler {
    fn labels(self) -> Labels {
        [
            ("replica".to_owned(), self.replica.to_string()),
            ("scheduler".to_owned(), self.scheduler.to_string()),
            ("epoch".to_owned(), self.epoch.to_string()),
        ]
        .into()
    }

    fn key(self) -> (u32, u32, u64) {
        (self.replica, self.scheduler, self.epoch)
    }
}

impl Recorder {
    /// The recorder of a deployment that writes `store` and starts at revision `revision`.
    pub(crate) fn new(store: Store, revision: u64) -> Self {
        // Declare high-cardinality export policies once at store initialization rather than
        // hardcoding metric names inside the storage core.
        let _ = store.register_metric(
            "hlse_expert_tokens_total",
            Instrument::Counter,
            ExportPolicy::HistoryOnly,
        );
        let _ = store.register_metric(
            "kernel_seconds",
            Instrument::Histogram,
            ExportPolicy::ActiveRevisionOnly,
        );
        let log = StatsLog::new(store.clone());
        Self {
            inner: Arc::new(Shared {
                store,
                revision: Arc::new(AtomicU64::new(revision)),
                next_target: AtomicU64::new(1),
                log,
                probed: ArcSwap::from_pointee(BTreeSet::new()),
                probed_lock: Mutex::new(()),
                requests: Counters::default(),
            }),
            target_id: ROOT_TARGET,
            cold: None,
            _target_guard: None,
        }
    }

    /// The deployment's inference requests that ended, and those of them that failed
    /// ([`Counters`]).
    pub(crate) fn requests(&self) -> &Counters {
        &self.inner.requests
    }

    /// The writer of one engine's reports, an isolated partition of the deployment's observation
    /// store: [`Self::retire`] atomically drops its live gauges and `AtomicPage`s in O(1) once the
    /// engine ends while folding its cumulative counters into the deployment-owned offsets and
    /// keeping all historical buckets intact.
    pub(crate) fn target(&self) -> Self {
        let target_id = self.inner.next_target.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::clone(&self.inner),
            target_id,
            cold: Some(Arc::default()),
            _target_guard: Some(Arc::new(TargetGuard {
                store: self.inner.store.clone(),
                target_id,
            })),
        }
    }

    /// Attaches a local engine scheduler's shared-memory [`service::AtomicPage`] to this target
    /// so `/metrics` scrapes read real-time atomic counters and gauges with zero IPC latency.
    pub(crate) fn attach_live_page(&self, at: Scheduler, page: Arc<service::AtomicPage>) {
        self.inner
            .store
            .attach_live_page(self.target_id, at.key(), page, self.revision());
    }

    /// Atomically removes this target's live partition from `/metrics` and `StatsLog` in O(1).
    /// Historical buckets in `stats::Table` remain intact for SQL queries. Does nothing for the
    /// deployment root recorder (`target_id == 0`).
    pub(crate) fn retire(&self) {
        if self.target_id != ROOT_TARGET {
            self.inner.store.retire_target(self.target_id);
        }
    }

    /// The names of the metrics probes wrote so far, in name order.
    pub(crate) fn probed(&self) -> Vec<String> {
        self.inner.probed.load().iter().cloned().collect()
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
    pub(crate) fn log(&self) -> &Arc<StatsLog> {
        &self.inner.log
    }

    /// Records that `replicas` replicas of the deployment run revision `revision` from now on.
    pub(crate) fn serve(&self, revision: u64, replicas: usize) {
        self.inner.revision.store(revision, Ordering::Relaxed);
        for replica in 0..replicas {
            let labels = [("replica".to_owned(), replica.to_string())].into();
            self.set("hlse_replica_revision", &labels, revision, revision as f64);
        }
    }

    fn add(&self, name: &str, labels: &Labels, revision: u64, delta: f64) {
        if delta > 0.0 {
            written(
                name,
                self.inner
                    .store
                    .add_for(self.target_id, name, labels, revision, delta),
            );
        }
    }

    fn set(&self, name: &str, labels: &Labels, revision: u64, value: f64) {
        written(
            name,
            self.inner
                .store
                .set_for(self.target_id, name, labels, revision, value),
        );
    }

    /// Records a counter belonging to [`LIVE_COUNTERS`]: into historical SQL buckets only when
    /// this target already publishes live totals via [`service::AtomicPage`], or into both live
    /// and historical storage otherwise.
    fn add_live_counter(
        &self,
        slot_idx: usize,
        (labels, revision): (&Labels, u64),
        delta: u64,
        is_live: bool,
    ) {
        if delta == 0 {
            return;
        }
        let name = LIVE_COUNTERS[slot_idx].1;
        if is_live {
            written(
                name,
                self.inner
                    .store
                    .record_history_counter(name, labels, revision, delta as f64),
            );
        } else {
            self.add(name, labels, revision, delta as f64);
        }
    }

    /// Records the values probes wrote as the deployment's time series.
    pub(crate) fn samples(&self, labels: &Labels, revision: u64, samples: &[Sample]) {
        record_samples(
            &self.inner,
            self.target_id,
            labels,
            revision,
            samples,
            false,
        );
    }

    /// Records one scheduler's interval report under its `(replica, scheduler, epoch)` identity.
    pub(crate) fn scheduler(&self, at: Scheduler, stats: &SchedulerStats) {
        let labels = at.labels();
        let revision = stats.revision;
        let (is_live, delta_steps) = self.inner.store.update_scheduler_state(
            self.target_id,
            at.key(),
            SchedulerReading {
                running: stats.num_running_reqs,
                waiting: stats.num_waiting_reqs,
                cache_usage: stats.prefix_cache_usage,
                steps: stats.steps,
                revision,
            },
        );

        record_samples(
            &self.inner,
            self.target_id,
            &labels,
            revision,
            &stats.samples,
            is_live,
        );
        self.inner.log.scheduler(stats);

        let seconds = |us: u64| us as f64 * 1e-6;

        for (name, value) in [
            ("num_requests_running", stats.num_running_reqs as f64),
            ("num_requests_waiting", stats.num_waiting_reqs as f64),
            (
                "hlse_scheduler_running_requests",
                stats.num_running_reqs as f64,
            ),
            (
                "hlse_scheduler_waiting_requests",
                stats.num_waiting_reqs as f64,
            ),
            (
                "hlse_scheduler_queued_prompt_tokens",
                stats.queued_tokens as f64,
            ),
            ("hlse_kv_cache_usage_ratio", stats.prefix_cache_usage),
            (
                "hlse_scheduler_queue_wait_max_seconds",
                seconds(stats.max_queue_wait_us),
            ),
        ] {
            self.set(name, &labels, revision, value);
        }

        for (tier, pages) in [("device", stats.device_pages), ("host", stats.host_pages)] {
            let mut tier_labels = labels.clone();
            tier_labels.insert("tier".to_owned(), tier.to_owned());
            self.set(
                "hlse_kv_cache_used_pages",
                &tier_labels,
                revision,
                pages.used as f64,
            );
            self.set(
                "hlse_kv_cache_pages",
                &tier_labels,
                revision,
                pages.capacity as f64,
            );
            self.set(
                "hlse_kv_cache_reclaimable_pages",
                &tier_labels,
                revision,
                pages.reclaimable as f64,
            );
        }

        let cache = &stats.prefix_cache_stats;
        for (slot_idx, delta) in [
            (2, delta_steps),
            (3, cache.hits),
            (4, cache.queries),
            (5, stats.preempted_requests),
        ] {
            self.add_live_counter(slot_idx, (&labels, revision), delta, is_live);
        }

        for (name, delta) in [
            (
                "hlse_scheduler_admitted_requests_total",
                stats.num_admitted_reqs as f64,
            ),
            (
                "hlse_scheduler_queue_wait_seconds_total",
                seconds(stats.queue_wait_us_total),
            ),
            (
                "hlse_prefix_cache_host_hit_tokens_total",
                cache.host_hits as f64,
            ),
            ("hlse_request_imports_total", stats.imports as f64),
            (
                "hlse_request_import_failures_total",
                stats.failed_imports as f64,
            ),
            (
                "hlse_request_imported_blocks_total",
                stats.imported_blocks as f64,
            ),
            (
                "hlse_request_resumed_tokens_total",
                stats.resumed_tokens as f64,
            ),
            (
                "hlse_request_recomputed_tokens_total",
                stats.recomputed_tokens as f64,
            ),
            (
                "hlse_schedule_refusals_total",
                stats.schedule_refusals as f64,
            ),
            (
                "hlse_scheduler_calls_without_blocks_total",
                stats.calls_without_blocks as f64,
            ),
            (
                "hlse_kv_cache_evicted_blocks_total",
                stats.evicted_blocks as f64,
            ),
            (
                "hlse_scheduler_given_up_draft_blocks_total",
                stats.given_up_draft_blocks as f64,
            ),
            (
                "hlse_batch_exec_seconds_total",
                seconds(stats.worker_exec_us),
            ),
            (
                "hlse_batch_roundtrip_seconds_total",
                seconds(stats.batch_roundtrip_us),
            ),
            ("hlse_batches_total", stats.batch_count as f64),
            ("hlse_batch_tokens_total", stats.batch_tokens as f64),
            ("hlse_numerical_faults_total", stats.numerical_faults as f64),
        ] {
            self.add(name, &labels, revision, delta);
        }

        for (name, batches) in [
            ("hlse_scheduler_batches_in_flight", stats.batches_in_flight),
            (
                "hlse_scheduler_peak_batches_in_flight",
                stats.peak_batches_in_flight,
            ),
        ] {
            self.set(name, &labels, revision, batches as f64);
        }
        for domain in &stats.domain_stats {
            self.domain(&labels, revision, domain);
        }
        if let Some(worker) = &stats.worker_forward_stats {
            self.worker((&labels, revision), worker, is_live);
        }
    }

    fn domain(&self, labels: &Labels, revision: u64, domain: &DomainSchedulerStats) {
        let mut at = labels.clone();
        at.insert("domain".to_owned(), domain.domain.clone());

        self.set(
            "hlse_scheduler_domain_active_credits",
            &at,
            revision,
            domain.active_credits as f64,
        );
        self.set(
            "hlse_scheduler_domain_peak_credits",
            &at,
            revision,
            domain.peak_credits as f64,
        );
        for (name, delta) in [
            (
                "hlse_scheduler_domain_backpressure_total",
                domain.backpressure_events,
            ),
            (
                "hlse_scheduler_domain_reclaimed_credits_total",
                domain.reclaimed_credits,
            ),
            (
                "hlse_scheduler_domain_completed_batches_total",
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
                "hlse_scheduler_domain_calls_total",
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
                "hlse_scheduler_domain_seconds_total",
                &labels,
                revision,
                us as f64 * 1e-6,
            );
        }
    }

    fn worker(&self, (labels, revision): (&Labels, u64), worker: &ForwardStats, is_live: bool) {
        let seconds = |us: u64| us as f64 * 1e-6;

        for (slot_idx, delta) in [
            (6, worker.spec_verify_committed_tokens),
            (7, worker.spec_verify_rows),
            (8, worker.spec_verify_accepted_tokens),
            (9, worker.spec_verify_draft_tokens),
        ] {
            self.add_live_counter(slot_idx, (labels, revision), delta, is_live);
        }

        for (name, delta) in [
            (
                "hlse_attention_launches_total",
                worker.attention_launches as f64,
            ),
            ("hlse_attention_seconds_total", seconds(worker.attention_us)),
            (
                "hlse_graph_captures_total",
                worker.cuda_graph_captures as f64,
            ),
            ("hlse_graph_replays_total", worker.cuda_graph_replays as f64),
            ("hlse_graph_misses_total", worker.cuda_graph_misses as f64),
            (
                "hlse_graph_fallbacks_total",
                worker.cuda_graph_fallbacks as f64,
            ),
            (
                "hlse_graph_unpadded_tokens_total",
                worker.cuda_graph_unpadded_tokens as f64,
            ),
            (
                "hlse_graph_padded_tokens_total",
                worker.cuda_graph_padded_tokens as f64,
            ),
            (
                "hlse_decode_token_relay_hits_total",
                worker.text_decode_token_relay_hits as f64,
            ),
            (
                "hlse_decode_token_relay_misses_total",
                worker.text_decode_token_relay_misses as f64,
            ),
            (
                "hlse_decode_position_relay_hits_total",
                worker.text_decode_position_relay_hits as f64,
            ),
            (
                "hlse_decode_position_relay_misses_total",
                worker.text_decode_position_relay_misses as f64,
            ),
            (
                "hlse_spec_verify_rejected_tokens_total",
                worker.spec_verify_rejected_tokens as f64,
            ),
            (
                "hlse_module_crossings_total",
                worker.module_crossings as f64,
            ),
        ] {
            self.add(name, labels, revision, delta);
        }
        if worker.spec_verify_rows > 0 {
            self.set(
                "hlse_spec_decode_accepted_length",
                labels,
                revision,
                worker.spec_verify_committed_tokens as f64 / worker.spec_verify_rows as f64,
            );
        }

        let keyed = [
            ("hlse_forwards_total", "mode", &worker.mode_counts, 1.0),
            (
                "hlse_forward_tokens_total",
                "mode",
                &worker.mode_tokens,
                1.0,
            ),
            ("hlse_forward_seconds_total", "mode", &worker.mode_us, 1e-6),
            (
                "hlse_graph_dispatches_total",
                "mode",
                &worker.cuda_graph_runtime_mode_counts,
                1.0,
            ),
            (
                "hlse_attention_backend_launches_total",
                "backend",
                &worker.attention_backend_counts,
                1.0,
            ),
            (
                "hlse_spec_verify_path_rows_total",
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
            self.add("hlse_stream_seconds_total", &at, revision, seconds(us));
        }
        for (launch, &count) in &worker.kernel_launches {
            let mut at = with(labels, "op", &launch.operator);
            at.insert("kernel".to_owned(), launch.kernel.clone());
            self.add("hlse_kernel_launches_total", &at, revision, count as f64);
        }
        if !worker.expert_tokens.is_empty() {
            let mut batch: Vec<(Labels, f64)> = Vec::new();
            for (layer, tokens) in &worker.expert_tokens {
                self.store().note_expert_layer_width(layer, tokens.len());
                let at = with(labels, "layer", layer);
                for (expert, &count) in tokens.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    batch.push((with(&at, "expert", &expert.to_string()), count as f64));
                }
            }
            if !batch.is_empty()
                && let Err(error) = self.store().record_counters_batch_for(
                    self.target_id,
                    "hlse_expert_tokens_total",
                    revision,
                    &batch,
                )
            {
                tracing::warn!(
                    metric = "hlse_expert_tokens_total",
                    %error,
                    "a batch of expert token observations was refused"
                );
            }
        }
        for (call, &count) in &worker.blocking_calls {
            let mut at = with(labels, "thread", &call.thread);
            at.insert("call".to_owned(), call.call.clone());
            self.add("hlse_blocking_calls_total", &at, revision, count as f64);
        }
    }

    /// Counts `refusals`, the routing answers of the deployment's schedule that replica
    /// `replica`'s main process of `epoch` refused in an interval.
    pub(crate) fn routing_refusals(&self, replica: u32, epoch: u64, refusals: u64) {
        let labels: Labels = [
            ("replica".to_owned(), replica.to_string()),
            ("epoch".to_owned(), epoch.to_string()),
        ]
        .into();
        self.add(
            "hlse_schedule_refusals_total",
            &labels,
            self.revision(),
            refusals as f64,
        );
    }

    /// Records what each checker of the device interface engine `replica`'s process on `host`
    /// found since the process started, labelled by `replica`, `epoch`, `checker`, and (when
    /// non-empty) `host`.
    pub(crate) fn conformance(
        &self,
        replica: u32,
        epoch: u64,
        host: &str,
        checked: &[Conformance],
    ) {
        let revision = self.revision();
        for checker in checked {
            let mut labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("epoch".to_owned(), epoch.to_string()),
                ("checker".to_owned(), checker.checker.clone()),
            ]
            .into();
            if !host.is_empty() {
                labels.insert("host".to_owned(), host.to_owned());
            }
            self.set(
                "hlse_conformance_inputs",
                &labels,
                revision,
                checker.inputs as f64,
            );
            self.set(
                "hlse_conformance_refusals",
                &labels,
                revision,
                checker.refusals as f64,
            );

            let stated = self.cold.as_ref().map_or(0, |cold| {
                let mut cold = service::lock(cold);
                let stated = cold
                    .stated
                    .entry((epoch, host.to_owned(), checker.checker.clone()))
                    .or_default();
                let before = *stated;
                *stated = checker.refused.len().max(before);
                before
            });
            for refused in checker.refused.iter().skip(stated) {
                let mut labels = labels.clone();
                labels.insert("source".to_owned(), "conformance".to_owned());
                let fields: Fields = [
                    ("operation", refused.operation.as_str()),
                    ("rule", refused.rule.as_str()),
                    ("input", refused.input.as_str()),
                ]
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value.into()))
                .chain(std::iter::once((
                    "message".to_owned(),
                    format!(
                        "the {} checker refused {} by the {} rule",
                        checker.checker, refused.input, refused.rule
                    )
                    .into(),
                )))
                .collect();
                self.inner.store.append(Kind::Log, labels, fields, revision);
            }
        }
    }

    /// Adds the requests that ended on an update's trial since its previous reading, and those
    /// of them that failed, to the trial's counters.
    pub(crate) fn trial_requests(&self, ended: u64, failed: u64) {
        let revision = self.revision();
        let labels = Labels::new();
        self.add(
            hlse::controller::TRIAL_REQUESTS_ENDED,
            &labels,
            revision,
            ended as f64,
        );
        self.add(
            hlse::controller::TRIAL_REQUESTS_FAILED,
            &labels,
            revision,
            failed as f64,
        );
    }

    /// Records one statistics report of a scheduler of an update's target on trial, serving
    /// replica `replica`.
    pub(crate) fn trial_report(&self, replica: u32, target: Rates, kept: Option<Rates>) {
        use hlse::controller::{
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

    /// Records one device memory report of replica `replica`'s engine process on `host` of
    /// `epoch`.
    pub(crate) fn memory(&self, replica: u32, epoch: u64, host: &str, devices: &[DeviceMemory]) {
        let revision = self.revision();
        for device in devices {
            let mut labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("epoch".to_owned(), epoch.to_string()),
                ("device".to_owned(), device.device.to_string()),
            ]
            .into();
            if !host.is_empty() {
                labels.insert("host".to_owned(), host.to_owned());
            }
            self.set(
                "hlse_memory_budget_bytes",
                &labels,
                revision,
                device.budget as f64,
            );
            for pool in &device.pools {
                self.set(
                    "hlse_memory_mapped_bytes",
                    &with(&labels, "pool", &pool.pool),
                    revision,
                    pool.mapped as f64,
                );
            }
        }
    }

    /// Records where each rank of replica `replica`'s engine process on `host` of `epoch` took
    /// its weights from since it started.
    pub(crate) fn weights(&self, replica: u32, epoch: u64, host: &str, ranks: &[WeightLoad]) {
        let revision = self.revision();
        for rank in ranks {
            let mut labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("epoch".to_owned(), epoch.to_string()),
                ("rank".to_owned(), rank.rank.to_string()),
                ("device".to_owned(), rank.device.to_string()),
            ]
            .into();
            if !host.is_empty() {
                labels.insert("host".to_owned(), host.to_owned());
            }
            self.set(
                "hlse_weights_checkpoint_bytes",
                &labels,
                revision,
                rank.checkpoint_bytes as f64,
            );
            self.set(
                "hlse_weights_derived_bytes",
                &labels,
                revision,
                rank.derived_bytes as f64,
            );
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

fn epoch_seconds(time: SystemTime) -> f64 {
    time.duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
}

fn seconds_between(from: SystemTime, to: SystemTime) -> f64 {
    to.duration_since(from)
        .unwrap_or(Duration::ZERO)
        .as_secs_f64()
}

/// One engine request of a compute response (a choice of it), recorded once when it ends.
pub(crate) struct Request {
    recorder: Recorder,
    replica: u32,
    scheduler: Option<u32>,
    arrived: SystemTime,
    trace: u64,
    queue: Option<f64>,
    cached_tokens: Option<usize>,
    first_output: Option<SystemTime>,
    recorded: bool,
}

impl Request {
    pub(crate) fn new(
        recorder: Recorder,
        (replica, scheduler): (u32, Option<u32>),
        arrived: SystemTime,
        trace: u64,
    ) -> Self {
        Self {
            recorder,
            replica,
            scheduler,
            arrived,
            trace,
            queue: None,
            cached_tokens: None,
            first_output: None,
            recorded: false,
        }
    }

    pub(crate) fn observe(&mut self, event: &Event) {
        match event {
            Event::Scheduled {
                queued_at,
                scheduled_at,
                cached_tokens,
            } => {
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

    pub(crate) fn end(&mut self, reason: &'static str) {
        self.record(reason, None);
    }

    pub(crate) fn checkpoint(&mut self) {
        self.recorded = true;
    }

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
            "hlse_requests_total",
            &with(&labels, "finish_reason", reason),
            revision,
            1.0,
        );

        let mut fields = Fields::new();
        if self.trace != 0 {
            fields.insert("request".to_owned(), self.trace.to_string().into());
        }
        fields.insert("arrival".to_owned(), epoch_seconds(self.arrived).into());
        fields.insert("finish_reason".to_owned(), reason.into());
        fields.insert(
            "latency".to_owned(),
            seconds_between(self.arrived, ended).into(),
        );
        if let Some((prompt_tokens, output_tokens)) = usage {
            recorder
                .inner
                .log
                .usage(prompt_tokens as u64, output_tokens as u64);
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

/// How many of the deployment's inference requests ended since its recorder was made, and how
/// many of them failed: what an update's trial reads its failure rate from.
#[derive(Debug, Default)]
pub(crate) struct Counters {
    ended: AtomicU64,
    failed: AtomicU64,
}

impl Counters {
    pub(crate) fn ended(&self, failed: bool) {
        self.ended.fetch_add(1, Ordering::Relaxed);
        if failed {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn counts(&self) -> (u64, u64) {
        (
            self.ended.load(Ordering::Relaxed),
            self.failed.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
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
    fn finished_requests_give_the_stats_line_their_tokens_and_throughput() {
        let recorder = recorder();
        let finish = |prompt_tokens, completion_tokens| {
            let mut request = Request::new(recorder.clone(), (0, Some(0)), SystemTime::now(), 0);
            request.observe(&Event::Finished {
                reason: FinishReason::Eos,
                stop_reason: None,
                prompt_tokens,
                completion_tokens,
            });
        };
        finish(100, 20);
        finish(300, 40);
        finish(200, 60);
        Request::new(recorder.clone(), (0, Some(0)), SystemTime::now(), 0).end("error");

        let line = recorder.log().take_line(4.0);
        assert_eq!((line.prompt_tokens, line.generation_tokens), (600, 120));
        assert_eq!(line.prompt_throughput, 150.0);
        assert_eq!(line.generation_throughput, 30.0);

        let next = recorder.log().take_line(4.0);
        assert_eq!((next.prompt_tokens, next.generation_tokens), (0, 0));
        assert_eq!(next.generation_throughput, 0.0);
    }

    #[test]
    fn a_schedulers_reports_become_its_epoch_labelled_series() {
        let recorder = recorder();
        let at = Scheduler {
            replica: 1,
            scheduler: 0,
            epoch: 2,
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
            .series("hlse_scheduler_admitted_requests_total")
            .label("replica", "1")
            .label("scheduler", "0")
            .label("epoch", "2")
            .revision(3)
            .window(span)
            .sum();
        assert_eq!(admitted, Some(7.0));

        let running = stats
            .series("hlse_scheduler_running_requests")
            .label("epoch", "2")
            .window(span)
            .last();
        assert_eq!(running, Some(6.0));

        let moved = stats
            .series("hlse_request_imports_total")
            .window(span)
            .sum();
        assert_eq!(moved, None);
    }

    #[test]
    fn conformance_reports_become_the_epochs_record_and_refusal_events() {
        use proto::request::wire::ConformanceRefusal;

        let report = |inputs, refused: Vec<ConformanceRefusal>| Conformance {
            checker: "device_model".to_owned(),
            inputs,
            refusals: refused.len() as u64,
            refused,
        };
        let unmap = ConformanceRefusal {
            operation: "unmap".to_owned(),
            rule: "Leased".to_owned(),
            input: "unmap range=addr:0x60000000".to_owned(),
        };
        let reading = |recorder: &Recorder, name| {
            recorder
                .store()
                .stats()
                .series(name)
                .label("replica", "1")
                .label("epoch", "4")
                .label("checker", "device_model")
                .revision(7)
                .window(Duration::from_secs(60))
                .max()
        };
        let refusals = |recorder: &Recorder| {
            recorder
                .store()
                .events()
                .kind(Kind::Log)
                .window(Duration::from_secs(60))
                .into_iter()
                .filter(|event| {
                    event
                        .labels
                        .get("source")
                        .is_some_and(|source| source == "conformance")
                })
                .collect::<Vec<_>>()
        };

        let target = recorder().target();
        target.conformance(1, 4, "host-a", &[report(40, Vec::new())]);
        assert_eq!(reading(&target, "hlse_conformance_inputs"), Some(40.0));
        assert_eq!(reading(&target, "hlse_conformance_refusals"), Some(0.0));

        target.conformance(1, 4, "host-a", &[report(42, vec![unmap.clone()])]);
        target.conformance(1, 4, "host-a", &[report(45, vec![unmap.clone()])]);
        assert_eq!(reading(&target, "hlse_conformance_inputs"), Some(45.0));
        assert_eq!(reading(&target, "hlse_conformance_refusals"), Some(1.0));
        let events = refusals(&target);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].labels["epoch"], "4");
        assert_eq!(events[0].labels["host"], "host-a");
        assert_eq!(events[0].fields["rule"], "Leased");
        assert_eq!(events[0].fields["input"], "unmap range=addr:0x60000000");

        // A second host reporting the same checker on the same replica/epoch emits its own
        // refusal log and keeps its own gauge series without overwriting `host-a`.
        target.conformance(1, 4, "host-b", &[report(99, vec![unmap.clone()])]);
        let multi_events = refusals(&target);
        assert_eq!(multi_events.len(), 2);
        assert!(multi_events.iter().any(|e| e.labels["host"] == "host-a"));
        assert!(multi_events.iter().any(|e| e.labels["host"] == "host-b"));
        assert_eq!(
            target
                .store()
                .stats()
                .series("hlse_conformance_inputs")
                .label("host", "host-a")
                .window(Duration::from_secs(60))
                .last(),
            Some(45.0)
        );
        assert_eq!(
            target
                .store()
                .stats()
                .series("hlse_conformance_inputs")
                .label("host", "host-b")
                .window(Duration::from_secs(60))
                .last(),
            Some(99.0)
        );

        let next = recorder().target();
        next.conformance(1, 4, "host-a", &[report(47, vec![unmap])]);
        assert_eq!(reading(&next, "hlse_conformance_inputs"), Some(47.0));
        assert_eq!(reading(&next, "hlse_conformance_refusals"), Some(1.0));
        assert_eq!(refusals(&next).len(), 1);
    }

    #[test]
    fn an_idle_schedulers_report_sets_the_queue_gauges_to_none() {
        let recorder = recorder();
        let at = Scheduler {
            replica: 0,
            scheduler: 0,
            epoch: 1,
        };
        let report = |running, waiting| SchedulerStats {
            revision: 1,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            ..SchedulerStats::default()
        };
        recorder.scheduler(at, &report(64, 3));
        recorder.scheduler(at, &report(0, 0));

        let stats = recorder.store().stats();
        let span = Duration::from_secs(60);
        for name in ["num_requests_running", "num_requests_waiting"] {
            let last = stats.series(name).window(span).last();
            assert_eq!(last, Some(0.0), "{name}");
        }
    }

    /// Overlapping predecessor and successor epochs own disjoint `(replica, scheduler, epoch)`
    /// partitions: during switchover their gauges sum cleanly across epochs, retiring the old
    /// epoch removes its live partition in O(1) without touching the new epoch, and historical
    /// SQL queries keep both epochs' buckets intact.
    #[test]
    fn overlapping_epochs_own_isolated_partitions_and_retire_in_o1() {
        let recorder = recorder();
        let old = recorder.target();
        let new = recorder.target();
        let replica1 = recorder.target();
        let at_e1 = Scheduler {
            replica: 0,
            scheduler: 0,
            epoch: 1,
        };
        let at_e2 = Scheduler {
            replica: 0,
            scheduler: 0,
            epoch: 2,
        };
        let at_r1 = Scheduler {
            replica: 1,
            scheduler: 0,
            epoch: 1,
        };
        let report = |revision, running, waiting, imports| SchedulerStats {
            revision,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            imports,
            ..SchedulerStats::default()
        };
        let exposed_sum = |name: &str, replica: &str| -> f64 {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            rows.iter()
                .filter(|row| row["name"] == name && row["labels"]["replica"] == replica)
                .filter_map(|row| row["value"].as_f64())
                .sum()
        };
        let exposed_epoch = |name: &str, replica: &str, epoch: &str| -> Option<f64> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            rows.iter()
                .find(|row| {
                    row["name"] == name
                        && row["labels"]["replica"] == replica
                        && row["labels"]["epoch"] == epoch
                })
                .and_then(|row| row["value"].as_f64())
        };

        old.scheduler(at_e1, &report(1, 16, 2, 10));
        replica1.scheduler(at_r1, &report(1, 8, 0, 5));
        assert_eq!(exposed_sum("num_requests_running", "0"), 16.0);
        assert_eq!(exposed_epoch("num_requests_running", "0", "1"), Some(16.0));
        assert_eq!(recorder.log().take_line(1.0).running, 24);

        // Successor comes up empty (`epoch=2`): sum stays 16, neither epoch overwrites the other.
        new.scheduler(at_e2, &report(2, 0, 0, 0));
        assert_eq!(exposed_sum("num_requests_running", "0"), 16.0);

        // Mid-drain split (6 on epoch 1, 10 on epoch 2).
        old.scheduler(at_e1, &report(1, 6, 0, 2));
        new.scheduler(at_e2, &report(2, 10, 1, 4));
        assert_eq!(exposed_sum("num_requests_running", "0"), 16.0);
        assert_eq!(exposed_epoch("num_requests_running", "0", "1"), Some(6.0));
        assert_eq!(exposed_epoch("num_requests_running", "0", "2"), Some(10.0));
        assert_eq!(recorder.log().take_line(1.0).running, 24);

        // Drain completes and old epoch retires atomically.
        old.scheduler(at_e1, &report(1, 0, 0, 0));
        new.scheduler(at_e2, &report(2, 16, 1, 3));
        old.retire();
        assert_eq!(exposed_epoch("num_requests_running", "0", "1"), None);
        assert_eq!(exposed_epoch("hlse_request_imports_total", "0", "1"), None);
        assert_eq!(exposed_epoch("num_requests_running", "0", "2"), Some(16.0));
        assert_eq!(
            exposed_epoch("hlse_request_imports_total", "0", "2"),
            Some(7.0)
        );
        assert_eq!(recorder.log().take_line(1.0).running, 24);

        // SQL history preserves both retired epoch 1 (12) and live epoch 2 (7) = 19.
        assert_eq!(
            recorder
                .store()
                .stats()
                .series("hlse_request_imports_total")
                .label("replica", "0")
                .window(Duration::from_secs(60))
                .sum(),
            Some(19.0)
        );

        new.retire();
        assert_eq!(exposed_epoch("num_requests_running", "0", "2"), None);
        assert_eq!(exposed_epoch("num_requests_running", "1", "1"), Some(8.0));
        assert_eq!(recorder.log().take_line(1.0).running, 8);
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
                epoch: 1,
            },
            &stats,
        );

        let view = recorder.store().stats();
        let span = Duration::from_secs(60);
        assert_eq!(
            view.series("hlse_scheduler_domain_calls_total")
                .label("domain", "decode")
                .label("status", "launched")
                .window(span)
                .sum(),
            Some(3.0)
        );
        assert_eq!(
            view.series("hlse_scheduler_domain_seconds_total")
                .label("phase", "device")
                .window(span)
                .sum(),
            Some(1.5)
        );
        assert_eq!(
            view.series("kernel_seconds")
                .label("kernel", "kernel::gemm")
                .label("replica", "0")
                .label("epoch", "1")
                .revision(1)
                .window(span)
                .count(),
            Some(2.0)
        );
        assert_eq!(
            view.series("hlse_kernel_launches_total")
                .label("op", "gemm")
                .label("kernel", "m128_n256")
                .window(span)
                .sum(),
            Some(96.0)
        );
        let experts = view
            .series("hlse_expert_tokens_total")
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
                view.series("hlse_replica_revision")
                    .label("replica", replica)
                    .window(span)
                    .last(),
                Some(9.0)
            );
        }
    }

    #[test]
    fn live_atomic_page_is_realtime_monotonic_and_never_double_counts_across_folds() {
        use proto::report::{PrefixCacheStats, live};
        use service::AtomicPage;

        let recorder = recorder();
        let target = recorder.target();
        let at = Scheduler {
            replica: 0,
            scheduler: 0,
            epoch: 1,
        };
        let engine_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
        let daemon_page =
            Arc::new(AtomicPage::open(&engine_page.descriptor().unwrap(), live::SLOTS).unwrap());
        target.attach_live_page(at, daemon_page);

        let exposed = |name: &str| -> Option<f64> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            rows.iter()
                .find(|row| {
                    row["name"] == name
                        && row["labels"]["replica"] == "0"
                        && row["labels"]["scheduler"] == "0"
                        && row["labels"]["epoch"] == "1"
                })
                .and_then(|row| row["value"].as_f64())
        };

        assert_eq!(exposed("hlse_spec_verify_committed_tokens_total"), None);
        engine_page.fetch_add(live::GENERATION_TOKENS, 42, Ordering::Release);
        engine_page.fetch_add(live::PROMPT_TOKENS, 128, Ordering::Release);
        engine_page.store(live::NUM_RUNNING_REQS, 12, Ordering::Release);
        engine_page.store(live::NUM_WAITING_REQS, 3, Ordering::Release);
        engine_page.store(live::BATCHES_IN_FLIGHT, 2, Ordering::Release);
        engine_page.store(live::STEPS, 9, Ordering::Release);
        engine_page.fetch_add(live::PREFIX_CACHE_HIT_TOKENS, 64, Ordering::Release);
        engine_page.fetch_add(live::PREFIX_CACHE_QUERIED_TOKENS, 120, Ordering::Release);
        engine_page.fetch_add(live::PREEMPTED_REQUESTS, 1, Ordering::Release);
        engine_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 18, Ordering::Release);
        engine_page.fetch_add(live::SPEC_VERIFY_ROWS, 5, Ordering::Release);
        engine_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 13, Ordering::Release);
        engine_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 20, Ordering::Release);

        assert_eq!(exposed("generation_tokens_total"), Some(42.0));
        assert_eq!(exposed("prompt_tokens_total"), Some(128.0));
        assert_eq!(exposed("num_requests_running"), Some(12.0));
        assert_eq!(exposed("hlse_scheduler_running_requests"), Some(12.0));
        assert_eq!(exposed("num_requests_waiting"), Some(3.0));
        assert_eq!(exposed("hlse_scheduler_batches_in_flight"), Some(2.0));
        assert_eq!(exposed("hlse_scheduler_steps_total"), Some(9.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(18.0)
        );

        let make_report =
            |gen_delta: u64,
             prompt_delta: u64,
             steps: u64,
             hits: u64,
             queries: u64,
             preempted: u64,
             spec: Option<(u64, u64, u64, u64)>| SchedulerStats {
                revision: 7,
                num_running_reqs: 12,
                num_waiting_reqs: 3,
                batches_in_flight: 2,
                steps,
                preempted_requests: preempted,
                prefix_cache_stats: PrefixCacheStats {
                    requests: 0,
                    queries,
                    hits,
                    ..PrefixCacheStats::default()
                },
                worker_forward_stats: spec.map(|(committed, rows, accepted, drafts)| {
                    ForwardStats {
                        spec_verify_committed_tokens: committed,
                        spec_verify_rows: rows,
                        spec_verify_accepted_tokens: accepted,
                        spec_verify_draft_tokens: drafts,
                        spec_verify_rejected_tokens: drafts.saturating_sub(accepted),
                        ..ForwardStats::default()
                    }
                }),
                samples: vec![
                    Sample {
                        kind: 0,
                        name: "prompt_tokens_total".to_owned(),
                        labels: Default::default(),
                        value: prompt_delta as f64,
                    },
                    Sample {
                        kind: 0,
                        name: "generation_tokens_total".to_owned(),
                        labels: Default::default(),
                        value: gen_delta as f64,
                    },
                ],
                ..SchedulerStats::default()
            };
        target.scheduler(
            at,
            &make_report(42, 128, 9, 64, 120, 1, Some((18, 5, 13, 20))),
        );
        assert_eq!(exposed("generation_tokens_total"), Some(42.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(18.0)
        );

        // Concurrent increments + folds + scrapes stay monotonic with zero double-counting.
        let done = Arc::new(AtomicBool::new(false));
        let rounds = 40_u64;
        let tokens_per_round = 25_u64;
        std::thread::scope(|scope| {
            let scraper_store = recorder.store().clone();
            let scraper_page = Arc::clone(&engine_page);
            let scraper_done = Arc::clone(&done);
            let scraper = scope.spawn(move || {
                let mut prev_gen = 42.0_f64;
                while !scraper_done.load(Ordering::Acquire) {
                    let rows: Vec<serde_json::Value> =
                        serde_json::from_slice(&scraper_store.prometheus_snapshot_json()).unwrap();
                    let upper_gen =
                        scraper_page.load(live::GENERATION_TOKENS, Ordering::Acquire) as f64;
                    if let Some(cur) = rows
                        .iter()
                        .find(|row| {
                            row["name"] == "generation_tokens_total"
                                && row["labels"]["replica"] == "0"
                                && row["labels"]["scheduler"] == "0"
                                && row["labels"]["epoch"] == "1"
                        })
                        .and_then(|row| row["value"].as_f64())
                    {
                        assert!(cur >= prev_gen, "regressed: {prev_gen} -> {cur}");
                        assert!(cur <= upper_gen, "double-counted: {cur} > {upper_gen}");
                        prev_gen = cur;
                    }
                }
            });

            for round in 1..=rounds {
                engine_page.fetch_add(live::GENERATION_TOKENS, tokens_per_round, Ordering::Release);
                engine_page.store(live::STEPS, 9 + round, Ordering::Release);
                target.scheduler(
                    at,
                    &make_report(tokens_per_round, 0, 9 + round, 0, 0, 0, None),
                );
            }
            done.store(true, Ordering::Release);
            scraper.join().unwrap();
        });

        let expected_gen = 42.0 + (rounds * tokens_per_round) as f64;
        assert_eq!(exposed("generation_tokens_total"), Some(expected_gen));
        assert_eq!(
            recorder
                .store()
                .stats()
                .series("generation_tokens_total")
                .label("replica", "0")
                .label("scheduler", "0")
                .label("epoch", "1")
                .window(Duration::from_secs(60))
                .sum(),
            Some(expected_gen)
        );

        // Late-attach path: attaching `AtomicPage` after earlier `Output::Stats` reports switches
        // `/metrics` cleanly onto the authoritative `AtomicPage` without double-counting.
        let late = recorder.target();
        let at1 = Scheduler {
            replica: 1,
            scheduler: 0,
            epoch: 2,
        };
        let late_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
        late_page.fetch_add(live::GENERATION_TOKENS, 50, Ordering::Release);
        late.scheduler(at1, &make_report(50, 0, 0, 0, 0, 0, None));
        let late_daemon =
            Arc::new(AtomicPage::open(&late_page.descriptor().unwrap(), live::SLOTS).unwrap());
        late.attach_live_page(at1, late_daemon);
        late_page.fetch_add(live::GENERATION_TOKENS, 15, Ordering::Release);
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
        let late_val = rows
            .iter()
            .find(|row| {
                row["name"] == "generation_tokens_total"
                    && row["labels"]["replica"] == "1"
                    && row["labels"]["scheduler"] == "0"
                    && row["labels"]["epoch"] == "2"
            })
            .and_then(|row| row["value"].as_f64());
        assert_eq!(late_val, Some(65.0));

        // Retiring both targets clears every live page series from `/metrics`.
        target.retire();
        late.retire();
        assert_eq!(exposed("generation_tokens_total"), None);
        assert_eq!(exposed("num_requests_running"), None);
    }
}
