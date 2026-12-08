//! The deployment's writers of the observation store: what its engines report, what its
//! processes entered, and which revision it runs.
//!
//! The daemon itself executes no wasm probes; probe samples reported by
//! engine schedulers (`SchedulerStats::samples`) are stored directly as time series.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, SystemTime};

use proto::admin::{ManagedProcess, Rates};
use proto::report::{DomainSchedulerStats, ForwardStats, Sample, SchedulerStats};
use proto::request::wire::{Conformance, DeviceMemory, WeightLoad};
use proto::request::{Event, FinishReason};
use tracing::warn;

use super::log::StatsLog;
use super::{Error, Fields, Kind, Labels, Store};

/// The deployment's writer of the observation store; clones share one recorder.
#[derive(Clone)]
pub(crate) struct Recorder {
    inner: Arc<Shared>,
    /// Unique identifier of this writer (`0` for the deployment's root recorder, positive for
    /// each engine target created via [`Self::target`]). Used to aggregate per-engine queue
    /// gauges across overlapping predecessor/successor engines on the same `(replica, scheduler)`.
    target_id: u64,
    /// The series an engine's reports wrote through this recorder, which [`Self::retire`] marks
    /// stale once the engine ended; `None` for the deployment's own writer ([`Self::target`]).
    reported: Option<Arc<std::sync::Mutex<Reported>>>,
}

/// Queue occupancy last reported by one engine target for a `(replica, scheduler)` slot.
#[derive(Clone, Default)]
struct QueueOccupancy {
    running: u64,
    waiting: u64,
    queued_tokens: u64,
    revision: u64,
    /// Weak handle to the owning target's [`Reported`] record so a retiring peer that re-emits
    /// surviving summed gauges advances the surviving targets' `last` timestamp, allowing their
    /// own future [`Recorder::retire`] to mark the re-emitted series stale even without another
    /// intervening report.
    reported: Option<Weak<std::sync::Mutex<Reported>>>,
}

/// What one engine reported: the metrics it wrote, the `replica` label values of its series,
/// and when it last wrote. Its series are the series of those metrics labelled with those
/// replicas, as no other engine's or the leader's writes are.
#[derive(Default)]
struct Reported {
    names: std::collections::BTreeSet<String>,
    replicas: std::collections::BTreeSet<String>,
    schedulers: std::collections::BTreeSet<Scheduler>,
    last: Option<SystemTime>,
    /// How many of each checker's kept refusals this target appended as events, by epoch and
    /// checker: an engine states every kept refusal in each report ([`Recorder::conformance`]).
    stated: std::collections::BTreeMap<(u64, String), usize>,
}

struct Shared {
    store: Store,
    /// The revision the deployment serves: the one the last change converged to.
    revision: Arc<AtomicU64>,
    /// Monotonic counter assigning a unique ID to each engine target created by [`Recorder::target`].
    next_target: AtomicU64,
    /// Per-`(replica, scheduler)` live queue occupancy keyed by `target_id`, summed when writing
    /// `num_requests_running`, `num_requests_waiting`, `hlse_scheduler_running_requests`,
    /// `hlse_scheduler_waiting_requests`, and `hlse_scheduler_queued_prompt_tokens` so overlapping
    /// draining and serving engines never overwrite each other's gauges during hot switchovers.
    scheduler_queues: std::sync::Mutex<
        std::collections::BTreeMap<Scheduler, std::collections::BTreeMap<u64, QueueOccupancy>>,
    >,
    /// What the statistics log line states.
    log: StatsLog,
    /// The names of the metrics probes wrote, reported by engine schedulers.
    probed: Arc<std::sync::Mutex<std::collections::BTreeSet<String>>>,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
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
                next_target: AtomicU64::new(1),
                scheduler_queues: std::sync::Mutex::new(std::collections::BTreeMap::new()),
                log: StatsLog::default(),
                probed: Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new())),
                requests: Counters::default(),
            }),
            target_id: 0,
            reported: None,
        }
    }

    /// The deployment's inference requests that ended, and those of them that failed
    /// ([`Counters`]).
    pub(crate) fn requests(&self) -> &Counters {
        &self.inner.requests
    }

    /// The writer of one engine's reports, a Prometheus target of the deployment's: it records
    /// what this recorder records and keeps which series the engine's reports wrote, which
    /// [`Self::retire`] marks stale once the engine ended.
    pub(crate) fn target(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            target_id: self.inner.next_target.fetch_add(1, Ordering::Relaxed),
            reported: Some(Arc::default()),
        }
    }

    /// Marks stale the series this target's engine reported ([`Self::target`]), as a Prometheus
    /// server marks a gone target's series: once the engine ended, its gauges, counters and
    /// histograms leave `/metrics` and keep their history. A series another engine of the same
    /// replica wrote after this one's last report is that engine's, and stays. If another live
    /// engine target still reports on the same `(replica, scheduler)`, removes this target's
    /// queue contribution and immediately refreshes the summed queue gauges so they stay live
    /// without oscillating to zero. Does nothing for the deployment's own writer.
    pub(crate) fn retire(&self) {
        let Some(reported) = &self.reported else {
            return;
        };
        let reported = std::mem::take(&mut *service::lock(reported));

        // Remove this target's per-scheduler queue contribution and snapshot any surviving
        // targets' summed queue gauges so we can refresh them after `mark_stale`.
        let mut surviving = Vec::new();
        {
            let mut queues = service::lock(&self.inner.scheduler_queues);
            for at in &reported.schedulers {
                let mut remove_slot = false;
                if let Some(by_target) = queues.get_mut(at) {
                    by_target.remove(&self.target_id);
                    if by_target.is_empty() {
                        remove_slot = true;
                    } else {
                        let mut running = 0_u64;
                        let mut waiting = 0_u64;
                        let mut queued = 0_u64;
                        let mut revision = 0_u64;
                        let mut peers = Vec::with_capacity(by_target.len());
                        for occ in by_target.values() {
                            running = running.saturating_add(occ.running);
                            waiting = waiting.saturating_add(occ.waiting);
                            queued = queued.saturating_add(occ.queued_tokens);
                            revision = revision.max(occ.revision);
                            if let Some(peer) = &occ.reported {
                                peers.push(Weak::clone(peer));
                            }
                        }
                        surviving.push((*at, running, waiting, queued, revision, peers));
                    }
                }
                if remove_slot {
                    queues.remove(at);
                }
            }
        }

        if let Some(last) = reported.last {
            // A series whose latest write is at or before the engine's last one is the engine's.
            let before = last + Duration::from_nanos(1);
            let replicas = &reported.replicas;
            for name in &reported.names {
                self.inner.store.mark_stale(name, before, |labels| {
                    labels
                        .get("replica")
                        .is_some_and(|replica| replicas.contains(replica))
                });
            }
        }

        // Re-emit summed queue gauges for any `(replica, scheduler)` where another engine target
        // is still active, keeping their series live even if the retiring engine wrote last.
        for (at, running, waiting, queued, revision, peers) in surviving {
            let labels = at.labels();
            for (name, value) in [
                ("num_requests_running", running as f64),
                ("num_requests_waiting", waiting as f64),
                ("hlse_scheduler_running_requests", running as f64),
                ("hlse_scheduler_waiting_requests", waiting as f64),
                ("hlse_scheduler_queued_prompt_tokens", queued as f64),
            ] {
                written(name, self.inner.store.set(name, &labels, revision, value));
            }
            let refreshed_at = self.inner.store.now();
            for peer in peers {
                if let Some(peer_reported) = peer.upgrade() {
                    let mut guard = service::lock(&peer_reported);
                    guard.last = Some(match guard.last {
                        Some(prev) => prev.max(refreshed_at),
                        None => refreshed_at,
                    });
                }
            }
        }
    }

    /// Notes that this target wrote the metric `name` under `labels`, now.
    fn note(&self, name: &str, labels: &Labels) {
        let Some(reported) = &self.reported else {
            return;
        };
        let mut reported = service::lock(reported);
        if !reported.names.contains(name) {
            reported.names.insert(name.to_owned());
        }
        if let Some(replica) = labels.get("replica")
            && !reported.replicas.contains(replica)
        {
            reported.replicas.insert(replica.clone());
        }
        reported.last = Some(self.inner.store.now());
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
            self.set("hlse_replica_revision", &labels, revision, revision as f64);
        }
    }

    fn add(&self, name: &str, labels: &Labels, revision: u64, delta: f64) {
        if delta > 0.0 {
            written(name, self.inner.store.add(name, labels, revision, delta));
            self.note(name, labels);
        }
    }

    fn set(&self, name: &str, labels: &Labels, revision: u64, value: f64) {
        written(name, self.inner.store.set(name, labels, revision, value));
        self.note(name, labels);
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
        for sample in samples {
            self.note(&sample.name, labels);
        }
    }

    /// Records one scheduler's interval report under where it was measured.
    pub(crate) fn scheduler(&self, at: Scheduler, stats: &SchedulerStats) {
        let labels = at.labels();
        let revision = stats.revision;
        self.samples(&labels, revision, &stats.samples);
        let seconds = |us: u64| us as f64 * 1e-6;

        // Track queue occupancy per active engine target and sum across concurrent targets on
        // the same `(replica, scheduler)` so overlapping predecessor and successor engines during
        // hot switchovers report `old + new` continuously instead of oscillating between `0` and
        // `N`. Write the summed queue gauges under the highest active revision on `at` so
        // concurrent cross-revision targets update a single active bucket cleanly.
        if let Some(reported) = &self.reported {
            service::lock(reported).schedulers.insert(at);
        }
        let (total_running, total_waiting, total_queued, queue_revision) = {
            let mut queues = service::lock(&self.inner.scheduler_queues);
            let by_target = queues.entry(at).or_default();
            by_target.insert(
                self.target_id,
                QueueOccupancy {
                    running: stats.num_running_reqs,
                    waiting: stats.num_waiting_reqs,
                    queued_tokens: stats.queued_tokens,
                    revision,
                    reported: self.reported.as_ref().map(Arc::downgrade),
                },
            );
            by_target
                .values()
                .fold((0_u64, 0_u64, 0_u64, 0_u64), |(r, w, q, rev), occ| {
                    (
                        r.saturating_add(occ.running),
                        w.saturating_add(occ.waiting),
                        q.saturating_add(occ.queued_tokens),
                        rev.max(occ.revision),
                    )
                })
        };
        self.inner.log.scheduler(
            at.replica,
            at.scheduler,
            total_running,
            total_waiting,
            stats,
        );

        // vLLM's queue gauges (`vllm/v1/metrics/loggers.py`, without the `vllm:` prefix) state
        // the scheduler as its report leaves, as the `hlse_` ones do: a report leaves every
        // period whether or not a step ran, so an idle scheduler reads none running.
        for (name, value) in [
            ("num_requests_running", total_running as f64),
            ("num_requests_waiting", total_waiting as f64),
            ("hlse_scheduler_running_requests", total_running as f64),
            ("hlse_scheduler_waiting_requests", total_waiting as f64),
            ("hlse_scheduler_queued_prompt_tokens", total_queued as f64),
        ] {
            self.set(name, &labels, queue_revision, value);
        }
        for (name, value) in [
            ("hlse_kv_cache_usage_ratio", stats.prefix_cache_usage),
            (
                "hlse_scheduler_queue_wait_max_seconds",
                seconds(stats.max_queue_wait_us),
            ),
        ] {
            self.set(name, &labels, revision, value);
        }
        for (tier, pages) in [("device", stats.device_pages), ("host", stats.host_pages)] {
            let mut labels = labels.clone();
            labels.insert("tier".to_owned(), tier.to_owned());
            self.set(
                "hlse_kv_cache_used_pages",
                &labels,
                revision,
                pages.used as f64,
            );
            self.set(
                "hlse_kv_cache_pages",
                &labels,
                revision,
                pages.capacity as f64,
            );
            self.set(
                "hlse_kv_cache_reclaimable_pages",
                &labels,
                revision,
                pages.reclaimable as f64,
            );
        }

        let cache = &stats.prefix_cache_stats;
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
                "hlse_prefix_cache_queried_tokens_total",
                cache.base.queries as f64,
            ),
            ("hlse_prefix_cache_hit_tokens_total", cache.base.hits as f64),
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
                "hlse_scheduler_preempted_requests_total",
                stats.preempted_requests as f64,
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
            self.worker(&labels, revision, worker);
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

    fn worker(&self, labels: &Labels, revision: u64, worker: &ForwardStats) {
        let seconds = |us: u64| us as f64 * 1e-6;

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
                "hlse_spec_verify_rows_total",
                worker.spec_verify_rows as f64,
            ),
            (
                "hlse_spec_verify_draft_tokens_total",
                worker.spec_verify_draft_tokens as f64,
            ),
            (
                "hlse_spec_verify_accepted_tokens_total",
                worker.spec_verify_accepted_tokens as f64,
            ),
            (
                "hlse_spec_verify_rejected_tokens_total",
                worker.spec_verify_rejected_tokens as f64,
            ),
            (
                "hlse_spec_verify_committed_tokens_total",
                worker.spec_verify_committed_tokens as f64,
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
                        .record_counters_batch("hlse_expert_tokens_total", revision, &batch)
                {
                    tracing::warn!(
                        metric = "hlse_expert_tokens_total",
                        %error,
                        "a batch of expert token observations was refused"
                    );
                }
                self.note("hlse_expert_tokens_total", labels);
            }
        }
        for (call, &count) in &worker.blocking_calls {
            let mut at = with(labels, "thread", &call.thread);
            at.insert("call".to_owned(), call.call.clone());
            self.add("hlse_blocking_calls_total", &at, revision, count as f64);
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
            "hlse_schedule_refusals_total",
            &labels,
            self.revision(),
            refusals as f64,
        );
    }

    /// Records what each checker of the device interface engine `replica`'s main process runs
    /// found since the process started, the epoch's record of it: the operations it checked as
    /// the gauge `hlse_conformance_inputs` and those it refused as `hlse_conformance_refusals`,
    /// labelled by replica, epoch and checker, and each refused operation it kept as a `log`
    /// event of source `conformance` naming the operation, the rule it broke and the operation's
    /// fields.
    ///
    /// An engine states its checkers' whole record in every report, once a `report_period`, so
    /// both gauges are written in every report, at zero as well, and stand at the record's totals
    /// while the engine serves: a gate reads the newest reading, whatever the store kept before
    /// it, and a daemon's next image, whose store starts empty, holds the record again after the
    /// engine's next report. Each kept refusal is appended once per target: this target notes how
    /// many of a checker's it appended, and a target of the next image appends them again into its
    /// own store.
    ///
    /// The `epoch` label tells an update's target engines apart from the engines they replace,
    /// which report under the same replica and, until the update commits, the same revision.
    pub(crate) fn conformance(&self, replica: u32, epoch: u64, checked: &[Conformance]) {
        let revision = self.revision();
        for checker in checked {
            let labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("epoch".to_owned(), epoch.to_string()),
                ("checker".to_owned(), checker.checker.clone()),
            ]
            .into();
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

            // The refusals kept that this target has not appended yet; the deployment's own
            // writer, which no engine reports through, notes none.
            let stated = self.reported.as_ref().map_or(0, |reported| {
                let mut reported = service::lock(reported);
                let stated = reported
                    .stated
                    .entry((epoch, checker.checker.clone()))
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
    /// of them that failed, to the trial's counters (`hlse::controller::TRIAL_REQUESTS_ENDED`,
    /// `TRIAL_REQUESTS_FAILED`), which the trial controller reads over the trial.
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
    /// replica `replica`: its average step and, when its interval is known, its throughput
    /// (`hlse::controller::TRIAL_STEP_SECONDS`, `TRIAL_TOKENS_PER_SECOND`), each observed
    /// beside the replica's `kept` rates before the switch when it has them
    /// (`TRIAL_KEPT_STEP_SECONDS`, `TRIAL_KEPT_TOKENS_PER_SECOND`), so that any window of the
    /// series pairs the target's readings with the baselines of the same replicas.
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

    pub(crate) fn memory(&self, replica: u32, devices: &[DeviceMemory]) {
        let revision = self.revision();
        for device in devices {
            let labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("device".to_owned(), device.device.to_string()),
            ]
            .into();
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

    /// Records where each rank of replica `replica`'s main process took its weights from since
    /// it started: `hlse_weights_checkpoint_bytes`, the bytes its loads read from the
    /// checkpoint, and `hlse_weights_derived_bytes`, the bytes the Storage Server derived on
    /// its GPU from copies the host's GPUs retain, each labelled by replica, rank and device.
    pub(crate) fn weights(&self, replica: u32, ranks: &[WeightLoad]) {
        let revision = self.revision();
        for rank in ranks {
            let labels: Labels = [
                ("replica".to_owned(), replica.to_string()),
                ("rank".to_owned(), rank.rank.to_string()),
                ("device".to_owned(), rank.device.to_string()),
            ]
            .into();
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
/// `request` event and its count in `hlse_requests_total` under its finish reason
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
    /// The trace id its spans name, 0 for a request nothing traces.
    trace: u64,
    /// Its time in the engine's waiting queue at its first admission, in seconds.
    queue: Option<f64>,
    /// The prompt tokens its last admission found cached.
    cached_tokens: Option<usize>,
    /// When the daemon received its first output (a token or an artifact).
    first_output: Option<SystemTime>,
    recorded: bool,
}

impl Request {
    /// The record of a request of trace id `trace` served by `scheduler` of replica `replica`,
    /// whose response arrived at `arrived`.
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
    pub(crate) fn checkpoint(&mut self) {
        self.recorded = true;
    }

    /// Writes the request's `request` event and counts it in `hlse_requests_total`, once;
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
            "hlse_requests_total",
            &with(&labels, "finish_reason", reason),
            revision,
            1.0,
        );

        let mut fields = Fields::new();
        // The trace id, as a span of the request states it, which joins the request to its spans.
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

/// How many of the deployment's inference requests ended since its recorder was made, and how
/// many of them failed: what an update's trial reads its failure rate from.
///
/// An inference request is one its handler turned into a computation: a compute response (a
/// completion, an embedding, a synchronous video) or the creation of a background job. It is
/// counted once, when its response ended or could not go on, whether it was computed, shed at
/// the deployment's concurrency bound, refused or timed out. A request on the client listener
/// whose handler failed before it answered is counted as a failed one, since what it asked is
/// unknown and the API failed it. Everything a handler answers itself without computing (the
/// metrics, the model list, a client error, an operation on the job records) and every request
/// of the admin listener is not an inference request and is not counted.
#[derive(Debug, Default)]
pub(crate) struct Counters {
    ended: AtomicU64,
    failed: AtomicU64,
}

impl Counters {
    /// Counts one inference request that ended, as failed when `failed` is true.
    pub(crate) fn ended(&self, failed: bool) {
        self.ended.fetch_add(1, Ordering::Relaxed);
        if failed {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The inference requests that ended so far, and those of them that failed.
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

    /// The requests that finished in an interval give the statistics log's line of it their
    /// prompt and generated tokens, and those tokens over the interval's seconds; a request that
    /// ended without finishing adds none, and the next interval starts from none.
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
        // A request whose response failed before the engine finished it reports no usage.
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
            .series("hlse_scheduler_admitted_requests_total")
            .label("replica", "1")
            .label("scheduler", "0")
            .revision(3)
            .window(span)
            .sum();
        assert_eq!(admitted, Some(7.0));

        let running = stats
            .series("hlse_scheduler_running_requests")
            .window(span)
            .last();
        assert_eq!(running, Some(6.0));

        let moved = stats
            .series("hlse_request_imports_total")
            .window(span)
            .sum();
        assert_eq!(moved, None);
    }

    /// A checker's reports, each stating its record since the engine process started, become
    /// gauges of the operations it checked and refused, labelled by replica, epoch and checker,
    /// written at zero as well; each refusal it kept becomes one `log` event of source
    /// `conformance` naming the operation, the rule and the operation's fields, however many
    /// reports state it; and a target of a daemon's next image, whose store starts empty, holds
    /// the whole record after the engine's next report.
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

        // A checker that refused nothing stands at zero refusals.
        let target = recorder().target();
        target.conformance(1, 4, &[report(40, Vec::new())]);
        assert_eq!(reading(&target, "hlse_conformance_inputs"), Some(40.0));
        assert_eq!(reading(&target, "hlse_conformance_refusals"), Some(0.0));

        // Two reports state the same kept refusal; it is one event.
        target.conformance(1, 4, &[report(42, vec![unmap.clone()])]);
        target.conformance(1, 4, &[report(45, vec![unmap.clone()])]);
        assert_eq!(reading(&target, "hlse_conformance_inputs"), Some(45.0));
        assert_eq!(reading(&target, "hlse_conformance_refusals"), Some(1.0));
        let events = refusals(&target);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].labels["epoch"], "4");
        assert_eq!(events[0].fields["rule"], "Leased");
        assert_eq!(events[0].fields["input"], "unmap range=addr:0x60000000");

        // The next image's store starts empty; the engine's next report restores the record.
        let next = recorder().target();
        next.conformance(1, 4, &[report(47, vec![unmap])]);
        assert_eq!(reading(&next, "hlse_conformance_inputs"), Some(47.0));
        assert_eq!(reading(&next, "hlse_conformance_refusals"), Some(1.0));
        assert_eq!(refusals(&next).len(), 1);
    }

    /// vLLM's queue gauges read the scheduler as its last report states it: a report of an idle
    /// scheduler, which no step precedes, sets them to none running and none waiting, not to the
    /// queue of the last step it took.
    #[test]
    fn an_idle_schedulers_report_sets_the_queue_gauges_to_none() {
        let recorder = recorder();
        let at = Scheduler {
            replica: 0,
            scheduler: 0,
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

    /// Overlapping predecessor and successor engine targets reporting on the same
    /// `(replica, scheduler)` during a hot switchover sum their `running`/`waiting` gauges so
    /// both `/metrics` and `Store::stats()` stay continuous at `old + new` instead of oscillating
    /// between `0` and `16` (or double-counting across revisions), and retiring the draining
    /// predecessor drops only its own contribution while keeping the successor's live series
    /// intact until the successor itself retires.
    #[test]
    fn overlapping_engine_targets_sum_queue_gauges_across_switchover_and_retire() {
        struct Manual(std::sync::Mutex<SystemTime>);
        impl crate::observation::Clock for Manual {
            fn now(&self) -> SystemTime {
                *service::lock(&self.0)
            }
        }

        let origin = SystemTime::UNIX_EPOCH + Duration::from_secs(86_400);
        let clock = Arc::new(Manual(std::sync::Mutex::new(origin)));
        let tick = |secs: u64| {
            *service::lock(&clock.0) = origin + Duration::from_secs(secs);
        };
        let store = Store::new(
            Arc::clone(&clock) as Arc<dyn crate::observation::Clock>,
            Retention::default(),
        )
        .unwrap();
        let recorder = Recorder::new(store, 1);
        let old = recorder.target();
        let new = recorder.target();
        let replica1 = recorder.target();
        let at0 = Scheduler {
            replica: 0,
            scheduler: 0,
        };
        let at1 = Scheduler {
            replica: 1,
            scheduler: 0,
        };
        let report = |revision, running, waiting| SchedulerStats {
            revision,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            ..SchedulerStats::default()
        };
        let latest = |name: &str, replica: &str| {
            recorder
                .store()
                .stats()
                .series(name)
                .label("replica", replica)
                .label("scheduler", "0")
                .window(Duration::from_secs(60))
                .last()
        };
        let exposed = |name: &str, replica: &str| -> Option<f64> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            rows.iter()
                .find(|row| {
                    row["name"] == name
                        && row["labels"]["replica"] == replica
                        && row["labels"]["scheduler"] == "0"
                })
                .and_then(|row| row["value"].as_f64())
        };

        // Steady state on predecessor (rev 1) + second replica: 16 on r0, 8 on r1.
        tick(1);
        old.scheduler(at0, &report(1, 16, 2));
        replica1.scheduler(at1, &report(1, 8, 0));
        assert_eq!(latest("num_requests_running", "0"), Some(16.0));
        assert_eq!(exposed("num_requests_running", "0"), Some(16.0));
        assert_eq!(latest("hlse_scheduler_running_requests", "0"), Some(16.0));
        assert_eq!(latest("num_requests_waiting", "0"), Some(2.0));
        // Distinct replicas still sum across label sets (16 + 8 = 24).
        assert_eq!(
            recorder
                .store()
                .stats()
                .series("num_requests_running")
                .window(Duration::from_secs(60))
                .last(),
            Some(24.0)
        );

        // Successor comes up empty (rev 2, 0 running) before migration: gauge stays 16 in both
        // `/metrics` and `stats()`, never dipping to 0 or double-counting to 32.
        tick(2);
        new.scheduler(at0, &report(2, 0, 0));
        assert_eq!(latest("num_requests_running", "0"), Some(16.0));
        assert_eq!(exposed("num_requests_running", "0"), Some(16.0));
        assert_eq!(latest("hlse_scheduler_running_requests", "0"), Some(16.0));
        assert_eq!(exposed("hlse_scheduler_running_requests", "0"), Some(16.0));
        assert_eq!(latest("num_requests_waiting", "0"), Some(2.0));
        assert_eq!(
            recorder
                .store()
                .stats()
                .series("num_requests_running")
                .window(Duration::from_secs(60))
                .last(),
            Some(24.0)
        );

        // Mid-drain split (6 on old, 10 on new) and full handoff (0 on old, 16 on new): both
        // interleaved report orders stay constant at 16, including in `StatsLog`.
        tick(3);
        old.scheduler(at0, &report(1, 6, 0));
        new.scheduler(at0, &report(2, 10, 1));
        assert_eq!(latest("num_requests_running", "0"), Some(16.0));
        assert_eq!(exposed("num_requests_running", "0"), Some(16.0));
        assert_eq!(latest("num_requests_waiting", "0"), Some(1.0));

        tick(4);
        new.scheduler(at0, &report(2, 16, 1));
        tick(5);
        old.scheduler(at0, &report(1, 0, 0));
        assert_eq!(latest("num_requests_running", "0"), Some(16.0));
        assert_eq!(exposed("num_requests_running", "0"), Some(16.0));
        assert_eq!(latest("hlse_scheduler_running_requests", "0"), Some(16.0));
        assert_eq!(latest("num_requests_waiting", "0"), Some(1.0));
        let log_line = recorder.log().take_line(1.0);
        assert_eq!(log_line.running, 24);
        assert_eq!(log_line.waiting, 1);

        // Retiring the old engine at t=6 (after it wrote last at t=5) drops only its contribution
        // and preserves the surviving successor's live series in `/metrics`.
        tick(6);
        old.retire();
        assert_eq!(latest("num_requests_running", "0"), Some(16.0));
        assert_eq!(exposed("num_requests_running", "0"), Some(16.0));
        assert_eq!(exposed("hlse_scheduler_running_requests", "0"), Some(16.0));
        assert_eq!(exposed("num_requests_waiting", "0"), Some(1.0));

        // Retiring the surviving successor at t=7 with no intervening report still removes
        // replica 0's re-emitted queue series cleanly from `/metrics`, leaving replica 1 intact.
        tick(7);
        new.retire();
        assert_eq!(exposed("num_requests_running", "0"), None);
        assert_eq!(exposed("hlse_scheduler_running_requests", "0"), None);
        assert_eq!(exposed("num_requests_running", "1"), Some(8.0));

        // Same-revision switchover (e.g. live resharding): predecessor and successor share rev 2.
        let same_old = recorder.target();
        let same_new = recorder.target();
        tick(8);
        same_old.scheduler(at0, &report(2, 12, 3));
        tick(9);
        same_new.scheduler(at0, &report(2, 0, 0));
        assert_eq!(exposed("num_requests_running", "0"), Some(12.0));
        assert_eq!(latest("num_requests_running", "0"), Some(12.0));
        tick(10);
        same_new.scheduler(at0, &report(2, 12, 3));
        same_old.scheduler(at0, &report(2, 0, 0));
        assert_eq!(exposed("num_requests_running", "0"), Some(12.0));
        tick(11);
        same_old.retire();
        assert_eq!(exposed("num_requests_running", "0"), Some(12.0));
        tick(12);
        same_new.retire();
        assert_eq!(exposed("num_requests_running", "0"), None);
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
}
