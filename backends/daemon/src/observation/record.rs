//! The deployment's writers of the observation store: what its engines report, what its
//! processes entered, and which revision it runs.
//!
//! The daemon itself executes no wasm probes; probe samples reported by
//! engine schedulers (`SchedulerStats::samples`) are stored directly as time series.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, SystemTime};

use arc_swap::ArcSwap;
use proto::admin::{ManagedProcess, Rates};
use proto::report::{DomainSchedulerStats, ForwardStats, Sample, SchedulerStats};
use proto::request::wire::{Conformance, DeviceMemory, WeightLoad};
use proto::request::{Event, FinishReason};
use tracing::warn;

use super::core::{LIVE_COUNTER_COUNT, LIVE_COUNTERS, live_counter_index, nanos};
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
    reported: Option<Arc<Reported>>,
}

/// Queue occupancy and live-counter bookkeeping for one engine target on a `(replica, scheduler)`
/// slot. All hot-path fields are atomic so steady-state `Recorder::scheduler` calls never take a
/// mutex.
struct QueueOccupancy {
    running: AtomicU64,
    waiting: AtomicU64,
    queued_tokens: AtomicU64,
    batches_in_flight: AtomicU64,
    revision: AtomicU64,
    /// Last lifetime `SchedulerStats::steps` reported by this target, turning cumulative `steps`
    /// into exact interval deltas for `hlse_scheduler_steps_total`.
    last_steps: AtomicU64,
    /// Whether this target currently owns a local [`service::AtomicPage`] on this scheduler slot.
    has_live_page: AtomicBool,
    /// Counter totals folded into `LiveTable` by this target before any `AtomicPage` attached,
    /// drained into `LiveTarget::offset` if a live page attaches later.
    pre_attach: [AtomicU64; LIVE_COUNTER_COUNT],
    /// Weak handle to the owning target's [`Reported`] record so a retiring peer that re-emits
    /// surviving summed gauges advances surviving targets' `last_ns` atomically without taking a
    /// lock.
    reported: Option<Weak<Reported>>,
}

impl QueueOccupancy {
    fn new(reported: Option<Weak<Reported>>) -> Self {
        Self {
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            queued_tokens: AtomicU64::new(0),
            batches_in_flight: AtomicU64::new(0),
            revision: AtomicU64::new(0),
            last_steps: AtomicU64::new(0),
            has_live_page: AtomicBool::new(false),
            pre_attach: std::array::from_fn(|_| AtomicU64::new(0)),
            reported,
        }
    }

    fn snapshot_pre_attach(&self) -> [u64; LIVE_COUNTER_COUNT] {
        std::array::from_fn(|idx| self.pre_attach[idx].load(Ordering::Acquire))
    }
}

/// Immutable set of metric names, replicas, and inherited counter ownership tracked for one
/// engine target; read wait-free on every `Recorder::note` via `ArcSwap`.
#[derive(Clone, Default)]
struct ReportedSet {
    names: BTreeSet<String>,
    replicas: BTreeSet<String>,
    /// Monotonic `(metric_name, replica)` counter series inherited from retired predecessors
    /// across live topology/epoch switchovers, kept separate from `replicas` so retiring this
    /// target never marks another live replica's gauges stale while still cleaning up every
    /// inherited counter when the final engine in the deployment shuts down.
    inherited_counters: BTreeSet<(String, String)>,
}

/// Cold-path state owned by one engine target's [`Reported`] record.
#[derive(Default)]
struct ReportedCold {
    /// How many of each checker's kept refusals this target appended as events, by epoch and
    /// checker: an engine states every kept refusal in each report ([`Recorder::conformance`]).
    stated: BTreeMap<(u64, String), usize>,
}

/// What one engine reported: the metrics it wrote, the `replica` label values of its series,
/// and when it last wrote. Hot-path membership checks and timestamp updates are lock-free.
struct Reported {
    known: ArcSwap<ReportedSet>,
    /// Latest write timestamp by this target in Unix nanoseconds (`i64::MIN` before first write).
    last_ns: AtomicI64,
    /// Latest write timestamp among counters inherited from retired predecessors (`i64::MIN` when
    /// none), kept separate from `last_ns` so inherited counters from other replicas never advance
    /// the staleness cutoff used for this target's own gauges and histograms.
    inherited_counter_last_ns: AtomicI64,
    cold: Mutex<ReportedCold>,
}

impl Default for Reported {
    fn default() -> Self {
        Self {
            known: ArcSwap::from_pointee(ReportedSet::default()),
            last_ns: AtomicI64::new(i64::MIN),
            inherited_counter_last_ns: AtomicI64::new(i64::MIN),
            cold: Mutex::new(ReportedCold::default()),
        }
    }
}

impl Reported {
    /// Records that a retiring peer refreshed the summed queue gauges for `replica` at
    /// `refreshed_ns`, ensuring this surviving target's own future `retire()` marks those
    /// re-emitted gauges stale even if it receives no further `Output::Stats`.
    fn note_refreshed_queues(&self, replica: u32, refreshed_ns: i64) {
        self.last_ns.fetch_max(refreshed_ns, Ordering::Release);
        let replica_str = replica.to_string();
        let current = self.known.load();
        if current.replicas.contains(&replica_str)
            && QUEUE_GAUGE_NAMES
                .iter()
                .all(|name| current.names.contains(*name))
        {
            return;
        }
        drop(current);

        let _guard = service::lock(&self.cold);
        let current = self.known.load();
        let mut next = (**current).clone();
        next.replicas.insert(replica_str);
        for &name in QUEUE_GAUGE_NAMES {
            next.names.insert(name.to_owned());
        }
        self.known.store(Arc::new(next));
    }

    /// Hands ownership of a retiring predecessor's monotonic counter `(name, replica)` series and
    /// timestamp `retired_last_ns` to this surviving peer so deployment-wide counter sums stay
    /// non-stale and monotonic across live topology changes (including replica shrinks such as
    /// `DP4 -> TP4` and scheduler remappings such as `DEP4 -> DP4`), while still leaving
    /// `/metrics` cleanly when the final engine in the deployment shuts down.
    fn inherit_counters(&self, counters: &[(String, String)], retired_last_ns: i64) {
        if counters.is_empty() {
            return;
        }
        self.inherited_counter_last_ns
            .fetch_max(retired_last_ns, Ordering::Release);
        let current = self.known.load();
        if counters
            .iter()
            .all(|pair| current.inherited_counters.contains(pair))
        {
            return;
        }
        drop(current);

        let _guard = service::lock(&self.cold);
        let current = self.known.load();
        if counters
            .iter()
            .all(|pair| current.inherited_counters.contains(pair))
        {
            return;
        }
        let mut next = (**current).clone();
        for pair in counters {
            next.inherited_counters.insert(pair.clone());
        }
        self.known.store(Arc::new(next));
    }
}

const QUEUE_GAUGE_NAMES: &[&str] = &[
    "num_requests_running",
    "num_requests_waiting",
    "hlse_scheduler_running_requests",
    "hlse_scheduler_waiting_requests",
    "hlse_scheduler_queued_prompt_tokens",
];

type QueueMap = BTreeMap<Scheduler, BTreeMap<u64, Arc<QueueOccupancy>>>;

struct Shared {
    store: Store,
    /// The revision the deployment serves: the one the last change converged to.
    revision: Arc<AtomicU64>,
    /// Monotonic counter assigning a unique ID to each engine target created by [`Recorder::target`].
    next_target: AtomicU64,
    /// Per-`(replica, scheduler)` live queue occupancy keyed by `target_id`, summed wait-free
    /// when writing queue gauges so overlapping draining and serving engines never overwrite each
    /// other during hot switchovers.
    scheduler_queues: ArcSwap<QueueMap>,
    /// Cold-path lock taken only when registering a new `(scheduler, target_id)` entry or
    /// removing one in [`Recorder::retire`].
    scheduler_queues_lock: Mutex<()>,
    /// What the statistics log line states.
    log: StatsLog,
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

/// Records probe samples into `store` and registers their metric names in `probed`.
///
/// When `live_counter_routing` is `Some((is_live, occ))`, unlabelled counter samples belonging to
/// the 6 live-page counter slots are routed to `store.record_history_counter` when `is_live` is
/// `true` (so periodic `Output::Stats` folds never double-count against the live `AtomicPage`),
/// and accumulated into `occ.pre_attach` when `is_live` is `false`.
fn record_samples(
    store: &Store,
    probed: &ArcSwap<BTreeSet<String>>,
    probed_lock: &Mutex<()>,
    labels: &Labels,
    revision: u64,
    samples: &[Sample],
    live_counter_routing: Option<(bool, &QueueOccupancy)>,
) {
    if samples.is_empty() {
        return;
    }
    register_probed(probed, probed_lock, samples);
    let entries = samples.iter().filter_map(|sample| {
        if !sample.value.is_finite() {
            return None;
        }
        if sample.kind == 0
            && sample.labels.is_empty()
            && let Some((is_live, occ)) = live_counter_routing
            && let Some(idx) = live_counter_index(&sample.name)
        {
            if sample.value > 0.0 {
                if is_live {
                    written(
                        &sample.name,
                        store.record_history_counter(&sample.name, labels, revision, sample.value),
                    );
                    return None;
                }
                occ.pre_attach[idx].fetch_add(sample.value as u64, Ordering::Relaxed);
            } else {
                return None;
            }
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
                scheduler_queues: ArcSwap::from_pointee(BTreeMap::new()),
                scheduler_queues_lock: Mutex::new(()),
                log: StatsLog::default(),
                probed: ArcSwap::from_pointee(BTreeSet::new()),
                probed_lock: Mutex::new(()),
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

    /// Attaches a local engine scheduler's shared-memory [`service::AtomicPage`] to this target
    /// so `/metrics` scrapes read real-time atomic counters and gauges with zero IPC latency.
    pub(crate) fn attach_live_page(&self, at: Scheduler, page: Arc<service::AtomicPage>) {
        let (occ, remote) = {
            let occ = self.ensure_queue_slot(at);
            occ.has_live_page.store(true, Ordering::Release);
            let queues = self.inner.scheduler_queues.load();
            let remote = queues.get(&at).map_or((0, 0, 0), remote_gauge_sums);
            (occ, remote)
        };
        let pre_attach = occ.snapshot_pre_attach();
        let key = (at.replica, at.scheduler);
        self.inner
            .store
            .attach_live_page(self.target_id, key, page, pre_attach, self.revision());
        self.inner
            .store
            .set_remote_gauges(key, remote.0, remote.1, remote.2);
    }

    /// Marks stale the series this target's engine reported ([`Self::target`]), as a Prometheus
    /// server marks a gone target's series: once the engine ended, its gauges and histograms leave
    /// `/metrics` while keeping their history. While any other live engine target remains in the
    /// deployment, monotonic counters (both live `AtomicPage` overlays and regular `LiveTable`
    /// counters) carry forward cleanly across topology shrinks (`DP4 -> TP4`) and scheduler
    /// remappings (`DEP4 -> DP4`), leaving `/metrics` only once the final engine in the deployment
    /// shuts down. Does nothing for the deployment's own writer.
    pub(crate) fn retire(&self) {
        let Some(reported) = &self.reported else {
            return;
        };

        // Hold `scheduler_queues_lock` across removing this target from `scheduler_queues`,
        // draining this target's `Reported` state, and handing counter ownership to surviving
        // deployment peers. This enforces a single lock order (`scheduler_queues_lock` ->
        // `reported.cold`) and makes concurrent multi-replica shutdown race-free: whichever target
        // retires last is guaranteed to observe every counter inherited from earlier peers.
        let mut surviving = Vec::new();
        let mut emptied_keys: Vec<(u32, u32)> = Vec::new();
        let (known, last_ns, counter_last_ns, owned_counters, deployment_has_survivors) = {
            let _guard = service::lock(&self.inner.scheduler_queues_lock);
            let current = self.inner.scheduler_queues.load();
            let mut next = (**current).clone();
            let mut changed = false;
            let keys: Vec<Scheduler> = next.keys().copied().collect();
            for at in keys {
                let mut remove_slot = false;
                if let Some(by_target) = next.get_mut(&at)
                    && by_target.remove(&self.target_id).is_some()
                {
                    changed = true;
                    if by_target.is_empty() {
                        remove_slot = true;
                        emptied_keys.push((at.replica, at.scheduler));
                    } else {
                        let mut running = 0_u64;
                        let mut waiting = 0_u64;
                        let mut queued = 0_u64;
                        let mut revision = 0_u64;
                        let mut peers = Vec::with_capacity(by_target.len());
                        for occ in by_target.values() {
                            running = running.saturating_add(occ.running.load(Ordering::Relaxed));
                            waiting = waiting.saturating_add(occ.waiting.load(Ordering::Relaxed));
                            queued =
                                queued.saturating_add(occ.queued_tokens.load(Ordering::Relaxed));
                            revision = revision.max(occ.revision.load(Ordering::Relaxed));
                            if let Some(peer) = &occ.reported {
                                peers.push(Weak::clone(peer));
                            }
                        }
                        let remote = remote_gauge_sums(by_target);
                        surviving.push((at, running, waiting, queued, revision, remote, peers));
                    }
                }
                if remove_slot {
                    next.remove(&at);
                }
            }
            let deployment_has_survivors = !next.is_empty();
            let mut all_surviving_peers: Vec<Arc<Reported>> = Vec::new();
            if deployment_has_survivors {
                let mut seen: BTreeSet<u64> = BTreeSet::new();
                for by_target in next.values() {
                    for (&peer_id, occ) in by_target {
                        if seen.insert(peer_id)
                            && let Some(peer) = occ.reported.as_ref().and_then(Weak::upgrade)
                        {
                            all_surviving_peers.push(peer);
                        }
                    }
                }
            }
            if changed {
                self.inner.scheduler_queues.store(Arc::new(next));
            }

            let (known, last_ns, inherited_last_ns) = {
                let _reported_guard = service::lock(&reported.cold);
                let prev = reported.known.swap(Arc::new(ReportedSet::default()));
                let last_ns = reported.last_ns.swap(i64::MIN, Ordering::AcqRel);
                let inherited_last_ns = reported
                    .inherited_counter_last_ns
                    .swap(i64::MIN, Ordering::AcqRel);
                (prev, last_ns, inherited_last_ns)
            };
            let counter_last_ns = last_ns.max(inherited_last_ns);

            let mut owned_counters: BTreeSet<(String, String)> =
                known.inherited_counters.iter().cloned().collect();
            for name in &known.names {
                if self.inner.store.instrument(name) == Some(super::Instrument::Counter) {
                    for replica in &known.replicas {
                        owned_counters.insert((name.clone(), replica.clone()));
                    }
                }
            }
            let owned_counters: Vec<(String, String)> = owned_counters.into_iter().collect();

            if counter_last_ns != i64::MIN
                && !all_surviving_peers.is_empty()
                && !owned_counters.is_empty()
            {
                for peer in &all_surviving_peers {
                    peer.inherit_counters(&owned_counters, counter_last_ns);
                }
            }
            (
                known,
                last_ns,
                counter_last_ns,
                owned_counters,
                deployment_has_survivors,
            )
        };

        // Atomically detach this target's live `AtomicPage`s, carrying final counter values into
        // `retired_counters` while any target in the deployment remains live and clearing all
        // carries once the final deployment engine exits.
        self.inner
            .store
            .detach_live_pages(self.target_id, &emptied_keys, || {
                !self.inner.scheduler_queues.load().is_empty()
            });

        if last_ns != i64::MIN {
            // A series whose latest write is at or before the engine's last one is the engine's.
            let last =
                SystemTime::UNIX_EPOCH + Duration::from_nanos(u64::try_from(last_ns).unwrap_or(0));
            let before = last + Duration::from_nanos(1);
            let replicas = &known.replicas;

            for name in &known.names {
                if self.inner.store.instrument(name) != Some(super::Instrument::Counter) {
                    self.inner.store.mark_stale(name, before, |labels| {
                        labels
                            .get("replica")
                            .is_some_and(|replica| replicas.contains(replica))
                    });
                }
            }
        }

        if !deployment_has_survivors && counter_last_ns != i64::MIN {
            let last = SystemTime::UNIX_EPOCH
                + Duration::from_nanos(u64::try_from(counter_last_ns).unwrap_or(0));
            let before = last + Duration::from_nanos(1);
            let mut by_name: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
            for (name, replica) in &owned_counters {
                by_name
                    .entry(name.as_str())
                    .or_default()
                    .insert(replica.as_str());
            }
            for (name, counter_replicas) in by_name {
                self.inner.store.mark_stale(name, before, |labels| {
                    labels
                        .get("replica")
                        .is_some_and(|replica| counter_replicas.contains(replica.as_str()))
                });
            }
        }

        // Re-emit summed queue gauges for any `(replica, scheduler)` where another engine target
        // is still active when this retiring target ran `mark_stale` above, keeping surviving
        // series live even if the retiring engine wrote last.
        for (at, running, waiting, queued, revision, remote, peers) in surviving {
            self.inner.store.set_remote_gauges(
                (at.replica, at.scheduler),
                remote.0,
                remote.1,
                remote.2,
            );
            if last_ns == i64::MIN {
                continue;
            }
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
            let refreshed_ns = nanos(self.inner.store.now());
            for peer in peers {
                if let Some(peer_reported) = peer.upgrade() {
                    peer_reported.note_refreshed_queues(at.replica, refreshed_ns);
                }
            }
        }
    }

    /// Notes that this target wrote the metric `name` under `labels`, now.
    /// Wait-free on the steady-state hot path once `(name, replica)` has been observed.
    fn note(&self, name: &str, labels: &Labels) {
        let Some(reported) = &self.reported else {
            return;
        };
        let now_ns = nanos(self.inner.store.now());
        reported.last_ns.fetch_max(now_ns, Ordering::Release);

        let known = reported.known.load();
        let replica = labels.get("replica");
        if known.names.contains(name) && replica.is_none_or(|r| known.replicas.contains(r)) {
            return;
        }
        drop(known);

        let _guard = service::lock(&reported.cold);
        let current = reported.known.load();
        if current.names.contains(name) && replica.is_none_or(|r| current.replicas.contains(r)) {
            return;
        }
        let mut next = (**current).clone();
        next.names.insert(name.to_owned());
        if let Some(replica) = replica {
            next.replicas.insert(replica.clone());
        }
        reported.known.store(Arc::new(next));
    }

    /// Resolves `(at, self.target_id)` in `scheduler_queues` wait-free on the hot path, inserting
    /// it once on the cold path.
    fn ensure_queue_slot(&self, at: Scheduler) -> Arc<QueueOccupancy> {
        let current = self.inner.scheduler_queues.load();
        if let Some(occ) = current
            .get(&at)
            .and_then(|by_target| by_target.get(&self.target_id))
        {
            return Arc::clone(occ);
        }
        drop(current);

        let _guard = service::lock(&self.inner.scheduler_queues_lock);
        let current = self.inner.scheduler_queues.load();
        if let Some(occ) = current
            .get(&at)
            .and_then(|by_target| by_target.get(&self.target_id))
        {
            return Arc::clone(occ);
        }
        let mut next = (**current).clone();
        let occ = Arc::new(QueueOccupancy::new(
            self.reported.as_ref().map(Arc::downgrade),
        ));
        next.entry(at)
            .or_default()
            .insert(self.target_id, Arc::clone(&occ));
        self.inner.scheduler_queues.store(Arc::new(next));
        occ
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

    /// Records a counter belonging to the live-page slots (`LIVE_COUNTERS[slot_idx]`): into
    /// historical buckets only when this target already publishes live counts via
    /// [`service::AtomicPage`], or into both live and historical storage (recording `pre_attach`)
    /// otherwise.
    fn add_live_counter(
        &self,
        slot_idx: usize,
        (labels, revision): (&Labels, u64),
        delta: u64,
        is_live: bool,
        occ: &QueueOccupancy,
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
            self.note(name, labels);
        } else {
            self.add(name, labels, revision, delta as f64);
            occ.pre_attach[slot_idx].fetch_add(delta, Ordering::Relaxed);
        }
    }

    /// Records the values probes wrote as the deployment's time series.
    pub(crate) fn samples(&self, labels: &Labels, revision: u64, samples: &[Sample]) {
        record_samples(
            &self.inner.store,
            &self.inner.probed,
            &self.inner.probed_lock,
            labels,
            revision,
            samples,
            None,
        );
        for sample in samples {
            self.note(&sample.name, labels);
        }
    }

    /// Records one scheduler's interval report under where it was measured.
    pub(crate) fn scheduler(&self, at: Scheduler, stats: &SchedulerStats) {
        let labels = at.labels();
        let revision = stats.revision;
        let key = (at.replica, at.scheduler);
        let is_live = self
            .inner
            .store
            .touch_live_page(self.target_id, key, revision);

        let occ = self.ensure_queue_slot(at);

        // Update this target's atomic occupancy cells and fold across all targets sharing `at`
        // without taking any mutex on the hot path.
        occ.running.store(stats.num_running_reqs, Ordering::Relaxed);
        occ.waiting.store(stats.num_waiting_reqs, Ordering::Relaxed);
        occ.queued_tokens
            .store(stats.queued_tokens, Ordering::Relaxed);
        occ.batches_in_flight
            .store(stats.batches_in_flight, Ordering::Relaxed);
        occ.revision.store(revision, Ordering::Relaxed);
        let prev_steps = occ.last_steps.fetch_max(stats.steps, Ordering::Relaxed);
        let delta_steps = stats.steps.saturating_sub(prev_steps);

        record_samples(
            &self.inner.store,
            &self.inner.probed,
            &self.inner.probed_lock,
            &labels,
            revision,
            &stats.samples,
            Some((is_live, &occ)),
        );
        for sample in &stats.samples {
            self.note(&sample.name, &labels);
        }
        let seconds = |us: u64| us as f64 * 1e-6;

        let (total_running, total_waiting, total_queued, queue_revision, remote) = {
            let queues = self.inner.scheduler_queues.load();
            match queues.get(&at) {
                Some(by_target) => {
                    let (r, w, q, rev) = by_target.values().fold(
                        (0_u64, 0_u64, 0_u64, 0_u64),
                        |(r, w, q, rev), entry| {
                            (
                                r.saturating_add(entry.running.load(Ordering::Relaxed)),
                                w.saturating_add(entry.waiting.load(Ordering::Relaxed)),
                                q.saturating_add(entry.queued_tokens.load(Ordering::Relaxed)),
                                rev.max(entry.revision.load(Ordering::Relaxed)),
                            )
                        },
                    );
                    (r, w, q, rev, remote_gauge_sums(by_target))
                }
                None => (
                    stats.num_running_reqs,
                    stats.num_waiting_reqs,
                    stats.queued_tokens,
                    revision,
                    (0, 0, 0),
                ),
            }
        };
        self.inner
            .store
            .set_remote_gauges(key, remote.0, remote.1, remote.2);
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
        // Live-page-backed scheduler counters: routed to history-only when a local `AtomicPage`
        // is active on this target so `/metrics` never double-counts across fold boundaries.
        for (slot_idx, delta) in [
            (2, delta_steps),
            (3, cache.base.hits),
            (4, cache.base.queries),
            (5, stats.preempted_requests),
        ] {
            self.add_live_counter(slot_idx, (&labels, revision), delta, is_live, &occ);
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
            self.worker((&labels, revision), worker, is_live, &occ);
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

    fn worker(
        &self,
        (labels, revision): (&Labels, u64),
        worker: &ForwardStats,
        is_live: bool,
        occ: &QueueOccupancy,
    ) {
        let seconds = |us: u64| us as f64 * 1e-6;

        // Live-page-backed speculative verification counters: routed to history-only when a local
        // `AtomicPage` is active on this target so `/metrics` never double-counts across fold
        // boundaries.
        for (slot_idx, delta) in [
            (6, worker.spec_verify_committed_tokens),
            (7, worker.spec_verify_rows),
            (8, worker.spec_verify_accepted_tokens),
            (9, worker.spec_verify_draft_tokens),
        ] {
            self.add_live_counter(slot_idx, (labels, revision), delta, is_live, occ);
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
                let mut cold = service::lock(&reported.cold);
                let stated = cold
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

fn remote_gauge_sums(by_target: &BTreeMap<u64, Arc<QueueOccupancy>>) -> (u64, u64, u64) {
    by_target
        .values()
        .filter(|occ| !occ.has_live_page.load(Ordering::Acquire))
        .fold((0_u64, 0_u64, 0_u64), |(r, w, f), occ| {
            (
                r.saturating_add(occ.running.load(Ordering::Relaxed)),
                w.saturating_add(occ.waiting.load(Ordering::Relaxed)),
                f.saturating_add(occ.batches_in_flight.load(Ordering::Relaxed)),
            )
        })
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

    /// Live `AtomicPage` counters and gauges appear immediately on `/metrics` before any periodic
    /// `Output::Stats` flush, stay strictly monotonic with zero double-counting across concurrent
    /// `Output::Stats` folds, and match historical `Store::stats()` totals after folding.
    #[test]
    fn live_atomic_page_is_realtime_monotonic_and_never_double_counts_across_folds() {
        use proto::report::{BaseCacheStats, PrefixCacheStats, live};
        use service::AtomicPage;
        use std::sync::atomic::AtomicBool;

        let recorder = recorder();
        let target = recorder.target();
        let at = Scheduler {
            replica: 0,
            scheduler: 0,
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
                })
                .and_then(|row| row["value"].as_f64())
        };

        // Real-time atomic updates appear immediately on `/metrics` with zero `Output::Stats` IPC.
        // Speculative verification counters remain absent while zero (non-speculative models).
        assert_eq!(exposed("hlse_spec_verify_committed_tokens_total"), None);
        assert_eq!(exposed("hlse_spec_verify_rows_total"), None);
        assert_eq!(exposed("hlse_spec_verify_accepted_tokens_total"), None);
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), None);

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
        assert_eq!(exposed("hlse_scheduler_waiting_requests"), Some(3.0));
        assert_eq!(exposed("hlse_scheduler_batches_in_flight"), Some(2.0));
        assert_eq!(exposed("hlse_scheduler_steps_total"), Some(9.0));
        assert_eq!(exposed("hlse_prefix_cache_hit_tokens_total"), Some(64.0));
        assert_eq!(
            exposed("hlse_prefix_cache_queried_tokens_total"),
            Some(120.0)
        );
        assert_eq!(
            exposed("hlse_scheduler_preempted_requests_total"),
            Some(1.0)
        );
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(18.0)
        );
        assert_eq!(exposed("hlse_spec_verify_rows_total"), Some(5.0));
        assert_eq!(
            exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(13.0)
        );
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), Some(20.0));

        // First `Output::Stats` folds the exact interval deltas into historical SQL buckets while
        // `/metrics` remains exact (zero double-counting).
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
                    base: BaseCacheStats {
                        requests: 0,
                        queries,
                        hits,
                    },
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
        assert_eq!(exposed("prompt_tokens_total"), Some(128.0));
        assert_eq!(exposed("hlse_scheduler_steps_total"), Some(9.0));
        assert_eq!(exposed("hlse_prefix_cache_hit_tokens_total"), Some(64.0));
        assert_eq!(
            exposed("hlse_prefix_cache_queried_tokens_total"),
            Some(120.0)
        );
        assert_eq!(
            exposed("hlse_scheduler_preempted_requests_total"),
            Some(1.0)
        );
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(18.0)
        );
        assert_eq!(exposed("hlse_spec_verify_rows_total"), Some(5.0));
        assert_eq!(
            exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(13.0)
        );
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), Some(20.0));
        assert_eq!(exposed("hlse_spec_verify_rejected_tokens_total"), Some(7.0));
        assert_eq!(
            exposed("hlse_spec_decode_accepted_length"),
            Some(18.0 / 5.0)
        );

        // Stress concurrent engine increments + periodic `Output::Stats` folds + `/metrics`
        // scrapes: exposed counters must be strictly monotonic and never exceed the true atomic
        // counter (zero transient double-count spikes).
        let done = Arc::new(AtomicBool::new(false));
        let rounds = 40_u64;
        let tokens_per_round = 25_u64;
        let spec_committed_per_round = 12_u64;
        let spec_rows_per_round = 3_u64;
        let spec_accepted_per_round = 9_u64;
        let spec_drafts_per_round = 12_u64;
        std::thread::scope(|scope| {
            let scraper_store = recorder.store().clone();
            let scraper_page = Arc::clone(&engine_page);
            let scraper_done = Arc::clone(&done);
            let scraper = scope.spawn(move || {
                let mut prev_gen = 42.0_f64;
                let mut prev_spec = 18.0_f64;
                while !scraper_done.load(Ordering::Acquire) {
                    let rows: Vec<serde_json::Value> =
                        serde_json::from_slice(&scraper_store.prometheus_snapshot_json()).unwrap();
                    let upper_gen =
                        scraper_page.load(live::GENERATION_TOKENS, Ordering::Acquire) as f64;
                    let upper_spec = scraper_page
                        .load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire)
                        as f64;
                    if let Some(cur) = rows
                        .iter()
                        .find(|row| {
                            row["name"] == "generation_tokens_total"
                                && row["labels"]["replica"] == "0"
                                && row["labels"]["scheduler"] == "0"
                        })
                        .and_then(|row| row["value"].as_f64())
                    {
                        assert!(
                            cur >= prev_gen,
                            "counter regressed across fold: {prev_gen} -> {cur}"
                        );
                        assert!(
                            cur <= upper_gen,
                            "counter double-counted across fold: exposed={cur} > live={upper_gen}"
                        );
                        prev_gen = cur;
                    }
                    if let Some(cur) = rows
                        .iter()
                        .find(|row| {
                            row["name"] == "hlse_spec_verify_committed_tokens_total"
                                && row["labels"]["replica"] == "0"
                                && row["labels"]["scheduler"] == "0"
                        })
                        .and_then(|row| row["value"].as_f64())
                    {
                        assert!(
                            cur >= prev_spec,
                            "spec committed counter regressed across fold: {prev_spec} -> {cur}"
                        );
                        assert!(
                            cur <= upper_spec,
                            "spec committed counter double-counted: exposed={cur} > live={upper_spec}"
                        );
                        prev_spec = cur;
                    }
                }
            });

            for round in 1..=rounds {
                for _ in 0..tokens_per_round {
                    engine_page.fetch_add(live::GENERATION_TOKENS, 1, Ordering::Release);
                }
                for _ in 0..spec_rows_per_round {
                    engine_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 4, Ordering::Release);
                    engine_page.fetch_add(live::SPEC_VERIFY_ROWS, 1, Ordering::Release);
                    engine_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 3, Ordering::Release);
                    engine_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 4, Ordering::Release);
                }
                engine_page.store(live::STEPS, 9 + round, Ordering::Release);
                target.scheduler(
                    at,
                    &make_report(
                        tokens_per_round,
                        0,
                        9 + round,
                        0,
                        0,
                        0,
                        Some((
                            spec_committed_per_round,
                            spec_rows_per_round,
                            spec_accepted_per_round,
                            spec_drafts_per_round,
                        )),
                    ),
                );
            }
            done.store(true, Ordering::Release);
            scraper.join().unwrap();
        });

        let expected_gen = 42.0 + (rounds * tokens_per_round) as f64;
        let expected_spec_committed = 18.0 + (rounds * spec_committed_per_round) as f64;
        let expected_spec_rows = 5.0 + (rounds * spec_rows_per_round) as f64;
        let expected_spec_accepted = 13.0 + (rounds * spec_accepted_per_round) as f64;
        let expected_spec_drafts = 20.0 + (rounds * spec_drafts_per_round) as f64;
        assert_eq!(exposed("generation_tokens_total"), Some(expected_gen));
        assert_eq!(
            exposed("hlse_scheduler_steps_total"),
            Some((9 + rounds) as f64)
        );
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(expected_spec_committed)
        );
        assert_eq!(
            exposed("hlse_spec_verify_rows_total"),
            Some(expected_spec_rows)
        );
        assert_eq!(
            exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(expected_spec_accepted)
        );
        assert_eq!(
            exposed("hlse_spec_verify_draft_tokens_total"),
            Some(expected_spec_drafts)
        );
        let span = Duration::from_secs(60);
        for (metric, expected) in [
            ("generation_tokens_total", expected_gen),
            ("hlse_scheduler_steps_total", (9 + rounds) as f64),
            (
                "hlse_spec_verify_committed_tokens_total",
                expected_spec_committed,
            ),
            ("hlse_spec_verify_rows_total", expected_spec_rows),
            (
                "hlse_spec_verify_accepted_tokens_total",
                expected_spec_accepted,
            ),
            ("hlse_spec_verify_draft_tokens_total", expected_spec_drafts),
        ] {
            assert_eq!(
                recorder
                    .store()
                    .stats()
                    .series(metric)
                    .label("replica", "0")
                    .label("scheduler", "0")
                    .window(span)
                    .sum(),
                Some(expected),
                "historical sum mismatch for {metric}"
            );
        }

        // Late-attach path: a target that already folded stats before its `AtomicPage` attaches
        // must subtract its `pre_attach` baseline so `/metrics` never double-counts.
        let late = recorder.target();
        let at1 = Scheduler {
            replica: 1,
            scheduler: 0,
        };
        let late_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
        late_page.fetch_add(live::GENERATION_TOKENS, 50, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 12, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_ROWS, 3, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 9, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 12, Ordering::Release);
        late.scheduler(at1, &make_report(50, 0, 0, 0, 0, 0, Some((12, 3, 9, 12))));
        let late_daemon =
            Arc::new(AtomicPage::open(&late_page.descriptor().unwrap(), live::SLOTS).unwrap());
        late.attach_live_page(at1, late_daemon);
        late_page.fetch_add(live::GENERATION_TOKENS, 15, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 7, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_ROWS, 2, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 5, Ordering::Release);
        late_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 8, Ordering::Release);
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
        let late_exposed = |name: &str| {
            rows.iter()
                .find(|row| {
                    row["name"] == name
                        && row["labels"]["replica"] == "1"
                        && row["labels"]["scheduler"] == "0"
                })
                .and_then(|row| row["value"].as_f64())
        };
        assert_eq!(late_exposed("generation_tokens_total"), Some(65.0));
        assert_eq!(
            late_exposed("hlse_spec_verify_committed_tokens_total"),
            Some(19.0)
        );
        assert_eq!(late_exposed("hlse_spec_verify_rows_total"), Some(5.0));
        assert_eq!(
            late_exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(14.0)
        );
        assert_eq!(
            late_exposed("hlse_spec_verify_draft_tokens_total"),
            Some(20.0)
        );
    }

    /// Epoch switchover with overlapping local `AtomicPage` targets sums gauges and counters
    /// seamlessly (`old + new`), preserves unfolded counters on `old.retire()` while `new` lives,
    /// and removes the series cleanly once the surviving `new` target retires.
    #[test]
    fn live_atomic_page_epoch_handover_preserves_counters_without_drop_or_double_count() {
        use proto::report::live;
        use service::AtomicPage;

        let recorder = recorder();
        let old = recorder.target();
        let new = recorder.target();
        let at = Scheduler {
            replica: 0,
            scheduler: 0,
        };

        let old_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
        let new_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
        old.attach_live_page(
            at,
            Arc::new(AtomicPage::open(&old_page.descriptor().unwrap(), live::SLOTS).unwrap()),
        );

        let exposed = |name: &str| -> Option<f64> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            rows.iter()
                .find(|row| {
                    row["name"] == name
                        && row["labels"]["replica"] == "0"
                        && row["labels"]["scheduler"] == "0"
                })
                .and_then(|row| row["value"].as_f64())
        };

        // Predecessor serving steady state.
        old_page.fetch_add(live::GENERATION_TOKENS, 100, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 60, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_ROWS, 15, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 45, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 60, Ordering::Release);
        old_page.store(live::NUM_RUNNING_REQS, 16, Ordering::Release);
        old_page.store(live::NUM_WAITING_REQS, 2, Ordering::Release);
        old_page.store(live::BATCHES_IN_FLIGHT, 3, Ordering::Release);
        assert_eq!(exposed("generation_tokens_total"), Some(100.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(60.0)
        );
        assert_eq!(exposed("num_requests_running"), Some(16.0));
        assert_eq!(exposed("hlse_scheduler_batches_in_flight"), Some(3.0));

        // Successor comes up empty (`Parked`): metrics stay completely continuous.
        new.attach_live_page(
            at,
            Arc::new(AtomicPage::open(&new_page.descriptor().unwrap(), live::SLOTS).unwrap()),
        );
        assert_eq!(exposed("generation_tokens_total"), Some(100.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(60.0)
        );
        assert_eq!(exposed("num_requests_running"), Some(16.0));
        assert_eq!(exposed("num_requests_waiting"), Some(2.0));

        // Mid-drain overlap: both targets advance tokens and split running requests.
        old_page.fetch_add(live::GENERATION_TOKENS, 30, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 18, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_ROWS, 5, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 13, Ordering::Release);
        old_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 20, Ordering::Release);
        old_page.store(live::NUM_RUNNING_REQS, 6, Ordering::Release);
        old_page.store(live::BATCHES_IN_FLIGHT, 1, Ordering::Release);
        new_page.fetch_add(live::GENERATION_TOKENS, 20, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 12, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_ROWS, 4, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 8, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 16, Ordering::Release);
        new_page.store(live::NUM_RUNNING_REQS, 10, Ordering::Release);
        new_page.store(live::BATCHES_IN_FLIGHT, 2, Ordering::Release);
        assert_eq!(exposed("generation_tokens_total"), Some(150.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(90.0)
        );
        assert_eq!(exposed("hlse_spec_verify_rows_total"), Some(24.0));
        assert_eq!(
            exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(66.0)
        );
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), Some(96.0));
        assert_eq!(exposed("num_requests_running"), Some(16.0));
        assert_eq!(exposed("hlse_scheduler_batches_in_flight"), Some(3.0));

        // Drain finishes and predecessor retires even without a final `Output::Stats`: counters
        // carry seamlessly onto successor so `/metrics` never dips or double-counts.
        old_page.store(live::NUM_RUNNING_REQS, 0, Ordering::Release);
        old_page.store(live::NUM_WAITING_REQS, 0, Ordering::Release);
        old_page.store(live::BATCHES_IN_FLIGHT, 0, Ordering::Release);
        new_page.store(live::NUM_RUNNING_REQS, 16, Ordering::Release);
        new_page.store(live::NUM_WAITING_REQS, 1, Ordering::Release);
        old.retire();
        assert_eq!(exposed("generation_tokens_total"), Some(150.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(90.0)
        );
        assert_eq!(exposed("hlse_spec_verify_rows_total"), Some(24.0));
        assert_eq!(
            exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(66.0)
        );
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), Some(96.0));
        assert_eq!(exposed("num_requests_running"), Some(16.0));
        assert_eq!(exposed("num_requests_waiting"), Some(1.0));
        assert_eq!(exposed("hlse_scheduler_batches_in_flight"), Some(2.0));

        // Successor keeps generating tokens from the carried baseline.
        new_page.fetch_add(live::GENERATION_TOKENS, 40, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 25, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_ROWS, 7, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_ACCEPTED_TOKENS, 18, Ordering::Release);
        new_page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, 28, Ordering::Release);
        assert_eq!(exposed("generation_tokens_total"), Some(190.0));
        assert_eq!(
            exposed("hlse_spec_verify_committed_tokens_total"),
            Some(115.0)
        );
        assert_eq!(exposed("hlse_spec_verify_rows_total"), Some(31.0));
        assert_eq!(
            exposed("hlse_spec_verify_accepted_tokens_total"),
            Some(84.0)
        );
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), Some(124.0));

        // Once the surviving successor retires, both counters and gauges leave `/metrics`.
        new.retire();
        assert_eq!(exposed("generation_tokens_total"), None);
        assert_eq!(exposed("hlse_spec_verify_committed_tokens_total"), None);
        assert_eq!(exposed("hlse_spec_verify_rows_total"), None);
        assert_eq!(exposed("hlse_spec_verify_accepted_tokens_total"), None);
        assert_eq!(exposed("hlse_spec_verify_draft_tokens_total"), None);
        assert_eq!(exposed("num_requests_running"), None);
        assert_eq!(exposed("num_requests_waiting"), None);
        assert_eq!(exposed("hlse_scheduler_batches_in_flight"), None);
    }

    /// Cross-revision epoch retirement (e.g. `TEP4 -> TP4 -> TEP4`) must keep all Prometheus
    /// monotonic counters (such as `hlse_request_imports_total` and `hlse_batches_total`) strictly
    /// monotonic on replicas with a surviving successor engine while still dropping retired
    /// gauges and cleaning up all series when the final engine on the replica shuts down.
    #[test]
    fn cross_revision_epoch_retirement_preserves_monotonic_counters_on_surviving_replicas() {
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
        let at0 = Scheduler {
            replica: 0,
            scheduler: 0,
        };
        let exposed = |name: &str| -> Option<f64> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            rows.iter()
                .find(|row| {
                    row["name"] == name
                        && row["labels"]["replica"] == "0"
                        && row["labels"]["scheduler"] == "0"
                })
                .and_then(|row| row["value"].as_f64())
        };

        let epoch1 = recorder.target();
        let epoch2 = recorder.target();
        let epoch3 = recorder.target();

        // Epoch 1 (rev 1) imports 62 requests and runs 10 batches.
        tick(1);
        epoch1.scheduler(
            at0,
            &SchedulerStats {
                revision: 1,
                num_running_reqs: 64,
                imports: 62,
                batch_count: 10,
                ..SchedulerStats::default()
            },
        );
        assert_eq!(exposed("hlse_request_imports_total"), Some(62.0));
        assert_eq!(exposed("hlse_batches_total"), Some(10.0));

        // Epoch 2 (rev 2) takes over without importing any requests yet, then epoch 1 retires.
        // Monotonic counters MUST NOT step backward (-62 regression guard).
        tick(2);
        epoch2.scheduler(
            at0,
            &SchedulerStats {
                revision: 2,
                num_running_reqs: 64,
                imports: 0,
                batch_count: 5,
                ..SchedulerStats::default()
            },
        );
        tick(3);
        epoch1.retire();
        assert_eq!(exposed("hlse_request_imports_total"), Some(62.0));
        assert_eq!(exposed("hlse_batches_total"), Some(15.0));

        // Epoch 2 imports 14 more requests, then Epoch 3 (rev 3) takes over and Epoch 2 retires.
        tick(4);
        epoch2.scheduler(
            at0,
            &SchedulerStats {
                revision: 2,
                num_running_reqs: 32,
                imports: 14,
                batch_count: 3,
                ..SchedulerStats::default()
            },
        );
        tick(5);
        epoch3.scheduler(
            at0,
            &SchedulerStats {
                revision: 3,
                num_running_reqs: 32,
                imports: 8,
                batch_count: 2,
                ..SchedulerStats::default()
            },
        );
        tick(6);
        epoch2.retire();
        assert_eq!(exposed("hlse_request_imports_total"), Some(84.0));
        assert_eq!(exposed("hlse_batches_total"), Some(20.0));

        // When the final surviving target on replica 0 shuts down, inherited counters leave
        // `/metrics` cleanly while SQL history keeps every revision's buckets.
        tick(7);
        epoch3.retire();
        assert_eq!(exposed("hlse_request_imports_total"), None);
        assert_eq!(exposed("hlse_batches_total"), None);
        assert_eq!(
            recorder
                .store()
                .stats()
                .series("hlse_request_imports_total")
                .label("replica", "0")
                .window(Duration::from_secs(60))
                .sum(),
            Some(84.0)
        );
    }

    /// Multi-replica topology switches (`DEP4 -> DP4 -> TP4 -> DP4`) with sequential and
    /// concurrent multi-replica retirements must keep deployment-wide summed Prometheus counters
    /// (`generation_tokens_total`, `hlse_spec_verify_*`, `hlse_request_imports_total`,
    /// `hlse_batches_total`) strictly monotonic with zero negative deltas across concurrent
    /// `/metrics` scrapes, while immediately removing vanished replicas' gauges and cleaning up
    /// every carried counter once all engines in the deployment shut down concurrently.
    #[test]
    fn multi_replica_topology_shrink_and_concurrent_retire_keep_metrics_monotonic() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        use proto::report::live;
        use service::AtomicPage;

        let recorder = recorder();
        let sum_metric = |store: &Store, name: &str| -> f64 {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&store.prometheus_snapshot_json()).unwrap();
            rows.iter()
                .filter(|row| row["name"] == name)
                .filter_map(|row| row["value"].as_f64())
                .sum()
        };
        let gauge_at = |replica: u32, scheduler: u32| -> Option<f64> {
            let rows: Vec<serde_json::Value> =
                serde_json::from_slice(&recorder.store().prometheus_snapshot_json()).unwrap();
            let rep = replica.to_string();
            let sched = scheduler.to_string();
            rows.iter()
                .find(|row| {
                    row["name"] == "num_requests_running"
                        && row["labels"]["replica"] == rep
                        && row["labels"]["scheduler"] == sched
                })
                .and_then(|row| row["value"].as_f64())
        };
        let open_page = || {
            let engine = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
            let daemon =
                Arc::new(AtomicPage::open(&engine.descriptor().unwrap(), live::SLOTS).unwrap());
            (engine, daemon)
        };
        let bump_page =
            |page: &AtomicPage, gen_tokens: u64, spec_comm: u64, rows: u64, running: u64| {
                page.fetch_add(live::GENERATION_TOKENS, gen_tokens, Ordering::Release);
                page.fetch_add(live::PROMPT_TOKENS, gen_tokens * 2, Ordering::Release);
                page.fetch_add(
                    live::SPEC_VERIFY_COMMITTED_TOKENS,
                    spec_comm,
                    Ordering::Release,
                );
                page.fetch_add(live::SPEC_VERIFY_ROWS, rows, Ordering::Release);
                page.fetch_add(
                    live::SPEC_VERIFY_ACCEPTED_TOKENS,
                    spec_comm.saturating_sub(rows),
                    Ordering::Release,
                );
                page.fetch_add(live::SPEC_VERIFY_DRAFT_TOKENS, rows * 4, Ordering::Release);
                page.store(live::NUM_RUNNING_REQS, running, Ordering::Release);
            };
        let report_stats =
            |revision: u64, imports: u64, batches: u64, running: u64| SchedulerStats {
                revision,
                num_running_reqs: running,
                imports,
                batch_count: batches,
                ..SchedulerStats::default()
            };

        let tracked = [
            "generation_tokens_total",
            "prompt_tokens_total",
            "hlse_spec_verify_committed_tokens_total",
            "hlse_spec_verify_rows_total",
            "hlse_spec_verify_accepted_tokens_total",
            "hlse_spec_verify_draft_tokens_total",
            "hlse_request_imports_total",
            "hlse_batches_total",
        ];

        // Phase 1 (`DEP4`): 1 engine owning 4 schedulers `(0,0),(1,1),(2,2),(3,3)`.
        let dep4 = recorder.target();
        let mut dep4_pages = Vec::new();
        for s in 0..4_u32 {
            let at = Scheduler {
                replica: s,
                scheduler: s,
            };
            let (ep, dp) = open_page();
            dep4.attach_live_page(at, dp);
            bump_page(&ep, 100 + u64::from(s) * 10, 40, 10, 16);
            dep4.scheduler(at, &report_stats(1, 10, 20, 16));
            dep4_pages.push(ep);
        }

        let stop_scraper = Arc::new(AtomicBool::new(false));
        let final_dp4 = std::thread::scope(|scope| {
            let scraper_store = recorder.store().clone();
            let scraper_stop = Arc::clone(&stop_scraper);
            let scraper = scope.spawn(move || {
                let mut prev = [0.0_f64; 8];
                while !scraper_stop.load(Ordering::Acquire) {
                    let rows: Vec<serde_json::Value> =
                        serde_json::from_slice(&scraper_store.prometheus_snapshot_json()).unwrap();
                    for (idx, metric) in tracked.iter().enumerate() {
                        let total: f64 = rows
                            .iter()
                            .filter(|row| row["name"] == *metric)
                            .filter_map(|row| row["value"].as_f64())
                            .sum();
                        assert!(
                            total >= prev[idx],
                            "negative delta on {metric}: {} -> {total}",
                            prev[idx]
                        );
                        prev[idx] = total;
                    }
                }
            });

            // Phase 2 (`W3: DEP4 -> DP4`): 4 separate targets `(0..3, 0)` take over; `(1,1),(2,2),(3,3)`
            // vanish while `(1,0),(2,0),(3,0)` appear. Retiring `dep4` must carry all 4 schedulers.
            let mut dp4 = Vec::new();
            let mut dp4_pages = Vec::new();
            for r in 0..4_u32 {
                let target = recorder.target();
                let at = Scheduler {
                    replica: r,
                    scheduler: 0,
                };
                let (ep, dp) = open_page();
                target.attach_live_page(at, dp);
                bump_page(&ep, 50, 20, 5, 16);
                target.scheduler(at, &report_stats(2, 5, 10, 16));
                dp4.push(target);
                dp4_pages.push(ep);
            }
            dep4.retire();
            for s in 1..4_u32 {
                assert_eq!(gauge_at(s, s), None, "vanished DEP4 gauge ({s},{s}) stale");
                assert_eq!(gauge_at(s, 0), Some(16.0));
            }
            assert_eq!(
                sum_metric(recorder.store(), "generation_tokens_total"),
                460.0 + 200.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_spec_verify_committed_tokens_total"),
                160.0 + 80.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_request_imports_total"),
                40.0 + 20.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_batches_total"),
                80.0 + 40.0
            );

            // Phase 3 (`W4: DP4 -> TP4`): 1 surviving target `(0, 0)` while all 4 `DP4` targets
            // retire concurrently on 4 threads.
            let tp4 = recorder.target();
            let (tp4_ep, tp4_dp) = open_page();
            let at0 = Scheduler {
                replica: 0,
                scheduler: 0,
            };
            tp4.attach_live_page(at0, tp4_dp);
            bump_page(&tp4_ep, 300, 120, 30, 64);
            tp4.scheduler(at0, &report_stats(3, 12, 25, 64));

            let barrier = Arc::new(Barrier::new(4));
            std::thread::scope(|retire_scope| {
                for (target, ep) in dp4.into_iter().zip(dp4_pages) {
                    let b = Arc::clone(&barrier);
                    retire_scope.spawn(move || {
                        bump_page(&ep, 25, 10, 2, 0);
                        b.wait();
                        target.retire();
                    });
                }
            });
            for r in 1..4_u32 {
                assert_eq!(gauge_at(r, 0), None, "vanished DP4 gauge ({r},0) must drop");
            }
            assert_eq!(gauge_at(0, 0), Some(64.0));
            assert_eq!(
                sum_metric(recorder.store(), "generation_tokens_total"),
                460.0 + 200.0 + 100.0 + 300.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_spec_verify_committed_tokens_total"),
                160.0 + 80.0 + 40.0 + 120.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_spec_verify_rows_total"),
                40.0 + 20.0 + 8.0 + 30.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_request_imports_total"),
                40.0 + 20.0 + 12.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_batches_total"),
                80.0 + 40.0 + 25.0
            );

            // Phase 4 (`W5: TP4 -> DP4`): scale back up to 4 replicas `(0..3, 0)`. Retiring `tp4`
            // must carry counters forward seamlessly WITHOUT marking `dp4_b` replicas `1..3`
            // gauges stale (despite `tp4` having inherited `dp4`'s counters on replicas `1..3`).
            let mut dp4_b = Vec::new();
            let mut dp4_b_pages = Vec::new();
            for r in 0..4_u32 {
                let target = recorder.target();
                let at = Scheduler {
                    replica: r,
                    scheduler: 0,
                };
                let (ep, dp) = open_page();
                target.attach_live_page(at, dp);
                bump_page(&ep, 75, 30, 6, 16);
                target.scheduler(at, &report_stats(4, 3, 7, 16));
                dp4_b.push(target);
                dp4_b_pages.push(ep);
            }
            tp4.retire();
            for r in 0..4_u32 {
                assert_eq!(
                    gauge_at(r, 0),
                    Some(16.0),
                    "surviving scale-up DP4 gauge ({r},0) must remain live after tp4 retire"
                );
            }
            assert_eq!(
                sum_metric(recorder.store(), "generation_tokens_total"),
                460.0 + 200.0 + 100.0 + 300.0 + 300.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_spec_verify_committed_tokens_total"),
                160.0 + 80.0 + 40.0 + 120.0 + 120.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_request_imports_total"),
                40.0 + 20.0 + 12.0 + 12.0
            );
            assert_eq!(
                sum_metric(recorder.store(), "hlse_batches_total"),
                80.0 + 40.0 + 25.0 + 28.0
            );

            stop_scraper.store(true, Ordering::Release);
            scraper.join().unwrap();
            (dp4_b, dp4_b_pages)
        });

        // Phase 5: Concurrent full deployment shutdown of all 4 surviving targets with no
        // successor must cleanly remove every counter and gauge from `/metrics` (zero leaks).
        let (dp4_b, _dp4_b_pages) = final_dp4;
        let shutdown_barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|shutdown_scope| {
            for target in dp4_b {
                let b = Arc::clone(&shutdown_barrier);
                shutdown_scope.spawn(move || {
                    b.wait();
                    target.retire();
                });
            }
        });
        for metric in tracked {
            assert_eq!(
                sum_metric(recorder.store(), metric),
                0.0,
                "counter {metric} leaked on /metrics after full multi-replica shutdown"
            );
        }
        for r in 0..4_u32 {
            assert_eq!(gauge_at(r, 0), None);
        }
    }
}
