//! The instrumentation an epoch change reads: the schedulers' statistics kept over the spans their
//! consumers read back, the rates an epoch computes at, and the samples they are read from. It is
//! not part of the change mechanism; the mechanism reads it.
//!
//! Every record notifies the readers ([`Observer::records`]): a consumer decides as each report
//! arrives, never at an interval of its own. The span a report covers is the time since its
//! scheduler's previous report, as the reports arrive, so no report period is assumed.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use proto::admin::{Rates, ReplicaReading, TrialReport};
use proto::report::SchedulerStats;
use tokio::sync::watch;

use crate::observation::record::Recorder;

/// One statistics report of one scheduler of one epoch: the interval's host-observed batch
/// time, batches and query tokens.
pub(crate) struct Sample {
    pub(crate) at: Instant,
    /// The scheduler's previous report of the epoch, where this one's interval began; `None`
    /// for its first.
    pub(crate) since: Option<Instant>,
    pub(crate) epoch: u64,
    pub(crate) scheduler: u32,
    pub(crate) batch_us: u64,
    pub(crate) batches: u64,
    pub(crate) tokens: u64,
}

impl Sample {
    /// The report's own rates: its average step and, when its interval is known and not empty,
    /// its throughput over that interval; `None` for a report of no batch.
    pub(crate) fn rates(&self) -> Option<Rates> {
        if self.batches == 0 {
            return None;
        }
        let tokens_per_second = self
            .since
            .map(|since| self.at.saturating_duration_since(since))
            .filter(|interval| !interval.is_zero())
            .map(|interval| self.tokens as f64 / interval.as_secs_f64());
        Some(Rates {
            step_us: self.batch_us as f64 / self.batches as f64,
            tokens_per_second,
        })
    }
}

/// The schedulers' statistics of every epoch of one replica, kept for the longest span a reader
/// reads back ([`Observer::retain`]), from which a trial reads the previous epoch's baseline and
/// its own rates, and the transfers' control their step times.
pub(crate) struct Observer {
    /// The reports of the last retention, in the order of their stamps. A scheduler's latest
    /// report of an epoch is where its next one's interval begins.
    samples: std::sync::Mutex<VecDeque<Sample>>,
    /// How long a sample is kept after it arrived, in nanoseconds; it only grows
    /// ([`Self::retain`]).
    retention_ns: AtomicU64,
    /// Each `(epoch, scheduler)`'s free positions (tokens) in its latest report: those a request
    /// it admits now can take, free or held by cached blocks no request holds (`Pages::positions`).
    /// Keyed by `(epoch, scheduler)` so a draining predecessor epoch never overwrites a live
    /// successor epoch's free positions during hot switchovers.
    free: std::sync::Mutex<BTreeMap<(u64, u32), u64>>,
    /// Counts the records, which every reader waits on to decide as each one arrives.
    records: watch::Sender<u64>,
}

impl Observer {
    /// An observer that keeps each report for `retention` after it arrived.
    pub(crate) fn new(retention: Duration) -> Self {
        Self {
            samples: std::sync::Mutex::new(VecDeque::new()),
            retention_ns: AtomicU64::new(nanoseconds(retention)),
            free: std::sync::Mutex::new(BTreeMap::new()),
            records: watch::Sender::new(0),
        }
    }

    /// Keeps reports for `span` at least from now on: a reader that reads back further than the
    /// observer kept reads what it kept.
    pub(crate) fn retain(&self, span: Duration) {
        self.retention_ns
            .fetch_max(nanoseconds(span), Ordering::Relaxed);
    }

    /// The records as they arrive: the receiver changes with every one.
    pub(crate) fn records(&self) -> watch::Receiver<u64> {
        self.records.subscribe()
    }

    /// Records the report of scheduler `scheduler` of `epoch`, and notifies the readers.
    pub(crate) fn record(&self, epoch: u64, scheduler: u32, stats: &SchedulerStats) {
        // What a request routed to the scheduler can take, in positions: its cached blocks no
        // request holds count, as its shortages give them up once the request is admitted.
        let free = stats.device_pages.positions;
        service::lock(&self.free).insert((epoch, scheduler), free);
        {
            // The sample is stamped under the lock, so the samples stand in the order of their
            // stamps and a reader that reads up to an instant it took before locking misses none
            // it will not read next time: a stamp taken before the lock could fall before that
            // instant while the sample is pushed after the reader's pass.
            let mut samples = service::lock(&self.samples);
            let now = Instant::now();
            // Every sample stays as long as its scheduler's latest one would, so the latest
            // sample of this scheduler and epoch that is kept is its previous report.
            let since = samples
                .iter()
                .rev()
                .find(|sample| sample.epoch == epoch && sample.scheduler == scheduler)
                .map(|sample| sample.at);
            samples.push_back(Sample {
                at: now,
                since,
                epoch,
                scheduler,
                batch_us: stats.batch_roundtrip_us,
                batches: stats.batch_count,
                tokens: stats.batch_tokens,
            });
            let retention = Duration::from_nanos(self.retention_ns.load(Ordering::Relaxed));
            while samples
                .front()
                .is_some_and(|sample| now.duration_since(sample.at) > retention)
            {
                samples.pop_front();
            }
        }
        self.records.send_modify(|records| *records += 1);
    }

    /// The positions a request routed to `scheduler` of `epoch` can take in its latest report
    /// (`Pages::positions`), or `None` before its first.
    pub(crate) fn free_positions_for(&self, epoch: u64, scheduler: u32) -> Option<u64> {
        service::lock(&self.free).get(&(epoch, scheduler)).copied()
    }

    /// `epoch`'s rates over the reports it made in `[from, until)`; `None` without a batch among
    /// them. The throughput is the tokens of the reports whose interval is known over the span
    /// those intervals cover: from the earliest interval's start to the latest report.
    pub(crate) fn rates_between(&self, epoch: u64, from: Instant, until: Instant) -> Option<Rates> {
        let (mut batch_us, mut batches) = (0_u64, 0_u64);
        let mut tokens = 0_u64;
        let mut covered: Option<(Instant, Instant)> = None;
        self.samples(epoch, from, until, |sample| {
            batch_us += sample.batch_us;
            batches += sample.batches;
            if let Some(since) = sample.since {
                tokens += sample.tokens;
                covered = Some(match covered {
                    Some((start, end)) => (start.min(since), end.max(sample.at)),
                    None => (since, sample.at),
                });
            }
        });
        if batches == 0 {
            return None;
        }
        let tokens_per_second = covered
            .map(|(start, end)| end.saturating_duration_since(start))
            .filter(|span| !span.is_zero())
            .map(|span| tokens as f64 / span.as_secs_f64());
        Some(Rates {
            step_us: batch_us as f64 / batches as f64,
            tokens_per_second,
        })
    }

    /// Calls `visit` with every report of `epoch` made in `[from, until)`, in the order they
    /// arrived.
    pub(crate) fn samples(
        &self,
        epoch: u64,
        from: Instant,
        until: Instant,
        mut visit: impl FnMut(&Sample),
    ) {
        for sample in service::lock(&self.samples)
            .iter()
            .filter(|sample| sample.epoch == epoch && sample.at >= from && sample.at < until)
        {
            visit(sample);
        }
    }
}

/// `span` in whole nanoseconds, saturating at `u64::MAX` (some 584 years).
fn nanoseconds(span: Duration) -> u64 {
    u64::try_from(span.as_nanos()).unwrap_or(u64::MAX)
}

/// The span an observer keeps for a deployment configured by `config`: the longest a reader reads
/// back from a report's arrival. A trial's baseline is the `baseline` before the switch began,
/// read once the switch's drain ended: when an explicit `kv_cache_config.lease` is configured, its
/// bound is added to `baseline`; when unset, `admin_config.node_lease` is never substituted.
pub(crate) fn span(config: &crate::config::Config) -> Duration {
    let drain_bound = config.engine.kv_cache.lease.unwrap_or(Duration::ZERO);
    config.service.update.baseline.saturating_add(drain_bound)
}

/// Waits for the next record of any of `records`; never when there is none to wait on, or once
/// every observer they read is gone.
pub(crate) async fn next_record(records: &mut [watch::Receiver<u64>]) {
    let waits: Vec<_> = records
        .iter_mut()
        .map(|records| Box::pin(records.changed()))
        .collect();
    if waits.is_empty() {
        return std::future::pending().await;
    }
    let (changed, _, _) = futures::future::select_all(waits).await;
    if changed.is_err() {
        std::future::pending::<()>().await;
    }
}

/// One replica's reports a trial reads: the epoch serving it and its pre-switch baseline.
pub(crate) struct TrialBaseline {
    pub(crate) observer: Arc<Observer>,
    pub(crate) epoch: u64,
    pub(crate) baseline: Option<Rates>,
}

impl TrialBaseline {
    /// Captures `previous`'s rates over the `span` up to `switch`, when the switch began (the
    /// deployment's `update_config.baseline`).
    pub(crate) fn new(
        observer: Arc<Observer>,
        epoch: u64,
        previous: Option<u64>,
        span: Duration,
        switch: Instant,
    ) -> Self {
        let baseline = previous.and_then(|previous| {
            let from = switch.checked_sub(span).unwrap_or(switch);
            observer.rates_between(previous, from, switch)
        });
        Self {
            observer,
            epoch,
            baseline,
        }
    }
}

/// Latest raw observation reading captured for an active update trial (no threshold verdicts).
struct Reading {
    requests: (u64, u64),
    rates: Vec<Option<Rates>>,
}

/// What the controllers judging an update on trial are called with (`TuneControllers`): the
/// trial's readings themselves reach them as the deployment's series ([`Trial::sample`]).
pub(crate) struct TrialSample {
    /// The options the controllers read: the target's, which `options` encodes.
    pub(crate) read: hlse::options::Options,
    pub(crate) options: Vec<u8>,
    pub(crate) trial: Vec<u8>,
    pub(crate) kept: Vec<u8>,
    pub(crate) now_ns: u64,
}

/// Builds the deployment [`hlse::options::Options`] passed to controllers from `config`, with
/// the update's step options and, when the call judges one side of a trial, that `side` as
/// extra options.
pub(crate) fn controller_options(
    config: &crate::config::Config,
    side: Option<&str>,
) -> hlse::options::Options {
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    let mut extra = BTreeMap::new();
    // The step options of an update, which a controller's answer during an epoch update's trial
    // steers it by (`crate::updates::steer`), and which otherwise change as any option does.
    let update = &config.service.update;
    let named = |value: serde_json::Value| value.as_str().map(str::to_owned);
    if let Some(in_flight) = serde_json::to_value(update.in_flight).ok().and_then(named) {
        extra.insert("update_config.in_flight".to_owned(), in_flight);
    }
    extra.insert("update_config.share".to_owned(), update.share.to_string());
    if let Some(endpoint) = config
        .diagnostics
        .kv_events
        .endpoint
        .as_deref()
        .filter(|ep| !ep.is_empty())
    {
        extra.insert("kv_events_config.endpoint".to_owned(), endpoint.to_owned());
    }
    if let Some(side) = side {
        extra.insert("trial.side".to_owned(), side.to_owned());
    }
    hlse::options::Options {
        model: config.checkpoint.model.clone().unwrap_or_default(),
        max_model_len: config
            .checkpoint
            .max_model_len
            .map_or(0, std::num::NonZeroU32::get),
        max_num_batched_tokens: config
            .engine
            .max_num_batched_tokens
            .map_or(0, |t| count(t.get())),
        max_running_requests: count(config.engine.max_running_requests.get()),
        chunked_prefill_size: config
            .engine
            .scheduler
            .chunked_prefill_size
            .map_or(u32::MAX, |s| count(s.get())),
        tensor_parallel_size: count(config.placement.tensor_parallel_size.get()),
        data_parallel_size: count(config.placement.data_parallel_size.get()),
        balance_abs_threshold: count(config.engine.scheduler.balance_abs_threshold),
        balance_rel_threshold: config.engine.scheduler.balance_rel_threshold,
        extra,
    }
}

/// The configuration a controller's answer submits: `config`, the serving revision's, with each
/// option the controller changed — those whose value in `proposed` differs from `read`, the
/// options it was called with ([`controller_options`]) — at the value it returned, and every
/// other option at `config`'s. So controllers that change different options do not undo one
/// another, nor the revisions applied since they read the options.
///
/// A count of `0` states no value of an option that may be unset (`max_model_len`,
/// `max_num_batched_tokens`), and a chunk of `u32::MAX` no chunk; `model` empty states none.
///
/// # Errors
///
/// An answer the configuration cannot state, naming the option: a count of `0` of an option
/// that must be stated (`max_running_requests`, the parallel sizes), or a change of an extra
/// option other than the update's step options (`update_config.share`, `in_flight`), such as
/// the trial's side.
pub(crate) fn tuned_config(
    config: &crate::config::Config,
    read: &hlse::options::Options,
    proposed: &hlse::options::Options,
) -> Result<crate::config::Config, String> {
    use std::num::{NonZeroU32, NonZeroUsize};

    let stated = |name: &str, value: u32| {
        NonZeroUsize::new(value as usize)
            .ok_or_else(|| format!("`{name}` of 0: the option must be stated"))
    };
    let mut next = config.clone();

    if proposed.model != read.model {
        next.checkpoint.model = (!proposed.model.is_empty()).then(|| proposed.model.clone());
    }
    if proposed.max_model_len != read.max_model_len {
        next.checkpoint.max_model_len = NonZeroU32::new(proposed.max_model_len);
    }
    if proposed.max_num_batched_tokens != read.max_num_batched_tokens {
        next.engine.max_num_batched_tokens =
            NonZeroUsize::new(proposed.max_num_batched_tokens as usize);
    }
    if proposed.max_running_requests != read.max_running_requests {
        next.engine.max_running_requests =
            stated("max_running_requests", proposed.max_running_requests)?;
    }
    if proposed.chunked_prefill_size != read.chunked_prefill_size {
        next.engine.scheduler.chunked_prefill_size = match proposed.chunked_prefill_size {
            u32::MAX => None,
            size => Some(stated("chunked_prefill_size", size)?),
        };
    }
    if proposed.tensor_parallel_size != read.tensor_parallel_size {
        next.placement.tensor_parallel_size =
            stated("tensor_parallel_size", proposed.tensor_parallel_size)?;
    }
    if proposed.data_parallel_size != read.data_parallel_size {
        next.placement.data_parallel_size =
            stated("data_parallel_size", proposed.data_parallel_size)?;
    }
    if proposed.balance_abs_threshold != read.balance_abs_threshold {
        next.engine.scheduler.balance_abs_threshold = proposed.balance_abs_threshold as usize;
    }
    if proposed.balance_rel_threshold.to_bits() != read.balance_rel_threshold.to_bits() {
        let value = proposed.balance_rel_threshold;
        if !value.is_finite() || value < 0.0 {
            return Err(format!(
                "`balance_rel_threshold` of {value}: must be finite and non-negative"
            ));
        }
        next.engine.scheduler.balance_rel_threshold = value;
    }

    fn named<T: serde::de::DeserializeOwned>(key: &str, value: &str) -> Result<T, String> {
        serde_json::from_value(serde_json::Value::String(value.to_owned()))
            .map_err(|error| format!("`{key}` of `{value}`: {error}"))
    }
    let number = |key: &str, value: &str| {
        value
            .parse::<f64>()
            .map_err(|error| format!("`{key}` of `{value}`: {error}"))
    };

    // The extra options are read-only views of the configuration but for the update's step
    // options, which the configuration states.
    let keys: std::collections::BTreeSet<&String> =
        read.extra.keys().chain(proposed.extra.keys()).collect();
    for key in keys {
        let value = proposed.extra.get(key);
        if value == read.extra.get(key) {
            continue;
        }
        match (key.as_str(), value) {
            ("update_config.share", Some(value)) => {
                next.service.update.share = number(key, value)?;
            }
            ("update_config.in_flight", Some(value)) => {
                next.service.update.in_flight = named(key, value)?;
            }
            _ => return Err(format!("`{key}` is not an option a controller sets")),
        }
    }
    Ok(next)
}

/// The measurement of an active update trial: the kept side's baselines, and the trial's
/// readings, which it publishes as the deployment's series for the controllers that judge the
/// trial (`hlse::controller::TRIAL_*`) and states in the update's status ([`TrialReport`]).
/// It decides nothing: the thresholds are the judging controller's own.
pub(crate) struct Trial {
    baselines: Vec<TrialBaseline>,
    /// The deployment's writer of its series, which the trial's readings are published to.
    recorder: Option<Recorder>,
    began: Instant,
    /// When the trial began, in nanoseconds since the UNIX epoch: the controllers' clock.
    began_ns: u64,
    /// The requests that had ended, and failed, when the trial began.
    counts: (u64, u64),
    /// Up to when the trial's readings are published: the reports that arrived before it and
    /// the requests counted by [`Self::published_counts`].
    published: Instant,
    published_counts: (u64, u64),
    target_options: hlse::options::Options,
    kept_options: hlse::options::Options,
    reading: Option<Reading>,
}

impl Trial {
    /// Starts the measurement of an update's trial over `baselines`, the requests having ended
    /// and failed `counts` so far.
    pub(crate) fn begin(
        baselines: Vec<TrialBaseline>,
        counts: (u64, u64),
        target_options: hlse::options::Options,
        kept_options: hlse::options::Options,
    ) -> Self {
        let began = Instant::now();
        Self {
            baselines,
            recorder: None,
            began,
            began_ns: crate::clock::now_unix_nanos(),
            counts,
            published: began,
            published_counts: counts,
            target_options,
            kept_options,
            reading: None,
        }
    }

    /// A receiver of the readings of each replica the trial judges: each changes with every
    /// report of that replica's schedulers.
    pub(crate) fn readings(&self) -> Vec<watch::Receiver<u64>> {
        self.baselines
            .iter()
            .map(|replica| replica.observer.records())
            .collect()
    }

    /// Publishes the trial's readings through `recorder`, the deployment's writer of its series.
    pub(crate) fn over(mut self, recorder: Recorder) -> Self {
        self.recorder = Some(recorder);
        self
    }

    /// Publishes the trial's readings since its previous sample, the requests having ended and
    /// failed `counts` so far, and returns what the controllers that judge it are called with.
    ///
    /// Each report a scheduler of the target made since is published as one observation of its
    /// step and throughput beside its replica's baseline; the requests that ended since, and
    /// failed, are added to the trial's counters.
    pub(crate) fn sample(&mut self, counts: (u64, u64)) -> Option<TrialSample> {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(self.began);

        if let Some(recorder) = &self.recorder {
            recorder.trial_requests(
                counts.0.saturating_sub(self.published_counts.0),
                counts.1.saturating_sub(self.published_counts.1),
            );
            for (index, replica) in self.baselines.iter().enumerate() {
                let index = u32::try_from(index).unwrap_or(u32::MAX);
                replica
                    .observer
                    .samples(replica.epoch, self.published, now, |sample| {
                        if let Some(rates) = sample.rates() {
                            recorder.trial_report(index, rates, replica.baseline);
                        }
                    });
            }
        }
        self.published = now;
        self.published_counts = counts;

        // The status states each replica's rates over the trial so far.
        let rates = self
            .baselines
            .iter()
            .map(|replica| {
                replica
                    .observer
                    .rates_between(replica.epoch, self.began, now)
            })
            .collect();
        let requests = (
            counts.0.saturating_sub(self.counts.0),
            counts.1.saturating_sub(self.counts.1),
        );
        self.reading = Some(Reading { requests, rates });

        let options = hlse::abi::encode(&self.target_options).ok()?;
        let kept = hlse::abi::encode(&self.kept_options).ok()?;
        let trial_state = hlse::controller::Trial {
            kept: self.kept_options.clone(),
            since: hlse::time::Instant::from_nanos(self.began_ns),
            phase: hlse::controller::TrialPhase::Trial,
            requests_ended: requests.0,
            requests_failed: requests.1,
        };
        let trial = hlse::abi::encode(&trial_state).ok()?;
        Some(TrialSample {
            read: self.target_options.clone(),
            options,
            trial,
            kept,
            now_ns: self.began_ns.saturating_add(nanoseconds(elapsed)),
        })
    }

    /// Status view of the latest sampled readings.
    pub(crate) fn report(&self) -> TrialReport {
        let (requests_ended, requests_failed) = self
            .reading
            .as_ref()
            .map_or((0, 0), |reading| reading.requests);
        let replicas = self
            .baselines
            .iter()
            .enumerate()
            .map(|(index, replica)| ReplicaReading {
                epoch: replica.epoch,
                baseline: replica.baseline,
                rates: self
                    .reading
                    .as_ref()
                    .and_then(|reading| reading.rates.get(index).copied().flatten()),
            })
            .collect();
        TrialReport {
            seconds: self.began.elapsed().as_secs_f64(),
            requests_ended,
            requests_failed,
            replicas,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proto::report::SchedulerStats;

    fn stats(batch_us: u64, batches: u64, tokens: u64) -> SchedulerStats {
        SchedulerStats {
            batch_roundtrip_us: batch_us,
            batch_count: batches,
            batch_tokens: tokens,
            ..Default::default()
        }
    }

    /// A report counts toward the span it arrived in: the steps of a span that ended are read
    /// apart from the ones after it.
    #[test]
    fn rates_between_read_the_reports_of_one_span() {
        let observer = Observer::new(Duration::from_secs(60));
        let started = Instant::now();
        observer.record(1, 0, &stats(1_000, 10, 500));
        let ended = Instant::now();
        observer.record(1, 0, &stats(9_000, 10, 500));
        let after = Instant::now();

        let rates = observer
            .rates_between(1, started, ended)
            .expect("the span holds a report");
        assert!((rates.step_us - 100.0).abs() < 1e-9, "{rates:?}");
        let rates = observer
            .rates_between(1, ended, after)
            .expect("the span holds a report");
        assert!((rates.step_us - 900.0).abs() < 1e-9, "{rates:?}");
    }

    /// An epoch's rates average its own batches over the window, apart from another epoch's,
    /// and its throughput is read over the intervals its reports cover: a scheduler's first
    /// report covers no known interval.
    #[test]
    fn rates_average_one_epochs_batches_over_the_intervals_its_reports_cover() {
        let observer = Observer::new(Duration::from_secs(60));
        let since = Instant::now();
        observer.record(1, 0, &stats(1_000, 10, 500));
        let first = observer
            .rates_between(1, since, Instant::now())
            .expect("epoch 1 ran batches");
        assert_eq!(first.tokens_per_second, None, "{first:?}");

        observer.record(1, 0, &stats(3_000, 10, 500));
        observer.record(2, 0, &stats(90_000, 1, 1));
        let rates = observer
            .rates_between(1, since, Instant::now())
            .expect("epoch 1 ran batches");
        assert!((rates.step_us - 200.0).abs() < 1e-9, "{rates:?}");
        assert!(
            rates.tokens_per_second.is_some_and(|rate| rate > 0.0),
            "{rates:?}"
        );
        assert!(observer.rates_between(3, since, Instant::now()).is_none());
    }

    /// A scheduler offers the leader's schedule the positions its report states a request can
    /// take, as the scheduler counts them where it knows how many positions its blocks take:
    /// its pages are parts of its arenas, each holding many blocks, so they are no count of
    /// positions. A report of a full cache offers none.
    #[test]
    fn the_route_is_offered_the_positions_a_scheduler_reports_isolated_by_epoch() {
        let observer = Observer::new(Duration::from_secs(60));
        assert_eq!(observer.free_positions_for(1, 0), None);
        let report = |used: u64, positions: u64| SchedulerStats {
            device_pages: proto::report::Pages {
                used,
                capacity: 256,
                reclaimable: 0,
                positions,
            },
            ..Default::default()
        };

        observer.record(1, 0, &report(16, 400_000));
        assert_eq!(observer.free_positions_for(1, 0), Some(400_000));
        // A second epoch reporting on the same scheduler never collides with epoch 1.
        observer.record(2, 0, &report(8, 512_000));
        observer.record(1, 0, &report(256, 0));
        assert_eq!(observer.free_positions_for(1, 0), Some(0));
        assert_eq!(observer.free_positions_for(2, 0), Some(512_000));
    }

    /// Every record changes what a reader waits on, whichever observer of several it reads.
    #[tokio::test]
    async fn a_reader_wakes_on_each_record_of_any_observer() {
        let (first, second) = (
            Observer::new(Duration::from_secs(60)),
            Observer::new(Duration::from_secs(60)),
        );
        let mut records = vec![first.records(), second.records()];

        second.record(1, 0, &stats(1_000, 1, 1));
        next_record(&mut records).await;
        assert_eq!(*records[1].borrow_and_update(), 1);
        first.record(1, 0, &stats(1_000, 1, 1));
        next_record(&mut records).await;
        assert_eq!(*records[0].borrow_and_update(), 1);
    }

    /// A trial publishes each report its target's schedulers made since its previous sample as
    /// one observation of its step and throughput beside the kept side's baseline of the same
    /// replica, and the requests that ended and failed on trial as counters, once each: a
    /// report made before the trial began, or of another epoch, is not the trial's.
    #[test]
    fn a_trial_publishes_its_targets_reports_beside_the_kept_baseline() {
        use hlse::controller::{
            TRIAL_KEPT_STEP_SECONDS, TRIAL_KEPT_TOKENS_PER_SECOND, TRIAL_REQUESTS_ENDED,
            TRIAL_REQUESTS_FAILED, TRIAL_STEP_SECONDS, TRIAL_TOKENS_PER_SECOND,
        };

        let observer = Arc::new(Observer::new(Duration::from_secs(60)));
        // The kept epoch 1 served before the switch: 2 ms a step.
        observer.record(1, 0, &stats(20_000, 10, 500));
        observer.record(1, 0, &stats(20_000, 10, 500));
        let switch = Instant::now();
        let baseline = TrialBaseline::new(
            Arc::clone(&observer),
            2,
            Some(1),
            Duration::from_secs(60),
            switch,
        );
        let kept = baseline.baseline.expect("the kept epoch ran batches");
        assert!((kept.step_us - 2_000.0).abs() < 1e-9, "{kept:?}");

        // The target, epoch 2, reported once before the trial began.
        observer.record(2, 0, &stats(30_000, 10, 500));
        let recorder = crate::test_support::recorder();
        let options = controller_options(&crate::config::Config::default(), None);
        let mut trial =
            Trial::begin(vec![baseline], (10, 1), options.clone(), options).over(recorder.clone());

        // On trial: two reports of the target at 3 ms a step, one of the kept epoch.
        observer.record(2, 0, &stats(30_000, 10, 500));
        observer.record(1, 0, &stats(90_000, 10, 500));
        observer.record(2, 0, &stats(30_000, 10, 500));
        trial.sample((14, 2)).expect("the options encode");
        // A sample with no report since publishes no step again.
        let sample = trial.sample((15, 2)).expect("the options encode");
        let published = hlse::abi::decode::<hlse::controller::Trial>(&sample.trial).unwrap();
        assert_eq!(
            (published.requests_ended, published.requests_failed),
            (5, 1)
        );

        let series = recorder.store().stats();
        let read = |name: &str| series.series(name).window(Duration::from_secs(60));
        assert_eq!(read(TRIAL_STEP_SECONDS).count(), Some(2.0));
        let step = read(TRIAL_STEP_SECONDS).sum().unwrap() / 2.0;
        assert!((step - 0.003).abs() < 1e-12, "{step}");
        assert_eq!(read(TRIAL_KEPT_STEP_SECONDS).count(), Some(2.0));
        let baseline = read(TRIAL_KEPT_STEP_SECONDS).sum().unwrap() / 2.0;
        assert!((baseline - 0.002).abs() < 1e-12, "{baseline}");
        assert_eq!(read(TRIAL_TOKENS_PER_SECOND).count(), Some(2.0));
        assert_eq!(read(TRIAL_KEPT_TOKENS_PER_SECOND).count(), Some(2.0));
        assert_eq!(read(TRIAL_REQUESTS_ENDED).sum(), Some(5.0));
        assert_eq!(read(TRIAL_REQUESTS_FAILED).sum(), Some(1.0));

        let report = trial.report();
        assert_eq!((report.requests_ended, report.requests_failed), (5, 1));
        let rates = report.replicas[0].rates.expect("the target ran batches");
        assert!((rates.step_us - 3_000.0).abs() < 1e-9, "{rates:?}");
    }

    /// A controller's answer submits the serving configuration with the options the controller
    /// changed from those it read at their new values, and every other option at the serving
    /// configuration's, also one a revision applied since the controller read it.
    #[test]
    fn a_controllers_answer_changes_only_the_options_it_changed() {
        let read_config = crate::config::Config::default();
        let read = controller_options(&read_config, None);

        // A revision applied since the controller read the options changed the running bound.
        let mut serving = read_config.clone();
        serving.engine.max_running_requests = std::num::NonZeroUsize::new(64).unwrap();

        let mut proposed = read.clone();
        proposed.chunked_prefill_size = 512;
        proposed.max_num_batched_tokens = 4096;
        proposed
            .extra
            .insert("update_config.share".to_owned(), "0.5".to_owned());
        let next = tuned_config(&serving, &read, &proposed).unwrap();

        assert_eq!(
            next.engine.scheduler.chunked_prefill_size,
            std::num::NonZeroUsize::new(512)
        );
        assert_eq!(
            next.engine.max_num_batched_tokens,
            std::num::NonZeroUsize::new(4096)
        );
        assert!((next.service.update.share - 0.5).abs() < f64::EPSILON);
        assert_eq!(next.engine.max_running_requests.get(), 64);
        assert_eq!(
            next.placement.tensor_parallel_size,
            serving.placement.tensor_parallel_size
        );
        assert_eq!(next.checkpoint.model, serving.checkpoint.model);

        // The answer that changes nothing submits the serving configuration as it is.
        assert_eq!(tuned_config(&serving, &read, &read).unwrap(), serving);
    }

    /// An answer the configuration cannot state is refused, naming the option: a required count
    /// of 0, or a change of a read-only extra option.
    #[test]
    fn a_controllers_answer_the_configuration_cannot_state_is_refused() {
        let config = crate::config::Config::default();
        let read = controller_options(&config, None);

        let mut none_running = read.clone();
        none_running.max_running_requests = 0;
        let refusal = tuned_config(&config, &read, &none_running).unwrap_err();
        assert!(refusal.contains("max_running_requests"), "{refusal}");

        let mut side = read.clone();
        side.extra
            .insert("trial.side".to_owned(), "kept".to_owned());
        let refusal = tuned_config(&config, &read, &side).unwrap_err();
        assert!(refusal.contains("trial.side"), "{refusal}");
    }

    #[test]
    fn observer_span_adds_explicit_kv_lease_without_substituting_node_lease() {
        let mut config = crate::config::Config::default();
        config.service.update.baseline = Duration::from_secs(20);
        config.service.admin.node_lease = Duration::from_secs(12);
        config.engine.kv_cache.lease = None;
        assert_eq!(span(&config), Duration::from_secs(20));

        config.engine.kv_cache.lease = Some(Duration::from_secs(45));
        assert_eq!(span(&config), Duration::from_secs(65));
    }

    #[test]
    fn controller_options_exposes_kv_events_endpoint_as_read_only_extra() {
        let mut config = crate::config::Config::default();
        let without = controller_options(&config, None);
        assert!(!without.extra.contains_key("kv_events_config.endpoint"));

        config.diagnostics.kv_events.endpoint = Some("tcp://127.0.0.1:5557".to_owned());
        let with = controller_options(&config, None);
        assert_eq!(
            with.extra
                .get("kv_events_config.endpoint")
                .map(String::as_str),
            Some("tcp://127.0.0.1:5557")
        );
        // Unchanged read-only extra round-trips through `tuned_config`; mutating it is refused.
        assert_eq!(tuned_config(&config, &with, &with).unwrap(), config);
        let mut mutated = with.clone();
        mutated.extra.insert(
            "kv_events_config.endpoint".to_owned(),
            "tcp://127.0.0.1:9999".to_owned(),
        );
        let err = tuned_config(&config, &with, &mutated).unwrap_err();
        assert!(err.contains("kv_events_config.endpoint"), "{err}");
    }
}
