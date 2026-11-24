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

use proto::admin::{Rates, ReplicaReading, RollbackConfig, TrialReport};
use proto::report::SchedulerStats;
use proto::request::wire::SeriesSnapshot;
use tokio::sync::watch;

use crate::observation::Stats;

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
    /// Each scheduler's device pages free in its latest report, of whichever epoch: what the
    /// leader's schedule reads as a group's free positions.
    free: std::sync::Mutex<BTreeMap<u32, u64>>,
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
        let free = stats
            .device_pages
            .capacity
            .saturating_sub(stats.device_pages.used);
        service::lock(&self.free).insert(scheduler, free);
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

    /// The device pages free on `scheduler` in its latest report, or `None` before its first.
    pub(crate) fn free_pages(&self, scheduler: u32) -> Option<u64> {
        service::lock(&self.free).get(&scheduler).copied()
    }

    /// `epoch`'s rates over the `window` before now, from `since` on; `None` without a batch in
    /// it.
    pub(crate) fn rates(&self, epoch: u64, since: Instant, window: Duration) -> Option<Rates> {
        let now = Instant::now();
        let from = since.max(now.checked_sub(window).unwrap_or(since));
        self.rates_between(epoch, from, now)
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

/// The span an observer keeps for a deployment whose updates `options` configure: the longest a
/// reader reads back from a report's arrival. A trial's baseline is the `rollback.window` before
/// the switch began, read once the switch's drain ended; the transfers' control reads its
/// `baseline` before the preparation began.
pub(crate) fn span(options: &crate::config::UpdateConfig) -> Duration {
    let trial =
        options.rollback.window.unwrap_or_default() + Duration::from_secs_f64(options.drain_s);
    trial.max(options.baseline)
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
pub(crate) struct Baseline {
    pub(crate) observer: Arc<Observer>,
    pub(crate) epoch: u64,
    pub(crate) baseline: Option<Rates>,
}

impl Baseline {
    /// Captures `previous`'s baseline over `window` up to `switch`, when the switch began.
    pub(crate) fn new(
        observer: Arc<Observer>,
        epoch: u64,
        previous: Option<u64>,
        window: Option<Duration>,
        switch: Instant,
    ) -> Self {
        let baseline = window.zip(previous).and_then(|(window, previous)| {
            let from = switch.checked_sub(window).unwrap_or(switch);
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

/// Snapshot handed by the daemon to the engine's wasm `ControllerHost` (`TuneControllers`).
pub(crate) struct TrialSample {
    /// The options the controllers read: the target's, which `options` encodes.
    pub(crate) read: evoserve::options::Options,
    pub(crate) options: Vec<u8>,
    pub(crate) trial: Vec<u8>,
    pub(crate) kept: Vec<u8>,
    pub(crate) now_ns: u64,
    pub(crate) series: Vec<SeriesSnapshot>,
}

/// Builds the deployment [`evoserve::options::Options`] passed to controllers, encoding
/// `rollback` threshold parameters into `Options::extra`.
pub(crate) fn controller_options(
    config: &crate::config::Config,
    rollback: &RollbackConfig,
    side: Option<&str>,
) -> evoserve::options::Options {
    let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    let mut extra = BTreeMap::new();
    extra.insert(
        "worker_config.compare_tolerance".to_owned(),
        config.worker_config.compare_tolerance.to_string(),
    );
    if let Some(rate) = rollback.failure_rate {
        extra.insert("rollback.failure_rate".to_owned(), rate.to_string());
    }
    if let Some(regression) = rollback.step_time_regression {
        extra.insert(
            "rollback.step_time_regression".to_owned(),
            regression.to_string(),
        );
    }
    if let Some(regression) = rollback.throughput_regression {
        extra.insert(
            "rollback.throughput_regression".to_owned(),
            regression.to_string(),
        );
    }
    if let Some(window) = rollback.window {
        extra.insert(
            "rollback.window_ns".to_owned(),
            window.as_nanos().to_string(),
        );
    }
    for (name, bound) in &rollback.metrics {
        extra.insert(format!("rollback.metric.{name}"), bound.to_string());
    }
    if rollback.target_lost == proto::admin::TargetLost::Relaunch {
        extra.insert("rollback.target_lost".to_owned(), "relaunch".to_owned());
    }
    // The step options of an update, which a controller's answer during an epoch update's trial
    // steers it by (`crate::updates::steer`), and which otherwise change as any option does.
    let update = &config.update_config;
    let named = |value: serde_json::Value| value.as_str().map(str::to_owned);
    if let Some(keeps) = serde_json::to_value(update.previous_epoch)
        .ok()
        .and_then(named)
    {
        extra.insert("update_config.previous_epoch".to_owned(), keeps);
    }
    if let Some(in_flight) = serde_json::to_value(update.in_flight).ok().and_then(named) {
        extra.insert("update_config.in_flight".to_owned(), in_flight);
    }
    extra.insert(
        "update_config.drain_s".to_owned(),
        update.drain_s.to_string(),
    );
    extra.insert("update_config.share".to_owned(), update.share.to_string());
    if let Some(side) = side {
        extra.insert("trial.side".to_owned(), side.to_owned());
    }
    evoserve::options::Options {
        model: config.model.clone().unwrap_or_default(),
        max_model_len: config.max_model_len.map_or(0, std::num::NonZeroU32::get),
        max_num_batched_tokens: config.max_num_batched_tokens.map_or(0, |t| count(t.get())),
        max_running_requests: count(config.max_running_requests.get()),
        chunked_prefill_size: config
            .scheduler_config
            .chunked_prefill_size
            .map_or(u32::MAX, |s| count(s.get())),
        tensor_parallel_size: count(config.tensor_parallel_size.get()),
        data_parallel_size: count(config.data_parallel_size.get()),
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
/// option other than `worker_config.compare_tolerance` and the update's step options
/// (`update_config.share`, `previous_epoch`, `in_flight`, `drain_s`), which reads the rollback
/// thresholds and the trial's side.
pub(crate) fn tuned_config(
    config: &crate::config::Config,
    read: &evoserve::options::Options,
    proposed: &evoserve::options::Options,
) -> Result<crate::config::Config, String> {
    use std::num::{NonZeroU32, NonZeroUsize};

    let stated = |name: &str, value: u32| {
        NonZeroUsize::new(value as usize)
            .ok_or_else(|| format!("`{name}` of 0: the option must be stated"))
    };
    let mut next = config.clone();

    if proposed.model != read.model {
        next.model = (!proposed.model.is_empty()).then(|| proposed.model.clone());
    }
    if proposed.max_model_len != read.max_model_len {
        next.max_model_len = NonZeroU32::new(proposed.max_model_len);
    }
    if proposed.max_num_batched_tokens != read.max_num_batched_tokens {
        next.max_num_batched_tokens = NonZeroUsize::new(proposed.max_num_batched_tokens as usize);
    }
    if proposed.max_running_requests != read.max_running_requests {
        next.max_running_requests = stated("max_running_requests", proposed.max_running_requests)?;
    }
    if proposed.chunked_prefill_size != read.chunked_prefill_size {
        next.scheduler_config.chunked_prefill_size = match proposed.chunked_prefill_size {
            u32::MAX => None,
            size => Some(stated("chunked_prefill_size", size)?),
        };
    }
    if proposed.tensor_parallel_size != read.tensor_parallel_size {
        next.tensor_parallel_size = stated("tensor_parallel_size", proposed.tensor_parallel_size)?;
    }
    if proposed.data_parallel_size != read.data_parallel_size {
        next.data_parallel_size = stated("data_parallel_size", proposed.data_parallel_size)?;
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

    // The extra options are read-only views of the configuration but for the comparison
    // tolerance and the update's step options, which the configuration states.
    let keys: std::collections::BTreeSet<&String> =
        read.extra.keys().chain(proposed.extra.keys()).collect();
    for key in keys {
        let value = proposed.extra.get(key);
        if value == read.extra.get(key) {
            continue;
        }
        match (key.as_str(), value) {
            ("worker_config.compare_tolerance", Some(value)) => {
                next.worker_config.compare_tolerance = value
                    .parse()
                    .map_err(|error| format!("`{key}` of `{value}`: {error}"))?;
            }
            ("update_config.share", Some(value)) => {
                next.update_config.share = number(key, value)?;
            }
            ("update_config.drain_s", Some(value)) => {
                next.update_config.drain_s = number(key, value)?;
            }
            ("update_config.previous_epoch", Some(value)) => {
                next.update_config.previous_epoch = named(key, value)?;
            }
            ("update_config.in_flight", Some(value)) => {
                next.update_config.in_flight = named(key, value)?;
            }
            _ => return Err(format!("`{key}` is not an option a controller sets")),
        }
    }
    Ok(next)
}

/// Neutral observation state of an active update trial: records baselines and builds
/// [`TrialSample`] snapshots for the `trial` controller and [`TrialReport`] status views.
pub(crate) struct Trial {
    thresholds: RollbackConfig,
    baselines: Vec<Baseline>,
    stats: Option<Stats>,
    began: Instant,
    /// When the trial began, in nanoseconds since the UNIX epoch: the controllers' clock.
    began_ns: u64,
    counts: (u64, u64),
    target_options: evoserve::options::Options,
    kept_options: evoserve::options::Options,
    reading: Option<Reading>,
}

impl Trial {
    /// Starts neutral observation tracking for an update trial.
    pub(crate) fn begin(
        thresholds: RollbackConfig,
        baselines: Vec<Baseline>,
        counts: (u64, u64),
        target_options: evoserve::options::Options,
        kept_options: evoserve::options::Options,
    ) -> Self {
        Self {
            thresholds,
            baselines,
            stats: None,
            began: Instant::now(),
            began_ns: super::controllers::unix_nanos(),
            counts,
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

    /// Attaches the deployment's observation time-series store for metric sampling.
    pub(crate) fn over(mut self, stats: Stats) -> Self {
        self.stats = Some(stats);
        self
    }

    /// Samples current trial rates, request counts, and metric series into a [`TrialSample`]
    /// for the `trial` controller without making any threshold verdict.
    pub(crate) fn sample(&mut self, counts: (u64, u64)) -> Option<TrialSample> {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(self.began);
        let window = self.thresholds.window;
        let rates: Vec<Option<Rates>> = self
            .baselines
            .iter()
            .map(|replica| {
                window.and_then(|window| replica.observer.rates(replica.epoch, self.began, window))
            })
            .collect();
        let requests = (
            counts.0.saturating_sub(self.counts.0),
            counts.1.saturating_sub(self.counts.1),
        );

        let mut series = Vec::new();
        let push_scalar = |out: &mut Vec<SeriesSnapshot>, name: &str, value: f64| {
            out.push(SeriesSnapshot {
                name: name.to_owned(),
                quantile_p50: value,
                quantile_p99: value,
                rate: value,
                sum: value,
                max: value,
                count: 1,
            });
        };
        push_scalar(&mut series, "trial.requests_ended", requests.0 as f64);
        push_scalar(&mut series, "trial.requests_failed", requests.1 as f64);

        // Expose worst-case replica ratio relative to its baseline so multi-replica trials judge
        // every replica conservatively through the single controller series interface.
        let mut step_pair: Option<(f64, f64)> = None;
        let mut tps_pair: Option<(f64, f64)> = None;
        for (replica, current) in self.baselines.iter().zip(&rates) {
            let (Some(base), Some(cur)) = (replica.baseline, current) else {
                continue;
            };
            if base.step_us > 0.0 {
                let ratio = cur.step_us / base.step_us;
                if step_pair.is_none_or(|(b, c)| ratio > c / b) {
                    step_pair = Some((base.step_us, cur.step_us));
                }
            }
            if let (Some(base_tps), Some(cur_tps)) = (base.tokens_per_second, cur.tokens_per_second)
                && base_tps > 0.0
            {
                let ratio = cur_tps / base_tps;
                if tps_pair.is_none_or(|(b, c)| ratio < c / b) {
                    tps_pair = Some((base_tps, cur_tps));
                }
            }
        }
        if let Some((base, cur)) = step_pair {
            push_scalar(&mut series, "trial.step_us.kept", base);
            push_scalar(&mut series, "trial.step_us", cur);
        }
        if let Some((base, cur)) = tps_pair {
            push_scalar(&mut series, "trial.tokens_per_second.kept", base);
            push_scalar(&mut series, "trial.tokens_per_second", cur);
        }
        if let Some(stats) = &self.stats {
            for name in self.thresholds.metrics.keys() {
                if let Some(added) = stats.series(name).window(elapsed).sum() {
                    push_scalar(&mut series, name, added);
                }
            }
        }

        self.reading = Some(Reading { requests, rates });

        let options = evoserve::abi::encode(&self.target_options).ok()?;
        let kept = evoserve::abi::encode(&self.kept_options).ok()?;
        let trial_state = evoserve::controller::Trial {
            kept: self.kept_options.clone(),
            since: evoserve::time::Instant::from_nanos(self.began_ns),
            phase: evoserve::controller::TrialPhase::Trial,
        };
        let trial = evoserve::abi::encode(&trial_state).ok()?;
        Some(TrialSample {
            read: self.target_options.clone(),
            options,
            trial,
            kept,
            now_ns: self.began_ns.saturating_add(nanoseconds(elapsed)),
            series,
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
            thresholds: self.thresholds.clone(),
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
            .rates(1, since, Duration::from_secs(60))
            .expect("epoch 1 ran batches");
        assert_eq!(first.tokens_per_second, None, "{first:?}");

        observer.record(1, 0, &stats(3_000, 10, 500));
        observer.record(2, 0, &stats(90_000, 1, 1));
        let rates = observer
            .rates(1, since, Duration::from_secs(60))
            .expect("epoch 1 ran batches");
        assert!((rates.step_us - 200.0).abs() < 1e-9, "{rates:?}");
        assert!(
            rates.tokens_per_second.is_some_and(|rate| rate > 0.0),
            "{rates:?}"
        );
        assert!(observer.rates(3, since, Duration::from_secs(60)).is_none());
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

    /// A controller's answer submits the serving configuration with the options the controller
    /// changed from those it read at their new values, and every other option at the serving
    /// configuration's, also one a revision applied since the controller read it.
    #[test]
    fn a_controllers_answer_changes_only_the_options_it_changed() {
        let read_config = crate::config::Config::default();
        let rollback = RollbackConfig::default();
        let read = controller_options(&read_config, &rollback, None);

        // A revision applied since the controller read the options changed the running bound.
        let mut serving = read_config.clone();
        serving.max_running_requests = std::num::NonZeroUsize::new(64).unwrap();

        let mut proposed = read.clone();
        proposed.chunked_prefill_size = 512;
        proposed.max_num_batched_tokens = 4096;
        proposed.extra.insert(
            "worker_config.compare_tolerance".to_owned(),
            "0.03".to_owned(),
        );
        let next = tuned_config(&serving, &read, &proposed).unwrap();

        assert_eq!(
            next.scheduler_config.chunked_prefill_size,
            std::num::NonZeroUsize::new(512)
        );
        assert_eq!(next.max_num_batched_tokens, std::num::NonZeroUsize::new(4096));
        assert!((next.worker_config.compare_tolerance - 0.03).abs() < f32::EPSILON);
        assert_eq!(next.max_running_requests.get(), 64);
        assert_eq!(next.tensor_parallel_size, serving.tensor_parallel_size);
        assert_eq!(next.model, serving.model);

        // The answer that changes nothing submits the serving configuration as it is.
        assert_eq!(tuned_config(&serving, &read, &read).unwrap(), serving);
    }

    /// An answer the configuration cannot state is refused, naming the option: a required count
    /// of 0, or a change of a read-only extra option.
    #[test]
    fn a_controllers_answer_the_configuration_cannot_state_is_refused() {
        let config = crate::config::Config::default();
        let read = controller_options(&config, &RollbackConfig::default(), None);

        let mut none_running = read.clone();
        none_running.max_running_requests = 0;
        let refusal = tuned_config(&config, &read, &none_running).unwrap_err();
        assert!(refusal.contains("max_running_requests"), "{refusal}");

        let mut side = read.clone();
        side.extra.insert("trial.side".to_owned(), "kept".to_owned());
        let refusal = tuned_config(&config, &read, &side).unwrap_err();
        assert!(refusal.contains("trial.side"), "{refusal}");
    }
}
