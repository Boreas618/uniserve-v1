//! The storage of the `stats` table: every series' values in time buckets
//! of two widths, and its summary of what has aged out of both.
//!
//! A series is one metric name, one label set and one configuration
//! revision. Every write folds into the series' fine bucket and its coarse
//! bucket of the write's time, so each tier is complete on its own. A fine
//! bucket is dropped once older than the fine retention; a coarse bucket
//! older than the coarse retention folds into the series' `retired`
//! summary, which stays until its revision is forgotten.
//!
//! Rows are read as one timeline without overlap, so a sum over the table
//! counts every write once: the retired summary, then the coarse buckets
//! before the boundary `ceil(now - fine.keep, coarse.width)`, then the fine
//! buckets from it on. The fine tier holds every bucket after the boundary,
//! and the retention check of `Limits::new` keeps the retired summary
//! before it.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::Duration;

/// The labels of a row, by key: its place in the deployment (replica,
/// scheduler, group, rank, device, stream, module, operator, kernel), its
/// phase and bucket.
pub type Labels = BTreeMap<String, String>;

/// The width of a tier's buckets and how long they are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tier {
    pub width: Duration,
    pub keep: Duration,
}

/// How long the store keeps its rows.
///
/// The coarse width is a multiple of the fine width, and the coarse tier
/// is kept at least one coarse bucket longer than the fine tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retention {
    pub fine: Tier,
    pub coarse: Tier,
    /// How long events are kept.
    pub events: Duration,
    /// The most events kept.
    pub capacity: usize,
}

impl Default for Retention {
    fn default() -> Self {
        Self {
            fine: Tier {
                width: Duration::from_secs(1),
                keep: Duration::from_secs(3600),
            },
            coarse: Tier {
                width: Duration::from_secs(60),
                keep: Duration::from_secs(7 * 24 * 3600),
            },
            events: Duration::from_secs(3600),
            capacity: 1 << 20,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("metric name {0:?} is not letters, digits and underscores, starting with no digit")]
    Name(String),
    #[error("metric {name} is a {existing}, not a {requested}")]
    Instrument {
        name: String,
        existing: Instrument,
        requested: Instrument,
    },
    #[error("value {value} of metric {name} is not finite, or a negative counter increment")]
    Value { name: String, value: f64 },
    #[error("retention: {0}")]
    Retention(&'static str),
}

pub use proto::series::Instrument;
pub(crate) use proto::series::Value;

/// The retention in nanoseconds, checked to make the timeline exact.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub(crate) fine_width: i64,
    pub(crate) fine_keep: i64,
    pub(crate) coarse_width: i64,
    pub(crate) coarse_keep: i64,
    pub(crate) events_keep: i64,
    pub(crate) capacity: usize,
    /// Bounded queue capacity for deferred historical bucketing ops, derived from `capacity`.
    pub(crate) history_capacity: usize,
}

impl Limits {
    pub(crate) fn new(retention: &Retention) -> Result<Self, Error> {
        let nanos =
            |duration: std::time::Duration| i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX);
        let limits = Self {
            fine_width: nanos(retention.fine.width),
            fine_keep: nanos(retention.fine.keep),
            coarse_width: nanos(retention.coarse.width),
            coarse_keep: nanos(retention.coarse.keep),
            events_keep: nanos(retention.events),
            capacity: retention.capacity,
            history_capacity: retention.capacity.clamp(4096, 65_536),
        };

        if limits.fine_width <= 0 || limits.coarse_width <= 0 {
            return Err(Error::Retention("bucket widths must be positive"));
        }
        if limits.coarse_width % limits.fine_width != 0 {
            return Err(Error::Retention(
                "the coarse width must be a multiple of the fine width",
            ));
        }
        // A coarse bucket retires only after the fine tier has stopped
        // showing any of its time (see the module documentation).
        if limits.coarse_keep < limits.fine_keep.saturating_add(limits.coarse_width) {
            return Err(Error::Retention(
                "the coarse retention must cover the fine retention and one coarse bucket",
            ));
        }
        if limits.capacity == 0 {
            return Err(Error::Retention("the event capacity must be positive"));
        }

        Ok(limits)
    }

    /// The first time the fine tier shows; coarse buckets show before it.
    fn boundary(&self, now: i64) -> i64 {
        ceil(now.saturating_sub(self.fine_keep), self.coarse_width)
    }
}

/// The value of a series in the bucket starting at `start` (nanoseconds
/// since the Unix epoch).
#[derive(Clone, Debug)]
pub(crate) struct Bucket {
    pub(crate) start: i64,
    pub(crate) value: Value,
    /// Monotonic table write generation when this bucket was last written or folded.
    pub(crate) generation: u64,
}

/// The buckets of one series.
#[derive(Debug, Default)]
struct Data {
    fine: VecDeque<Bucket>,
    coarse: VecDeque<Bucket>,

    /// The fold of every coarse bucket past its retention: `(bucket, end_ns)`, starting at the
    /// first retired bucket's start and ending at the latest retired bucket's end.
    retired: Option<(Bucket, i64)>,

    /// Running fold of every write still held by this series (counters summed,
    /// gauges holding their latest reading, histograms merged), kept in O(1)
    /// so `forget(revision)` can reconcile live projections without rescanning fine buckets.
    total: Option<Bucket>,
}

impl Data {
    fn record(
        &mut self,
        now: i64,
        value: &Value,
        instrument: Instrument,
        limits: &Limits,
        generation: u64,
    ) {
        insert(
            &mut self.fine,
            floor(now, limits.fine_width),
            value,
            instrument,
            generation,
        );
        insert(
            &mut self.coarse,
            floor(now, limits.coarse_width),
            value,
            instrument,
            generation,
        );
        match &mut self.total {
            Some(total) => {
                if instrument == Instrument::Gauge {
                    if now >= total.start {
                        total.start = now;
                        total.value = value.clone();
                        total.generation = generation;
                    }
                } else {
                    total.start = total.start.max(now);
                    total.value.fold(value, instrument);
                    total.generation = generation;
                }
            }
            None => {
                self.total = Some(Bucket {
                    start: now,
                    value: value.clone(),
                    generation,
                });
            }
        }
    }

    fn prune(&mut self, now: i64, instrument: Instrument, limits: &Limits) {
        let cutoff = now.saturating_sub(limits.fine_keep);
        while self
            .fine
            .front()
            .is_some_and(|bucket| bucket.start < cutoff)
        {
            self.fine.pop_front();
        }

        let cutoff = now.saturating_sub(limits.coarse_keep);
        while let Some(bucket) = self.coarse.pop_front_if(|bucket| bucket.start < cutoff) {
            let bucket_end = bucket.start.saturating_add(limits.coarse_width);
            match &mut self.retired {
                Some((retired, end_ns)) => {
                    retired.value.fold(&bucket.value, instrument);
                    retired.generation = retired.generation.max(bucket.generation);
                    *end_ns = (*end_ns).max(bucket_end);
                }
                None => self.retired = Some((bucket, bucket_end)),
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.fine.is_empty() && self.coarse.is_empty() && self.retired.is_none()
    }

    /// Drops the retired summary and returns whether any buckets remain.
    fn forget_retired(&mut self, instrument: Instrument) -> bool {
        self.retired = None;
        // A stale series stays without a current value.
        if self.total.is_none() {
            return !self.is_empty();
        }
        // Recompute running total from remaining coarse buckets (`coarse` covers `fine`).
        let mut rebuilt: Option<Bucket> = None;
        for bucket in &self.coarse {
            match &mut rebuilt {
                Some(acc) => {
                    acc.start = acc.start.max(bucket.start);
                    acc.value.fold(&bucket.value, instrument);
                }
                None => rebuilt = Some(bucket.clone()),
            }
        }
        self.total = rebuilt;
        !self.is_empty()
    }

    /// Appends every fine bucket lying within `[from, to)` as owned export points.
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "series identity and export window"
    )]
    fn push_fine_points(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
        from: i64,
        to: i64,
        width: i64,
        points: &mut Vec<Point>,
    ) {
        for bucket in self
            .fine
            .iter()
            .filter(|bucket| bucket.start >= from && bucket.start + width <= to)
        {
            points.push(Point {
                name: name.to_owned(),
                labels: labels.clone(),
                revision,
                instrument,
                start: bucket.start,
                value: bucket.value.clone(),
            });
        }
    }

    /// The series' rows in time order, without overlap, paired with each bucket's exact `end_ns`.
    fn rows(&self, now: i64, limits: &Limits) -> impl Iterator<Item = (&Bucket, i64)> {
        let boundary = limits.boundary(now);
        let coarse_width = limits.coarse_width;
        let fine_width = limits.fine_width;

        self.retired
            .iter()
            .map(|(bucket, end_ns)| (bucket, *end_ns))
            .chain(
                self.coarse
                    .iter()
                    .take_while(move |bucket| bucket.start < boundary)
                    .map(move |bucket| (bucket, bucket.start.saturating_add(coarse_width))),
            )
            .chain(
                self.fine
                    .iter()
                    .skip_while(move |bucket| bucket.start < boundary)
                    .map(move |bucket| (bucket, bucket.start.saturating_add(fine_width))),
            )
    }
}

/// Folds `value` into the bucket starting at `start`, kept in time order. A
/// write normally lands in the newest bucket; an earlier time (the wall
/// clock stepped back) finds its bucket by search.
fn insert(
    buckets: &mut VecDeque<Bucket>,
    start: i64,
    value: &Value,
    instrument: Instrument,
    generation: u64,
) {
    if let Some(last) = buckets.back_mut() {
        if last.start == start {
            last.value.fold(value, instrument);
            last.generation = generation;
            return;
        }
        if last.start > start {
            match buckets.binary_search_by_key(&start, |bucket| bucket.start) {
                Ok(at) => {
                    buckets[at].value.fold(value, instrument);
                    buckets[at].generation = generation;
                }
                Err(at) => buckets.insert(
                    at,
                    Bucket {
                        start,
                        value: value.clone(),
                        generation,
                    },
                ),
            }
            return;
        }
    }

    buckets.push_back(Bucket {
        start,
        value: value.clone(),
        generation,
    });
}

pub(super) fn floor(time: i64, width: i64) -> i64 {
    time - time.rem_euclid(width)
}

fn ceil(time: i64, width: i64) -> i64 {
    let rem = time.rem_euclid(width);
    if rem == 0 { time } else { time - rem + width }
}

/// The series of one metric name.
#[derive(Debug)]
struct Metric {
    instrument: Instrument,
    series: HashMap<Labels, HashMap<u64, Data>>,
}

/// One fine bucket of one series, owned, as an export reads it ([`Table::fine`]).
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Point {
    pub(crate) name: String,
    pub(crate) labels: Labels,
    pub(crate) revision: u64,
    pub(crate) instrument: Instrument,
    /// The bucket's start, in nanoseconds since the Unix epoch.
    pub(crate) start: i64,
    pub(crate) value: Value,
}

/// One row of the `stats` table, borrowed from the storage.
pub(crate) struct Row<'a> {
    pub(crate) labels: &'a Labels,
    pub(crate) revision: u64,
    pub(crate) bucket: &'a Bucket,
}

/// Every series of the `stats` table, by name, label set and revision.
#[derive(Debug)]
pub(crate) struct Table {
    limits: Limits,
    metrics: HashMap<String, Metric>,
    /// Highest revision currently present in `metrics`, maintained in O(1) on write so
    /// Prometheus scrapes never scan high-cardinality series just to find it.
    latest_revision: u64,
    /// Monotonic write counter stamped onto modified fine buckets for incremental series pushes.
    generation: u64,
}

impl Table {
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            limits,
            metrics: HashMap::new(),
            latest_revision: 0,
            generation: 0,
        }
    }

    /// Current monotonic write generation of this table.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Folds `value` into the series' buckets of time `now`.
    ///
    /// A name keeps the instrument of its first write; a write by another
    /// instrument is rejected.
    pub(crate) fn record(
        &mut self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
        value: &Value,
        now: i64,
    ) -> Result<(), Error> {
        let metric = match self.metrics.get_mut(name) {
            Some(metric) => metric,
            None => self.metrics.entry(name.to_owned()).or_insert(Metric {
                instrument,
                series: HashMap::new(),
            }),
        };
        if metric.instrument != instrument {
            return Err(Error::Instrument {
                name: name.to_owned(),
                existing: metric.instrument,
                requested: instrument,
            });
        }

        self.generation = self.generation.saturating_add(1);
        let generation = self.generation;
        let revisions = match metric.series.get_mut(labels) {
            Some(revisions) => revisions,
            None => metric.series.entry(labels.clone()).or_default(),
        };
        let data = revisions.entry(revision).or_default();
        data.record(now, value, instrument, &self.limits, generation);
        data.prune(now, instrument, &self.limits);
        if revision > self.latest_revision {
            self.latest_revision = revision;
        }

        Ok(())
    }

    /// Ages every series to time `now`.
    pub(crate) fn prune(&mut self, now: i64) {
        let limits = &self.limits;
        for metric in self.metrics.values_mut() {
            let instrument = metric.instrument;
            for revisions in metric.series.values_mut() {
                for data in revisions.values_mut() {
                    data.prune(now, instrument, limits);
                }
            }
        }
    }

    /// Ages only the metrics named in `names` (or every metric when `None`) to time `now`,
    /// so narrow readers (e.g. per-second probe summaries) never scan unrelated high-cardinality
    /// metrics such as `hlse_expert_tokens_total` under the stats lock.
    pub(crate) fn prune_names(&mut self, names: Option<&[String]>, now: i64) {
        let Some(names) = names else {
            self.prune(now);
            return;
        };
        let limits = &self.limits;
        for name in names {
            if let Some(metric) = self.metrics.get_mut(name.as_str()) {
                let instrument = metric.instrument;
                for revisions in metric.series.values_mut() {
                    for data in revisions.values_mut() {
                        data.prune(now, instrument, limits);
                    }
                }
            }
        }
    }

    /// Clears the current live value of every series of `name` whose labels satisfy `matches`
    /// while preserving historical buckets; the next write immediately sets a fresh current value.
    pub(crate) fn expire(&mut self, name: &str, matches: impl Fn(&Labels) -> bool) {
        let Some(metric) = self.metrics.get_mut(name) else {
            return;
        };
        for (labels, revisions) in &mut metric.series {
            if !matches(labels) {
                continue;
            }
            for data in revisions.values_mut() {
                data.total = None;
            }
        }
    }

    /// Marks stale every series of the metric `name` whose labels `matches` admits and whose
    /// latest write is earlier than `before` (nanoseconds since the Unix epoch), in every
    /// revision: each loses its current value, which the Prometheus exposition reads
    /// (`Store::prometheus_snapshot_json`), until it is written again, and keeps its buckets, which
    /// queries of its history read. A Prometheus server marks a series stale the same way when
    /// the target that exposed it no longer does (a staleness marker).
    pub(crate) fn mark_stale(
        &mut self,
        name: &str,
        before: i64,
        matches: impl Fn(&Labels) -> bool,
    ) {
        let Some(metric) = self.metrics.get_mut(name) else {
            return;
        };
        for (labels, revisions) in &mut metric.series {
            if !matches(labels) {
                continue;
            }
            for data in revisions.values_mut() {
                if data
                    .total
                    .as_ref()
                    .is_some_and(|total| total.start < before)
                {
                    data.total = None;
                }
            }
        }
    }

    /// Drops the retired summaries of `revision`, and the series left
    /// without rows.
    pub(crate) fn forget(&mut self, revision: u64) {
        self.metrics.retain(|_, metric| {
            let instrument = metric.instrument;
            metric.series.retain(|_, revisions| {
                if let Some(data) = revisions.get_mut(&revision)
                    && !data.forget_retired(instrument)
                {
                    revisions.remove(&revision);
                }
                !revisions.is_empty()
            });
            !metric.series.is_empty()
        });
        if revision == self.latest_revision {
            self.latest_revision = self
                .metrics
                .values()
                .flat_map(|entry| entry.series.values())
                .flat_map(|revisions| revisions.keys().copied())
                .max()
                .unwrap_or(0);
        }
    }

    /// The fine buckets that start at or after `from` and end at or before `to` (nanoseconds
    /// since the Unix epoch), of every series, owned: what an export of the window sends.
    #[cfg(test)]
    pub(crate) fn fine(&self, from: i64, to: i64) -> Vec<Point> {
        let width = self.limits.fine_width;
        let mut points = Vec::new();
        for (name, metric) in &self.metrics {
            for (labels, revisions) in &metric.series {
                for (&revision, data) in revisions {
                    data.push_fine_points(
                        name,
                        labels,
                        revision,
                        metric.instrument,
                        from,
                        to,
                        width,
                        &mut points,
                    );
                }
            }
        }
        points
    }

    /// The series of the metrics `names` selects (every metric when `None`), each by its name,
    /// label set and revision.
    pub(crate) fn series(&self, names: Option<&[String]>) -> Vec<(String, Labels, u64)> {
        let mut series = Vec::new();
        let mut each = |name: &str, metric: &Metric| {
            for (labels, revisions) in &metric.series {
                for &revision in revisions.keys() {
                    series.push((name.to_owned(), labels.clone(), revision));
                }
            }
        };
        match names {
            Some(names) => {
                for name in names {
                    if let Some(metric) = self.metrics.get(name.as_str()) {
                        each(name, metric);
                    }
                }
            }
            None => {
                for (name, metric) in &self.metrics {
                    each(name, metric);
                }
            }
        }
        series
    }

    /// Ages the series of `name`, `labels` and `revision` to time `now` and visits its rows in
    /// time order, each with the metric's instrument and exact bucket `end_ns`; visits nothing
    /// once the series is gone.
    pub(crate) fn read_series(
        &mut self,
        (name, labels, revision): (&str, &Labels, u64),
        now: i64,
        mut visit: impl FnMut(Instrument, &Bucket, i64),
    ) {
        let limits = &self.limits;
        let Some(metric) = self.metrics.get_mut(name) else {
            return;
        };
        let instrument = metric.instrument;
        let Some(data) = metric
            .series
            .get_mut(labels)
            .and_then(|revisions| revisions.get_mut(&revision))
        else {
            return;
        };
        data.prune(now, instrument, limits);
        for (bucket, end_ns) in data.rows(now, limits) {
            visit(instrument, bucket, end_ns);
        }
    }

    /// Collects aggregated fine buckets modified strictly after `since_generation` within
    /// `[now - span_ns, now]` for incremental engine series hand-over, combining all label sets
    /// and revisions per bucket start identically to [`super::view::Series::window`].
    pub(crate) fn dirty_recent(
        &mut self,
        now: i64,
        span_ns: i64,
        since_generation: u64,
    ) -> Vec<proto::request::wire::SeriesMetric> {
        use proto::request::wire;
        use std::collections::BTreeSet;

        let start = now.saturating_sub(span_ns);
        let mut names: Vec<String> = self.metrics.keys().cloned().collect();
        names.sort_unstable();

        let mut out = Vec::new();
        for name in names {
            let Some(metric) = self.metrics.get_mut(&name) else {
                continue;
            };
            let instrument = metric.instrument;
            let mut dirty_starts: BTreeSet<i64> = BTreeSet::new();
            for revisions in metric.series.values_mut() {
                for data in revisions.values_mut() {
                    data.prune(now, instrument, &self.limits);
                    for bucket in &data.fine {
                        if bucket.start >= start && bucket.generation > since_generation {
                            dirty_starts.insert(bucket.start);
                        }
                    }
                }
            }
            if dirty_starts.is_empty() {
                continue;
            }

            let mut combined: BTreeMap<i64, Value> = BTreeMap::new();
            for revisions in metric.series.values() {
                if instrument == Instrument::Gauge {
                    // Collapse revisions per label set by latest revision at each dirty start,
                    // then add across distinct label sets.
                    let mut per_label: BTreeMap<i64, (u64, f64)> = BTreeMap::new();
                    for (&revision, data) in revisions {
                        for bucket in &data.fine {
                            if !dirty_starts.contains(&bucket.start) {
                                continue;
                            }
                            let val = bucket.value.number();
                            per_label
                                .entry(bucket.start)
                                .and_modify(|(best_rev, best_val)| {
                                    if revision >= *best_rev {
                                        *best_rev = revision;
                                        *best_val = val;
                                    }
                                })
                                .or_insert((revision, val));
                        }
                    }
                    for (bucket_start, (_, val)) in per_label {
                        combined
                            .entry(bucket_start)
                            .and_modify(|acc| {
                                *acc = Value::Number(acc.number() + val);
                            })
                            .or_insert(Value::Number(val));
                    }
                } else {
                    for data in revisions.values() {
                        for bucket in &data.fine {
                            if !dirty_starts.contains(&bucket.start) {
                                continue;
                            }
                            combined
                                .entry(bucket.start)
                                .and_modify(|acc| acc.fold(&bucket.value, instrument))
                                .or_insert_with(|| bucket.value.clone());
                        }
                    }
                }
            }

            let buckets: Vec<wire::SeriesBucket> = combined
                .into_iter()
                .map(|(start_ns, value)| wire::SeriesBucket {
                    start_ns,
                    value: Some((&value).into()),
                })
                .collect();
            if !buckets.is_empty() {
                out.push(wire::SeriesMetric {
                    name,
                    instrument: wire::Instrument::from(instrument).into(),
                    buckets,
                });
            }
        }
        out
    }

    /// The highest revision currently present in the table (`0` when empty).
    pub(crate) fn latest_revision(&self) -> u64 {
        self.latest_revision
    }

    /// Running totals still present in the table for `revision`, keyed by `(name, labels)`.
    /// Used after [`Self::forget`] to reconcile the lock-free live projection with remaining
    /// buckets.
    pub(crate) fn revision_totals(
        &self,
        revision: u64,
    ) -> HashMap<(String, Labels), Option<Bucket>> {
        let mut totals = HashMap::new();
        for (name, metric) in &self.metrics {
            for (labels, revisions) in &metric.series {
                if let Some(data) = revisions.get(&revision) {
                    totals.insert((name.clone(), labels.clone()), data.total.clone());
                }
            }
        }
        totals
    }

    /// The instrument of a metric name, if it has been written.
    pub(crate) fn instrument(&self, name: &str) -> Option<Instrument> {
        self.metrics.get(name).map(|metric| metric.instrument)
    }

    /// Visits the rows of the metrics `names` selects (every metric when
    /// `None`) as of time `now`, each series' rows in time order. The
    /// caller prunes first.
    pub(crate) fn rows<'a>(
        &'a self,
        names: Option<&[String]>,
        now: i64,
        mut visit: impl FnMut(Row<'a>),
    ) {
        let limits = &self.limits;
        let mut each = |metric: &'a Metric| {
            for (labels, revisions) in &metric.series {
                for (&revision, data) in revisions {
                    for (bucket, _) in data.rows(now, limits) {
                        visit(Row {
                            labels,
                            revision,
                            bucket,
                        });
                    }
                }
            }
        };

        match names {
            Some(names) => {
                for name in names {
                    if let Some(entry) = self.metrics.get(name.as_str()) {
                        each(entry);
                    }
                }
            }
            None => {
                for entry in self.metrics.values() {
                    each(entry);
                }
            }
        }
    }
}
