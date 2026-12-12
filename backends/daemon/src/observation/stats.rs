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
//!
//! The work of a write, of ageing and of a hand-over of recent writes
//! follows what is written, not what is held. Each metric keeps, by bucket
//! start, the label sets that started a bucket there. Ageing takes the
//! starts a retention has passed and prunes the label sets they name, so a
//! series that is no longer written costs nothing until its buckets age.
//! A hand-over ([`Table::dirty_recent`]) reads the starts written since the
//! receiver's write generation and combines the label sets they name.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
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
    /// Folds `value` into the fine and the coarse bucket of time `now`, and returns which of
    /// the two the write started: `(fine, coarse)`.
    fn record(
        &mut self,
        now: i64,
        value: &Value,
        instrument: Instrument,
        limits: &Limits,
    ) -> (bool, bool) {
        let fine = insert(
            &mut self.fine,
            floor(now, limits.fine_width),
            value,
            instrument,
        );
        let coarse = insert(
            &mut self.coarse,
            floor(now, limits.coarse_width),
            value,
            instrument,
        );

        match &mut self.total {
            Some(total) => {
                if instrument == Instrument::Gauge {
                    if now >= total.start {
                        total.start = now;
                        total.value = value.clone();
                    }
                } else {
                    total.start = total.start.max(now);
                    total.value.fold(value, instrument);
                }
            }
            None => {
                self.total = Some(Bucket {
                    start: now,
                    value: value.clone(),
                });
            }
        }

        (fine, coarse)
    }

    /// The fine bucket starting at `start`.
    fn fine_at(&self, start: i64) -> Option<&Bucket> {
        let at = self
            .fine
            .binary_search_by_key(&start, |bucket| bucket.start)
            .ok()?;
        self.fine.get(at)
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

/// Folds `value` into the bucket starting at `start`, kept in time order,
/// and returns whether the write started that bucket. A write normally
/// lands in the newest bucket; an earlier time (the wall clock stepped
/// back) finds its bucket by search.
fn insert(
    buckets: &mut VecDeque<Bucket>,
    start: i64,
    value: &Value,
    instrument: Instrument,
) -> bool {
    if let Some(last) = buckets.back_mut() {
        if last.start == start {
            last.value.fold(value, instrument);
            return false;
        }
        if last.start > start {
            return match buckets.binary_search_by_key(&start, |bucket| bucket.start) {
                Ok(at) => {
                    buckets[at].value.fold(value, instrument);
                    false
                }
                Err(at) => {
                    buckets.insert(
                        at,
                        Bucket {
                            start,
                            value: value.clone(),
                        },
                    );
                    true
                }
            };
        }
    }

    buckets.push_back(Bucket {
        start,
        value: value.clone(),
    });
    true
}

pub(super) fn floor(time: i64, width: i64) -> i64 {
    time - time.rem_euclid(width)
}

fn ceil(time: i64, width: i64) -> i64 {
    let rem = time.rem_euclid(width);
    if rem == 0 { time } else { time - rem + width }
}

/// What a metric's series wrote into the fine buckets starting at one time.
#[derive(Debug, Default)]
struct Written {
    /// The table's write generation at the latest write into one of those buckets.
    generation: u64,

    /// The slots of the label sets that hold a fine bucket starting there, each once.
    sets: Vec<usize>,
}

/// The series of one metric name.
#[derive(Debug)]
struct Metric {
    instrument: Instrument,

    /// The slot in `sets` of every label set that holds a series.
    slots: HashMap<Labels, usize>,

    /// The series of each label set by revision, at the label set's slot. A label set keeps
    /// its slot for as long as it holds a series, so `written` and `coarse` name it by the
    /// slot. The slot of a label set left without series is `None` until `vacant` hands it to
    /// the next new label set.
    sets: Vec<Option<HashMap<u64, Data>>>,
    vacant: Vec<usize>,

    /// What was written into the fine buckets of each start the fine retention has not yet
    /// passed: which starts a hand-over reads, and which label sets age when a start passes
    /// the retention.
    written: BTreeMap<i64, Written>,

    /// The slots of the label sets that started a coarse bucket at each start the coarse
    /// retention has not yet passed: the ones that age when it does. A slot is listed once for
    /// each of its revisions that started a bucket there.
    coarse: BTreeMap<i64, Vec<usize>>,
}

impl Metric {
    fn new(instrument: Instrument) -> Self {
        Self {
            instrument,
            slots: HashMap::new(),
            sets: Vec::new(),
            vacant: Vec::new(),
            written: BTreeMap::new(),
            coarse: BTreeMap::new(),
        }
    }

    /// The slot of `labels`, taking one for a label set that holds no series yet.
    fn slot(&mut self, labels: &Labels) -> usize {
        if let Some(&slot) = self.slots.get(labels) {
            return slot;
        }

        let slot = match self.vacant.pop() {
            Some(slot) => {
                self.sets[slot] = Some(HashMap::new());
                slot
            }
            None => {
                self.sets.push(Some(HashMap::new()));
                self.sets.len() - 1
            }
        };
        self.slots.insert(labels.clone(), slot);
        slot
    }

    /// Folds `value` into the buckets of time `now` of the series of `labels` and `revision`,
    /// and notes what the write started and that the fine bucket was written at `generation`.
    fn record(
        &mut self,
        labels: &Labels,
        revision: u64,
        value: &Value,
        now: i64,
        limits: &Limits,
        generation: u64,
    ) {
        let instrument = self.instrument;
        let slot = self.slot(labels);
        let Some(revisions) = &mut self.sets[slot] else {
            return;
        };

        let data = revisions.entry(revision).or_default();
        let (fine, coarse) = data.record(now, value, instrument, limits);
        data.prune(now, instrument, limits);

        let start = floor(now, limits.fine_width);
        let written = self.written.entry(start).or_default();
        written.generation = generation;
        // The label set is listed once, by the first of its revisions to start a bucket there.
        let listed = revisions
            .iter()
            .any(|(&other, data)| other != revision && data.fine_at(start).is_some());
        if fine && !listed {
            written.sets.push(slot);
        }

        if coarse {
            self.coarse
                .entry(floor(now, limits.coarse_width))
                .or_default()
                .push(slot);
        }
    }

    /// Ages to time `now` the label sets that hold a bucket a retention has passed. Every
    /// bucket is named by the start it was listed under when a write started it, so the label
    /// sets of the passed starts are the only ones with something to age.
    fn prune(&mut self, now: i64, limits: &Limits) {
        let instrument = self.instrument;
        let sets = &mut self.sets;
        let mut age = |slots: &[usize]| {
            for &slot in slots {
                let Some(revisions) = sets.get_mut(slot).and_then(Option::as_mut) else {
                    continue;
                };
                for data in revisions.values_mut() {
                    data.prune(now, instrument, limits);
                }
            }
        };

        let cutoff = now.saturating_sub(limits.fine_keep);
        while let Some(passed) = self.written.first_entry()
            && *passed.key() < cutoff
        {
            age(&passed.remove().sets);
        }

        let cutoff = now.saturating_sub(limits.coarse_keep);
        while let Some(passed) = self.coarse.first_entry()
            && *passed.key() < cutoff
        {
            age(&passed.remove());
        }
    }

    /// Drops the retired summaries of `revision`, the series left without rows, and the label
    /// sets left without series.
    fn forget(&mut self, revision: u64) {
        let instrument = self.instrument;
        let sets = &mut self.sets;
        let mut vacated = HashSet::new();
        self.slots.retain(|_, slot| {
            let Some(revisions) = &mut sets[*slot] else {
                return false;
            };
            if let Some(data) = revisions.get_mut(&revision)
                && !data.forget_retired(instrument)
            {
                revisions.remove(&revision);
            }
            if !revisions.is_empty() {
                return true;
            }

            sets[*slot] = None;
            vacated.insert(*slot);
            false
        });
        if vacated.is_empty() {
            return;
        }

        // A vacated slot goes to the next new label set, which no earlier listing may name.
        for written in self.written.values_mut() {
            written.sets.retain(|slot| !vacated.contains(slot));
        }
        for slots in self.coarse.values_mut() {
            slots.retain(|slot| !vacated.contains(slot));
        }
        self.vacant.extend(vacated);
    }

    /// Every label set that holds a series, with its series by revision.
    fn series(&self) -> impl Iterator<Item = (&Labels, &HashMap<u64, Data>)> {
        self.slots
            .iter()
            .filter_map(|(labels, &slot)| Some((labels, self.sets[slot].as_ref()?)))
    }

    /// Visits the series, by revision, of every label set `matches` admits.
    fn series_mut(
        &mut self,
        matches: impl Fn(&Labels) -> bool,
        mut visit: impl FnMut(&mut HashMap<u64, Data>),
    ) {
        for (labels, &slot) in &self.slots {
            if matches(labels)
                && let Some(revisions) = &mut self.sets[slot]
            {
                visit(revisions);
            }
        }
    }

    /// The combined value of the fine buckets starting at `start` of the label sets `written`
    /// lists, as [`super::view::Series::window`] combines every series of the metric there:
    /// counters add and histograms merge across label sets and revisions; a gauge reads the
    /// latest revision of each label set and adds across label sets. `None` when no listed
    /// label set still holds a bucket there.
    fn combined(&self, start: i64, written: &Written) -> Option<Value> {
        let mut combined: Option<Value> = None;
        for &slot in &written.sets {
            let Some(revisions) = self.sets.get(slot).and_then(Option::as_ref) else {
                continue;
            };

            if self.instrument == Instrument::Gauge {
                let latest = revisions
                    .iter()
                    .filter_map(|(&revision, data)| Some((revision, data.fine_at(start)?)))
                    .max_by_key(|&(revision, _)| revision);
                if let Some((_, bucket)) = latest {
                    let reading = bucket.value.number();
                    combined = Some(Value::Number(match &combined {
                        Some(total) => total.number() + reading,
                        None => reading,
                    }));
                }
                continue;
            }

            for bucket in revisions.values().filter_map(|data| data.fine_at(start)) {
                match &mut combined {
                    Some(combined) => combined.fold(&bucket.value, self.instrument),
                    None => combined = Some(bucket.value.clone()),
                }
            }
        }
        combined
    }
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
    /// Monotonic count of writes: what a receiver of hand-overs states it has
    /// ([`Self::dirty_recent`]).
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
            None => self
                .metrics
                .entry(name.to_owned())
                .or_insert_with(|| Metric::new(instrument)),
        };
        if metric.instrument != instrument {
            return Err(Error::Instrument {
                name: name.to_owned(),
                existing: metric.instrument,
                requested: instrument,
            });
        }

        self.generation = self.generation.saturating_add(1);
        metric.record(labels, revision, value, now, &self.limits, self.generation);
        if revision > self.latest_revision {
            self.latest_revision = revision;
        }

        Ok(())
    }

    /// Ages every series to time `now`. The work is that of the buckets a retention has passed
    /// since the last call, not of the buckets held.
    pub(crate) fn prune(&mut self, now: i64) {
        let limits = &self.limits;
        for metric in self.metrics.values_mut() {
            metric.prune(now, limits);
        }
    }

    /// Clears the current live value of every series of `name` whose labels satisfy `matches`
    /// while preserving historical buckets; the next write immediately sets a fresh current value.
    pub(crate) fn expire(&mut self, name: &str, matches: impl Fn(&Labels) -> bool) {
        let Some(metric) = self.metrics.get_mut(name) else {
            return;
        };
        metric.series_mut(matches, |revisions| {
            for data in revisions.values_mut() {
                data.total = None;
            }
        });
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
        metric.series_mut(matches, |revisions| {
            for data in revisions.values_mut() {
                if data
                    .total
                    .as_ref()
                    .is_some_and(|total| total.start < before)
                {
                    data.total = None;
                }
            }
        });
    }

    /// Drops the retired summaries of `revision`, and the series left
    /// without rows.
    pub(crate) fn forget(&mut self, revision: u64) {
        self.metrics.retain(|_, metric| {
            metric.forget(revision);
            !metric.slots.is_empty()
        });
        if revision == self.latest_revision {
            self.latest_revision = self
                .metrics
                .values()
                .flat_map(Metric::series)
                .flat_map(|(_, revisions)| revisions.keys().copied())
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
            for (labels, revisions) in metric.series() {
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
            for (labels, revisions) in metric.series() {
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
            .slots
            .get(labels)
            .and_then(|&slot| metric.sets[slot].as_mut())
            .and_then(|revisions| revisions.get_mut(&revision))
        else {
            return;
        };
        data.prune(now, instrument, limits);
        for (bucket, end_ns) in data.rows(now, limits) {
            visit(instrument, bucket, end_ns);
        }
    }

    /// The hand-over of recent writes to a receiver that has every write up to
    /// `since_generation`: for each metric, in name order, the fine buckets that start within
    /// `[now - span_ns, now]` and were written after that generation, each with the combined
    /// value of every series of the metric in that bucket ([`Metric::combined`]). A bucket
    /// written after the generation is handed over whole, so the receiver replaces what it
    /// held of that bucket.
    ///
    /// The table is aged to `now` first. The work is that of the label sets written in the
    /// buckets handed over, not of the series or buckets the table holds.
    pub(crate) fn dirty_recent(
        &mut self,
        now: i64,
        span_ns: i64,
        since_generation: u64,
    ) -> Vec<proto::request::wire::SeriesMetric> {
        use proto::request::wire;

        self.prune(now);

        let from = now.saturating_sub(span_ns);
        let mut metrics = Vec::new();
        for (name, metric) in &self.metrics {
            let buckets: Vec<wire::SeriesBucket> = metric
                .written
                .range(from..)
                .filter(|(_, written)| written.generation > since_generation)
                .filter_map(|(&start, written)| {
                    let value = metric.combined(start, written)?;
                    Some(wire::SeriesBucket {
                        start_ns: start,
                        value: Some((&value).into()),
                    })
                })
                .collect();
            if !buckets.is_empty() {
                metrics.push(wire::SeriesMetric {
                    name: name.clone(),
                    instrument: wire::Instrument::from(metric.instrument).into(),
                    buckets,
                });
            }
        }
        metrics.sort_unstable_by(|one, other| one.name.cmp(&other.name));
        metrics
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
            for (labels, revisions) in metric.series() {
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
    /// `None`) as of time `now`, each series' rows in time order and the
    /// series of one label set consecutively. The caller prunes first.
    pub(crate) fn rows<'a>(
        &'a self,
        names: Option<&[String]>,
        now: i64,
        mut visit: impl FnMut(Row<'a>),
    ) {
        let limits = &self.limits;
        let mut each = |metric: &'a Metric| {
            for (labels, revisions) in metric.series() {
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
