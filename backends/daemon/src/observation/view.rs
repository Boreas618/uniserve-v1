//! The read-only views of the two tables that control programs read
//! (`State::stats`, `State::events`), and that the program host's
//! `hlse.stats` and `hlse.events` functions response from.
//!
//! The views are lazy: a `Series` or `Events` is a selection, and only
//! `Series::window`, `Events::last` and `Events::window` read the store, and
//! only the rows they select.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use super::core::{Core, WRITER, nanos};
use super::events::{Event, Kind};
use super::stats::{Instrument, Table};
pub use proto::series::Window;

/// The `stats` table, by metric name.
#[derive(Clone, Debug)]
pub struct Stats {
    core: Arc<Core>,
}

impl Stats {
    pub(super) fn new(core: Arc<Core>) -> Self {
        Self { core }
    }

    /// The name of every metric the table holds a series of.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .core
            .stats_series(None)
            .into_iter()
            .map(|(name, _, _)| name)
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Every series of the metric `name`, across label sets and revisions.
    pub fn series(&self, name: &str) -> Series {
        Series {
            core: Arc::clone(&self.core),
            name: name.to_owned(),
            labels: Vec::new(),
            revision: None,
        }
    }

    /// The window of every series of each metric of `names` over the last `span`
    /// ([`Series::window`]), in the order of `names`. The store is read once, so the windows
    /// are of one state of the table.
    pub(crate) fn windows(&self, names: &[String], span: Duration) -> Vec<Window> {
        self.read(names, Range::last(&self.core, span))
    }

    /// The window of every series of each metric of `names` over the last `span` of completed
    /// fine buckets ([`Series::completed`]), in the order of `names`. The store is read once,
    /// so the windows are of one state of the table.
    pub(crate) fn completed(&self, names: &[String], span: Duration) -> Vec<Window> {
        self.read(names, Range::completed(&self.core, span))
    }

    /// One read of the store for the window over `range` of each metric of `names`.
    fn read(&self, names: &[String], range: Range) -> Vec<Window> {
        self.core.read_stats(range.now, |table| {
            names
                .iter()
                .map(|name| self.series(name).fold(table, &range, None).window())
                .collect()
        })
    }

    /// Returns `(current_generation, dirty_metrics)` for fine buckets within `span` written
    /// strictly after `since_generation`.
    pub(crate) fn dirty_since(
        &self,
        span: Duration,
        since_generation: u64,
    ) -> (u64, Vec<proto::request::wire::SeriesMetric>) {
        self.core.dirty_series_since(span, since_generation)
    }

    /// The width of the store's fine buckets as a [`Duration`].
    pub(crate) fn fine_width_duration(&self) -> Duration {
        Duration::from_nanos(u64::try_from(self.core.fine_width()).unwrap_or(1_000_000_000))
    }

    /// Exact logical expert counts per routed layer recorded from `ForwardStats::expert_tokens`.
    pub(crate) fn expert_layer_widths(&self) -> BTreeMap<String, usize> {
        self.core.expert_layer_widths()
    }

    /// Total routed expert token assignments recorded under `hlse_expert_tokens_total` for
    /// `replica` over the last `span`, grouped as `layer -> (logical_expert_id -> tokens)`.
    pub(crate) fn expert_tokens(
        &self,
        replica: usize,
        span: Duration,
    ) -> BTreeMap<String, BTreeMap<u32, u64>> {
        let range = Range::last(&self.core, span);
        let replica_label = replica.to_string();
        let metric = "hlse_expert_tokens_total".to_owned();
        let names = std::slice::from_ref(&metric);
        self.core.read_stats(range.now, |table| {
            let mut layers: BTreeMap<String, BTreeMap<u32, u64>> = BTreeMap::new();
            table.rows(Some(names), range.now, |row| {
                if row.bucket.start < range.start
                    || range.end.is_some_and(|end| row.bucket.start >= end)
                    || row.labels.get("replica") != Some(&replica_label)
                {
                    return;
                }
                let Some(layer) = row.labels.get("layer") else {
                    return;
                };
                let Some(expert) = row
                    .labels
                    .get("expert")
                    .and_then(|value| value.parse::<u32>().ok())
                else {
                    return;
                };
                let count = row.bucket.value.number();
                if count > 0.0 {
                    *layers
                        .entry(layer.clone())
                        .or_default()
                        .entry(expert)
                        .or_insert(0) += count.round() as u64;
                }
            });
            layers
        })
    }
}

/// The buckets a reading admits, as of the time it reads the store.
struct Range {
    /// The time of the reading, in nanoseconds since the Unix epoch.
    now: i64,
    /// The earliest admitted bucket start.
    start: i64,
    /// The bucket start from which none is admitted; `None` admits every later bucket.
    end: Option<i64>,
    /// The duration the reading's windows cover.
    span: Duration,
}

impl Range {
    /// The buckets that start within the last `span`.
    fn last(core: &Core, span: Duration) -> Self {
        let now = nanos(core.now());
        Self {
            now,
            start: now.saturating_sub(i64::try_from(span.as_nanos()).unwrap_or(i64::MAX)),
            end: None,
            span,
        }
    }

    /// The last `span` of completed fine buckets: those strictly before the bucket in progress
    /// `[floor(now, width), now]`. A non-zero `span` that is not a multiple of the fine bucket
    /// width rounds up to whole buckets, so the range's duration is that of the buckets it
    /// admits.
    fn completed(core: &Core, span: Duration) -> Self {
        let now = nanos(core.now());
        let width = core.fine_width();
        let end = super::stats::floor(now, width);
        let span_ns = i64::try_from(span.as_nanos()).unwrap_or(i64::MAX);
        let aligned = if span_ns == 0 {
            0
        } else {
            let rem = span_ns.rem_euclid(width);
            if rem == 0 {
                span_ns
            } else {
                span_ns.saturating_add(width - rem)
            }
        };

        Self {
            now,
            start: end.saturating_sub(aligned),
            end: Some(end),
            span: if aligned == span_ns {
                span
            } else {
                Duration::from_nanos(u64::try_from(aligned).unwrap_or(u64::MAX))
            },
        }
    }
}

/// The windows one pass over a selection's rows combined, by group, and the metric's
/// instrument; `None` for a name the store holds no row of.
struct Folded {
    instrument: Option<Instrument>,
    span: Duration,
    windows: BTreeMap<String, Window>,
}

impl Folded {
    /// The one window of a pass that no group split, empty when it admitted no row.
    fn window(mut self) -> Window {
        self.windows
            .remove("")
            .unwrap_or_else(|| Window::new(self.instrument, self.span))
    }
}

/// The series of one metric that a selection of labels and a revision
/// admit.
#[derive(Clone, Debug)]
pub struct Series {
    core: Arc<Core>,
    name: String,
    labels: Vec<(String, String)>,
    revision: Option<u64>,
}

impl Series {
    /// Keeps the series whose label `key` is `value`.
    pub fn label(mut self, key: &str, value: &str) -> Self {
        self.labels.push((key.to_owned(), value.to_owned()));
        self
    }

    /// Keeps the series recorded under configuration revision `revision`.
    pub fn revision(mut self, revision: u64) -> Self {
        self.revision = Some(revision);
        self
    }

    /// The selected series over the last `span`: the buckets of the `stats`
    /// timeline that start within it.
    ///
    /// The series combine bucket by bucket: counters and gauges add (a
    /// gauge over several label sets is their total, so a gauge that does
    /// not add up is selected down to one label set), histograms merge.
    pub fn window(&self, span: Duration) -> Window {
        self.read(Range::last(&self.core, span), None).window()
    }

    /// The selected series over the last `span` of completed fine buckets — every
    /// bucket strictly before the current in-progress bucket `[floor(now, width), now]`.
    ///
    /// A non-zero `span` that is not a multiple of the fine bucket width rounds up to whole
    /// buckets so the returned window's duration matches the exact number of buckets admitted,
    /// keeping `sum()` and `rate()` exact. Periodic per-second readers use this rather than
    /// [`Self::window`] so a tick's phase within the second neither excludes the just-finished
    /// bucket while the current bucket is still empty nor overlaps two consecutive buckets.
    pub fn completed(&self, span: Duration) -> Window {
        self.read(Range::completed(&self.core, span), None).window()
    }

    /// The selected series over the last `span` split by the values of
    /// their label `key`: one window per value, each combining the series
    /// that carry it as [`Self::window`] combines a selection. A series
    /// without the label is in none, and a value is present only when a
    /// series carrying it has a bucket in the window.
    pub fn by(&self, span: Duration, key: &str) -> BTreeMap<String, Window> {
        self.read(Range::last(&self.core, span), Some(Group::Label(key)))
            .windows
    }

    /// The selected series over the last `span`, one window per label set: each window combines
    /// the series of one set across revisions, keyed by the set as Prometheus writes it
    /// (`{kernel="kernel::gemm"}`, the empty string for a series of no label).
    pub fn each(&self, span: Duration) -> BTreeMap<String, Window> {
        self.read(Range::last(&self.core, span), Some(Group::Labels))
            .windows
    }

    /// One read of the store for the selected rows of `range` ([`Self::fold`]).
    fn read(&self, range: Range, key: Option<Group<'_>>) -> Folded {
        self.core
            .read_stats(range.now, |table| self.fold(table, &range, key))
    }

    /// One pass over the selected rows of `table` that `range` admits, combining each row into
    /// the window of its group, or into the one window `""` when no group splits them.
    fn fold(&self, table: &Table, range: &Range, key: Option<Group<'_>>) -> Folded {
        let mut folded = Folded {
            instrument: table.instrument(&self.name),
            span: range.span,
            windows: BTreeMap::new(),
        };
        let Some(instrument) = folded.instrument else {
            return folded;
        };

        let mut folds: BTreeMap<String, Fold<'_>> = BTreeMap::new();
        let names = std::slice::from_ref(&self.name);
        table.rows(Some(names), range.now, |row| {
            if row.bucket.start < range.start
                || range.end.is_some_and(|end| row.bucket.start >= end)
            {
                return;
            }
            if self
                .revision
                .is_some_and(|revision| revision != row.revision)
            {
                return;
            }
            if !self
                .labels
                .iter()
                .all(|(key, value)| row.labels.get(key) == Some(value))
            {
                return;
            }
            let group = match key {
                None => String::new(),
                Some(Group::Label(key)) => match row.labels.get(key) {
                    Some(value) => value.clone(),
                    None => return,
                },
                Some(Group::Labels) => labelled(row.labels),
            };

            folds
                .entry(group)
                .or_insert_with(|| Fold {
                    window: Window::new(Some(instrument), range.span),
                    gauge: None,
                })
                .add(&row, instrument);
        });
        folded.windows = folds
            .into_iter()
            .map(|(group, fold)| (group, fold.finish()))
            .collect();

        folded
    }
}

/// What splits the rows of a selection into windows ([`Series::fold`]).
#[derive(Clone, Copy)]
enum Group<'a> {
    /// The value of one label: a row without it is in no window.
    Label(&'a str),
    /// The whole label set.
    Labels,
}

/// A label set as Prometheus' text format writes it after a metric's name: `{key="value",...}`
/// in key order, or the empty string for no label.
fn labelled(labels: &super::Labels) -> String {
    if labels.is_empty() {
        return String::new();
    }
    let pairs: Vec<String> = labels
        .iter()
        .map(|(key, value)| format!("{key}=\"{value}\""))
        .collect();
    format!("{{{}}}", pairs.join(","))
}

/// One window being combined from rows. Rows of one `(labels, revision)` series arrive together
/// and in time order, and all revisions of one `labels` arrive consecutively (`Table::rows`).
///
/// Counters add and histograms merge across every selected series (label sets and revisions).
/// Gauges collapse across revisions of the same label set by keeping the latest
/// `(bucket.start, revision)` per bucket and overall (matching Prometheus exposition), then
/// add across distinct label sets.
struct Fold<'a> {
    window: Window,
    gauge: Option<GaugeLabel<'a>>,
}

/// Gauge accumulator for one label set across its configuration revisions.
struct GaugeLabel<'a> {
    labels: &'a super::Labels,
    /// Per-bucket latest reading across revisions of `labels`: `start -> (revision, value)`.
    buckets: BTreeMap<i64, (u64, f64)>,
    /// Newest reading across revisions of `labels`: `(start, revision, value)`.
    latest: Option<(i64, u64, f64)>,
}

impl<'a> GaugeLabel<'a> {
    fn new(labels: &'a super::Labels) -> Self {
        Self {
            labels,
            buckets: BTreeMap::new(),
            latest: None,
        }
    }

    fn record(&mut self, row: &super::stats::Row<'a>) {
        let start = row.bucket.start;
        let revision = row.revision;
        let value = row.bucket.value.number();
        self.buckets
            .entry(start)
            .and_modify(|(best_rev, best_val)| {
                if revision >= *best_rev {
                    *best_rev = revision;
                    *best_val = value;
                }
            })
            .or_insert((revision, value));
        match self.latest {
            Some((best_start, best_rev, _)) if (start, revision) < (best_start, best_rev) => {}
            _ => self.latest = Some((start, revision, value)),
        }
    }

    fn flush_into(self, window: &mut Window) {
        if let Some((_, _, last)) = self.latest {
            window.add_latest(last);
        }
        for (start, (_, value)) in self.buckets {
            // Across distinct label sets a gauge adds; within one label set revisions were
            // already collapsed above.
            window.merge_bucket(
                start,
                &super::stats::Value::Number(value),
                Instrument::Counter,
            );
        }
    }
}

impl<'a> Fold<'a> {
    fn add(&mut self, row: &super::stats::Row<'a>, instrument: Instrument) {
        if instrument == Instrument::Gauge {
            let same_labels = self
                .gauge
                .as_ref()
                .is_some_and(|current| current.labels == row.labels);
            if !same_labels {
                if let Some(previous) = self.gauge.take() {
                    previous.flush_into(&mut self.window);
                }
                self.gauge = Some(GaugeLabel::new(row.labels));
            }
            if let Some(current) = &mut self.gauge {
                current.record(row);
            }
            return;
        }

        self.window
            .merge_bucket(row.bucket.start, &row.bucket.value, instrument);
    }

    fn finish(mut self) -> Window {
        if let Some(current) = self.gauge.take() {
            current.flush_into(&mut self.window);
        }
        self.window
    }
}

/// The events a selection of kind and writer admits.
#[derive(Clone, Debug)]
pub struct Events {
    core: Arc<Core>,
    kind: Option<Kind>,
    writer: Option<String>,
}

impl Events {
    pub(super) fn new(core: Arc<Core>) -> Self {
        Self {
            core,
            kind: None,
            writer: None,
        }
    }

    /// Keeps the events of `kind`.
    pub fn kind(mut self, kind: Kind) -> Self {
        self.kind = Some(kind);
        self
    }

    /// Keeps the events whose writer (the `writer` label) is `writer`: the
    /// start, the operator, the Dynamo sidecar or a program.
    pub fn writer(mut self, writer: &str) -> Self {
        self.writer = Some(writer.to_owned());
        self
    }

    fn admits(&self, event: &Event) -> bool {
        self.kind.is_none_or(|kind| kind == event.kind)
            && self
                .writer
                .as_ref()
                .is_none_or(|writer| event.labels.get(WRITER) == Some(writer))
    }

    /// The newest selected event.
    pub fn last(&self) -> Option<Event> {
        self.core.read_events(|table| {
            table
                .after(0)
                .rev()
                .find(|event| self.admits(event))
                .cloned()
        })
    }

    /// The selected events recorded within the last `span`, oldest first.
    pub fn window(&self, span: Duration) -> Vec<Event> {
        let start = self.core.now().checked_sub(span);

        self.core.read_events(|table| {
            table
                .after(0)
                .filter(|event| start.is_none_or(|start| event.time >= start))
                .filter(|event| self.admits(event))
                .cloned()
                .collect()
        })
    }
}
