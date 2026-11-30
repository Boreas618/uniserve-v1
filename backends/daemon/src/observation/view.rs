//! The read-only views of the two tables that control programs read
//! (`State::stats`, `State::events`), and that the program host's
//! `evoserve.stats` and `evoserve.events` functions response from.
//!
//! The views are lazy: a `Series` or `Events` is a selection, and only
//! `Series::window`, `Events::last` and `Events::window` read the store, and
//! only the rows they select.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use super::core::{Core, WRITER, nanos};
use super::events::{Event, Kind};
use super::stats::Instrument;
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
        let (instrument, mut windows) = self.fold(span, None);
        windows
            .remove("")
            .unwrap_or_else(|| Window::new(instrument, span))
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
        let now = nanos(self.core.now());
        let width = self.core.fine_width();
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
        let start = end.saturating_sub(aligned);
        let effective = if aligned == span_ns {
            span
        } else {
            Duration::from_nanos(u64::try_from(aligned).unwrap_or(u64::MAX))
        };

        let (instrument, mut windows) = self.fold_range(now, start, Some(end), effective, None);
        windows
            .remove("")
            .unwrap_or_else(|| Window::new(instrument, effective))
    }

    /// The selected series over the last `span` split by the values of
    /// their label `key`: one window per value, each combining the series
    /// that carry it as [`Self::window`] combines a selection. A series
    /// without the label is in none, and a value is present only when a
    /// series carrying it has a bucket in the window.
    pub fn by(&self, span: Duration, key: &str) -> BTreeMap<String, Window> {
        self.fold(span, Some(Group::Label(key))).1
    }

    /// The selected series over the last `span`, one window per label set: each window combines
    /// the series of one set across revisions, keyed by the set as Prometheus writes it
    /// (`{kernel="kernel::gemm"}`, the empty string for a series of no label).
    pub fn each(&self, span: Duration) -> BTreeMap<String, Window> {
        self.fold(span, Some(Group::Labels)).1
    }

    /// One pass over the selected rows of the last `span`, combining each
    /// row into the window of its `group`, or into the one window `""` when
    /// no group splits them.
    fn fold(
        &self,
        span: Duration,
        key: Option<Group<'_>>,
    ) -> (Option<Instrument>, BTreeMap<String, Window>) {
        let now = nanos(self.core.now());
        let start = now.saturating_sub(i64::try_from(span.as_nanos()).unwrap_or(i64::MAX));
        self.fold_range(now, start, None, span, key)
    }

    /// One pass over the selected rows with `start <= bucket.start` (and `< end` when `end` is
    /// bounded), attributing them to windows of duration `span`.
    fn fold_range(
        &self,
        now: i64,
        start: i64,
        end: Option<i64>,
        span: Duration,
        key: Option<Group<'_>>,
    ) -> (Option<Instrument>, BTreeMap<String, Window>) {
        let mut instrument = None;
        let mut windows = BTreeMap::new();
        let names = [self.name.clone()];
        self.core.read_stats_named(Some(&names), now, |table| {
            instrument = table.instrument(&self.name);
            let Some(instrument) = instrument else {
                return;
            };

            let mut folds: BTreeMap<String, Fold<'_>> = BTreeMap::new();
            table.rows(Some(&names), now, |row| {
                if row.bucket.start < start || end.is_some_and(|end| row.bucket.start >= end) {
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
                        window: Window::new(Some(instrument), span),
                        current: None,
                    })
                    .add(&row, instrument);
            });
            windows = folds
                .into_iter()
                .map(|(group, fold)| (group, fold.finish()))
                .collect();
        });

        (instrument, windows)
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

/// One window being combined from rows, with the newest row of the series
/// being visited: rows of a series arrive together and in time order, so a
/// change of series ends the previous one's newest reading.
struct Fold<'a> {
    window: Window,
    current: Option<(&'a super::Labels, u64, f64)>,
}

impl<'a> Fold<'a> {
    fn add(&mut self, row: &super::stats::Row<'a>, instrument: Instrument) {
        match self.current {
            Some((labels, revision, _))
                if std::ptr::eq(labels, row.labels) && revision == row.revision => {}
            Some((_, _, last)) => self.window.add_latest(last),
            None => {}
        }
        self.current = Some((row.labels, row.revision, row.bucket.value.number()));

        let fold = match instrument {
            // Across series a gauge adds; within one, `Value::fold`
            // would keep the later reading.
            Instrument::Gauge => Instrument::Counter,
            instrument => instrument,
        };
        self.window
            .merge_bucket(row.bucket.start, &row.bucket.value, fold);
    }

    fn finish(mut self) -> Window {
        if let Some((_, _, last)) = self.current {
            self.window.add_latest(last);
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
