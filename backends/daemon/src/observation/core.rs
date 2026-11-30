//! Shared storage core of the observation store, held behind `Arc` by [`super::Store`], the
//! DataFusion table providers ([`super::table`]), and the lazy read views ([`super::view`]).

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use tokio::sync::watch;

use super::events::{self, Event, Fields, Kind};
use super::spans;
use super::stats::{self, Error, Instrument, Labels, Retention};

/// The label of a `log` event's writer: the part of the daemon or the process that wrote it.
pub const WRITER: &str = "writer";

/// The label of a `revision` event's submitter: `start`, `operator`, a controller's name, or
/// `dynamo` for the Dynamo sidecar's planner.
pub const SUBMITTER: &str = "submitter";

/// The source of the times the store records and reads windows against.
pub trait Clock: Send + Sync {
    fn now(&self) -> SystemTime;
}

/// The host's wall clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct System;

impl Clock for System {
    fn now(&self) -> SystemTime {
        SystemTime::now()
    }
}

/// Nanoseconds since the Unix epoch; earlier times are the epoch.
pub(super) fn nanos(time: SystemTime) -> i64 {
    i64::try_from(crate::clock::unix_nanos(time)).unwrap_or(i64::MAX)
}

/// Shared state of one observation store, independent of the DataFusion tables and read views
/// that project it.
pub(super) struct Core {
    clock: Arc<dyn Clock>,
    limits: stats::Limits,
    stats: Mutex<stats::Table>,
    events: Mutex<events::Table>,
    /// The id of the last appended event, which subscriptions wait on.
    appended: watch::Sender<u64>,
    /// What reads the deployment's spans for a query of `span` events ([`spans`]).
    spans: Mutex<Option<Arc<dyn spans::Source>>>,
}

impl fmt::Debug for Core {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Core")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl Core {
    pub(super) fn new(clock: Arc<dyn Clock>, retention: Retention) -> Result<Self, Error> {
        let limits = stats::Limits::new(&retention)?;
        // Each store, which is each image of the daemon's, numbers its events from its start
        // time in nanoseconds since the Unix epoch: above every id an earlier image issued (an
        // image appends far fewer than one event a nanosecond), so an id a reader names from an
        // earlier image reads from the oldest event this store keeps, never from the middle of
        // its events. This holds while the host's clock does not step back across the images.
        let first = u64::try_from(nanos(clock.now())).unwrap_or(0) + 1;
        let events = events::Table::starting(first);
        let appended = watch::Sender::new(events.last());

        Ok(Self {
            clock,
            limits,
            stats: Mutex::new(stats::Table::new(limits)),
            events: Mutex::new(events),
            appended,
            spans: Mutex::new(None),
        })
    }

    /// The id of the last appended event, which changes with each append.
    pub(super) fn appended(&self) -> watch::Receiver<u64> {
        self.appended.subscribe()
    }

    pub(super) fn now(&self) -> SystemTime {
        self.clock.now()
    }

    /// The fine tier's bucket width, in nanoseconds.
    pub(super) fn fine_width(&self) -> i64 {
        self.limits.fine_width
    }

    pub(super) fn record(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
        value: stats::Value,
    ) -> Result<(), Error> {
        let valid = name
            .bytes()
            .next()
            .is_some_and(|first| !first.is_ascii_digit())
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
        if !valid {
            return Err(Error::Name(name.to_owned()));
        }

        let now = nanos(self.now());
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        table.record(name, labels, revision, instrument, &value, now)
    }

    /// Records a batch of counter updates under a single `stats` lock acquisition and single
    /// wall-clock read, avoiding per-series lock/syscall churn on high-cardinality updates such
    /// as per-expert routing counters.
    pub(super) fn record_counters_batch(
        &self,
        name: &str,
        revision: u64,
        entries: &[(Labels, f64)],
    ) -> Result<(), Error> {
        if entries.is_empty() {
            return Ok(());
        }
        let now = nanos(self.now());
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        for (labels, value) in entries {
            table.record(
                name,
                labels,
                revision,
                Instrument::Counter,
                &stats::Value::Number(*value),
                now,
            )?;
        }
        Ok(())
    }

    /// Records a heterogeneous batch of probe samples under a single `stats` lock acquisition and
    /// single wall-clock read, preventing per-sample lock contention against `/metrics` scrapes
    /// during high-batch-size serving.
    pub(super) fn record_batch<'a>(
        &self,
        revision: u64,
        entries: impl IntoIterator<Item = (&'a str, Labels, Instrument, stats::Value)>,
    ) -> Result<(), Error> {
        let mut iter = entries.into_iter().peekable();
        if iter.peek().is_none() {
            return Ok(());
        }
        let now = nanos(self.now());
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        for (name, labels, instrument, value) in iter {
            let valid = name
                .bytes()
                .next()
                .is_some_and(|first| !first.is_ascii_digit())
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
            if !valid {
                return Err(Error::Name(name.to_owned()));
            }
            table.record(name, &labels, revision, instrument, &value, now)?;
        }
        Ok(())
    }

    pub(super) fn append(&self, kind: Kind, labels: Labels, fields: Fields, revision: u64) -> u64 {
        let now = self.now();
        let id = {
            let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
            table.append(now, kind, labels, fields, revision, &self.limits)
        };
        self.appended.send_replace(id);
        id
    }

    /// The id of the last event appended, `0` before the first.
    pub(super) fn last_event(&self) -> u64 {
        *self.appended.borrow()
    }

    pub(super) fn mark_stale(&self, name: &str, before: i64, matches: impl Fn(&Labels) -> bool) {
        self.stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .mark_stale(name, before, matches);
    }

    pub(super) fn forget(&self, revision: u64) {
        self.stats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .forget(revision);
    }

    pub(super) fn read_spans(&self, source: Option<Arc<dyn spans::Source>>) {
        *self.spans.lock().unwrap_or_else(PoisonError::into_inner) = source;
    }

    /// The spans the source reads, as events; none without a source.
    pub(super) async fn spans(&self) -> Vec<Event> {
        let source = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match source {
            Some(source) => source.read().await,
            None => Vec::new(),
        }
    }

    /// Ages the `stats` table to `now` and reads it.
    #[cfg(test)]
    pub(super) fn read_stats<T>(&self, now: i64, read: impl FnOnce(&stats::Table) -> T) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune(now);
        read(&table)
    }

    /// Ages only `names` (or every metric when `None`) to `now` and reads the `stats` table.
    pub(super) fn read_stats_named<T>(
        &self,
        names: Option<&[String]>,
        now: i64,
        read: impl FnOnce(&stats::Table) -> T,
    ) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune_names(names, now);
        read(&table)
    }

    /// Reads the `stats` table without pruning every historical series; safe for readers such as
    /// Prometheus exposition that only inspect running `total` summaries (which are invariant
    /// under time-bucket pruning).
    pub(super) fn read_stats_current<T>(&self, read: impl FnOnce(&stats::Table) -> T) -> T {
        let table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        read(&table)
    }

    /// The series of the metrics `names` selects (every metric when `None`) in the `stats` table
    /// now, each by its name, label set and revision.
    pub(super) fn stats_series(&self, names: Option<&[String]>) -> Vec<(String, Labels, u64)> {
        let table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        table.series(names)
    }

    /// Ages one series of the `stats` table to now and visits its rows, under one hold of the
    /// table's lock: a series reads at one instant, as one timeline without overlap.
    pub(super) fn read_series(
        &self,
        series: (&str, &Labels, u64),
        visit: impl FnMut(Instrument, &stats::Bucket),
    ) {
        let now = nanos(self.now());
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        table.read_series(series, now, visit);
    }

    /// Ages the `events` table to now and reads it.
    pub(super) fn read_events<T>(&self, read: impl FnOnce(&events::Table) -> T) -> T {
        let now = self.now();
        let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune(now, &self.limits);
        read(&table)
    }
}
