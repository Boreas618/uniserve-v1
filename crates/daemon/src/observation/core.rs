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
    time.duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_nanos()).unwrap_or(i64::MAX)
        })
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
        Ok(Self {
            clock,
            limits,
            stats: Mutex::new(stats::Table::new(limits)),
            events: Mutex::default(),
            appended: watch::Sender::new(0),
            spans: Mutex::new(None),
        })
    }

    pub(super) fn now(&self) -> SystemTime {
        self.clock.now()
    }

    pub(super) fn fine_width(&self) -> i64 {
        self.limits.fine_width
    }

    pub(super) fn subscribe_appended(&self) -> watch::Receiver<u64> {
        self.appended.subscribe()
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

    pub(super) fn append(&self, kind: Kind, labels: Labels, fields: Fields, revision: u64) -> u64 {
        let now = self.now();
        let id = {
            let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
            table.append(now, kind, labels, fields, revision, &self.limits)
        };
        self.appended.send_replace(id);
        id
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
    pub(super) fn read_stats<T>(&self, now: i64, read: impl FnOnce(&stats::Table) -> T) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune(now);
        read(&table)
    }

    /// Ages the `events` table to now and reads it.
    pub(super) fn read_events<T>(&self, read: impl FnOnce(&events::Table) -> T) -> T {
        let now = self.now();
        let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune(now, &self.limits);
        read(&table)
    }
}
