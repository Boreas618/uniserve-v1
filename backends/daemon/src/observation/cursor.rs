//! Cursors over the observation tables: their rows read a bounded batch at a time, so a reader in
//! another process takes a table of any size a message at a time (`proto::FETCH_MAX_BYTES`), and
//! a bounded number of rows at a time (`proto::FETCH_MAX_ROWS`), while the table goes on taking
//! writes.
//!
//! A cursor over `stats` is declared over the series its metrics hold at that moment, and reads
//! them one after another. Each series is read whole under one hold of the table's lock, at the
//! moment the cursor reaches it, as the series' one timeline without overlap (`stats` module
//! documentation): a sum over a cursor counts every write the series held then exactly once,
//! whichever batch its rows land in.
//!
//! A cursor over `events` is declared over the events of its kinds appended up to that moment,
//! and reads them in append order, the ones the table no longer retains when the cursor reaches
//! them left out; the spans the deployment's processes hold, which are rows of the table but no
//! entries of the store (`spans` module), are read once at the declaration, when its kinds admit
//! them, and follow the stored events.
//!
//! The rows a batch has no room for wait in the cursor for the next batch; a table's lock is
//! never held across batches.

use std::collections::VecDeque;
use std::sync::Arc;

use super::core::Core;
use super::events::Event;
use super::stats::Labels;
use super::{event_row, write_stat_row_json};

// NAME-PENDING: `Cursor`, `Cursor::fetch`.
/// A cursor over the rows of an observation table ([`super::Store::cursor`]).
pub struct Cursor {
    core: Arc<Core>,
    source: Source,
    /// The JSON text of the rows read last that no batch took yet, back to back, with where each
    /// row ends in it.
    rest: Vec<u8>,
    ends: VecDeque<usize>,
    /// Where the first row no batch took starts in `rest`.
    start: usize,
}

/// What a cursor reads next.
enum Source {
    /// The `stats` series it has not read yet, by name, label set and revision.
    Stats(std::vec::IntoIter<(String, Labels, u64)>),
    /// The `events`: the stored ones of `kinds` (every kind when empty) after `after` up to
    /// `until`, then `spans`.
    Events {
        kinds: Vec<String>,
        after: u64,
        until: u64,
        spans: std::vec::IntoIter<Event>,
    },
    /// The series the deployment exports at `/metrics` (`Store::prometheus_snapshot_json`), read
    /// whole at the first read; `true` once read.
    Metrics(bool),
}

impl std::fmt::Debug for Cursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let table = match &self.source {
            Source::Stats(_) => "stats",
            Source::Events { .. } => "events",
            Source::Metrics(_) => "metrics",
        };
        f.debug_struct("Cursor")
            .field("table", &table)
            .field("rows", &self.ends.len())
            .finish_non_exhaustive()
    }
}

/// The stored events a cursor reads under one hold of the table's lock: as many as a batch of
/// [`proto::FETCH_MAX_BYTES`] holds of rows a few hundred bytes long, so the lock is held briefly.
const EVENTS_PER_READ: usize = 4096;

impl Cursor {
    /// A cursor over the rows of `series` in `core`'s `stats` table, read in that order.
    pub(super) fn stats(core: Arc<Core>, series: Vec<(String, Labels, u64)>) -> Self {
        Self::over(core, Source::Stats(series.into_iter()))
    }

    /// A cursor over `core`'s stored events of `kinds` (every kind when empty) up to the event
    /// `until`, then `spans`.
    pub(super) fn events(
        core: Arc<Core>,
        kinds: Vec<String>,
        until: u64,
        spans: Vec<Event>,
    ) -> Self {
        Self::over(
            core,
            Source::Events {
                kinds,
                after: 0,
                until,
                spans: spans.into_iter(),
            },
        )
    }

    /// A cursor over the series `core` exports at `/metrics`.
    pub(super) fn metrics(core: Arc<Core>) -> Self {
        Self::over(core, Source::Metrics(false))
    }

    fn over(core: Arc<Core>, source: Source) -> Self {
        Self {
            core,
            source,
            rest: Vec::new(),
            ends: VecDeque::new(),
            start: 0,
        }
    }

    /// The cursor's next rows as a JSON array of at most `max_bytes` and at most `max_rows` rows,
    /// in the schema of the table's snapshot (`Store::stats_snapshot_json`,
    /// `Store::events_snapshot_json`); an empty array once it read every row. A row longer than
    /// `max_bytes` goes alone, so every fetch before the last moves the cursor on.
    pub fn fetch(&mut self, max_bytes: usize, max_rows: usize) -> Vec<u8> {
        let mut batch = Vec::with_capacity(max_bytes.min(1 << 20));
        batch.push(b'[');
        let mut first = true;
        let mut rows = 0;
        loop {
            while let Some(&end) = self.ends.front() {
                let row = &self.rest[self.start..end];
                // The row, its separator and the closing bracket must fit the batch, and the
                // batch must have room for another row.
                if !first && (rows >= max_rows || batch.len() + 1 + row.len() + 1 > max_bytes) {
                    batch.push(b']');
                    return batch;
                }
                rows += 1;
                if !first {
                    batch.push(b',');
                }
                batch.extend_from_slice(row);
                first = false;
                self.start = end;
                self.ends.pop_front();
            }
            self.rest.clear();
            self.start = 0;
            if !self.read() {
                break;
            }
        }
        batch.push(b']');
        batch
    }

    /// Reads the next rows into `rest`: one `stats` series whole, or the next stored events, or
    /// the spans, or the exported series. Returns `false` once nothing is left.
    fn read(&mut self) -> bool {
        let (rest, ends) = (&mut self.rest, &mut self.ends);
        match &mut self.source {
            Source::Stats(series) => {
                let Some((name, labels, revision)) = series.next() else {
                    return false;
                };
                self.core
                    .read_series((&name, &labels, revision), |instrument, bucket| {
                        // Each row is written alone; the batch places the separators.
                        let mut alone = true;
                        write_stat_row_json(
                            rest, &mut alone, &name, instrument, &labels, revision, bucket,
                        );
                        ends.push_back(rest.len());
                    });
                true
            }
            Source::Metrics(read) => {
                if std::mem::replace(read, true) {
                    return false;
                }
                self.core.read_stats_current(|table| {
                    table.prometheus_rows(|name, instrument, labels, revision, bucket| {
                        let mut alone = true;
                        write_stat_row_json(
                            rest, &mut alone, name, instrument, labels, revision, bucket,
                        );
                        ends.push_back(rest.len());
                    });
                });
                true
            }
            Source::Events {
                kinds,
                after,
                until,
                spans,
            } => {
                let admits = |event: &Event| {
                    kinds.is_empty() || kinds.iter().any(|k| k == event.kind.as_str())
                };
                let mut read = false;
                self.core.read_events(|table| {
                    for event in table
                        .after(*after)
                        .take_while(|event| event.id <= *until)
                        .take(EVENTS_PER_READ)
                    {
                        *after = event.id;
                        read = true;
                        if admits(event) {
                            let _ = serde_json::to_writer(&mut *rest, &event_row(event.clone()));
                            ends.push_back(rest.len());
                        }
                    }
                });
                if read {
                    return true;
                }
                // The stored events are read: the spans follow, a read's worth at a time.
                let mut any = false;
                for event in spans.by_ref().take(EVENTS_PER_READ) {
                    any = true;
                    if admits(&event) {
                        let _ = serde_json::to_writer(&mut *rest, &event_row(event));
                        ends.push_back(rest.len());
                    }
                }
                any
            }
        }
    }
}
