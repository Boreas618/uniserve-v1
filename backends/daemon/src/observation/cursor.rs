//! Cursors over the `stats` table: its rows read a bounded batch at a time, so a reader in
//! another process takes a table of any size a message at a time (`proto::FETCH_MAX_BYTES`)
//! while the table goes on taking writes.
//!
//! A cursor is declared over the series its metrics hold at that moment, and reads them one
//! after another. Each series is read whole under one hold of the table's lock, at the moment
//! the cursor reaches it, as the series' one timeline without overlap (`stats` module
//! documentation): a sum over a cursor counts every write the series held then exactly once,
//! whichever batch its rows land in. A series' rows a batch has no room for wait in the cursor
//! for the next batch; the table's lock is never held across batches.

use std::collections::VecDeque;
use std::sync::Arc;

use super::core::Core;
use super::stats::Labels;
use super::write_stat_row_json;

// NAME-PENDING: `Cursor`, `Cursor::fetch`.
/// A cursor over the `stats` rows of a set of series ([`super::Store::cursor`]).
pub struct Cursor {
    core: Arc<Core>,
    /// The series the cursor has not read yet, by name, label set and revision.
    series: std::vec::IntoIter<(String, Labels, u64)>,
    /// The JSON text of the rows of the series read last that no batch took yet, back to back,
    /// with where each row ends in it.
    rest: Vec<u8>,
    ends: VecDeque<usize>,
    /// Where the first row no batch took starts in `rest`.
    start: usize,
}

impl std::fmt::Debug for Cursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cursor")
            .field("series", &self.series.len())
            .field("rows", &self.ends.len())
            .finish_non_exhaustive()
    }
}

impl Cursor {
    /// A cursor over the rows of `series` in `core`'s `stats` table, read in that order.
    pub(super) fn new(core: Arc<Core>, series: Vec<(String, Labels, u64)>) -> Self {
        Self {
            core,
            series: series.into_iter(),
            rest: Vec::new(),
            ends: VecDeque::new(),
            start: 0,
        }
    }

    /// The cursor's next rows as a JSON array of at most `max_bytes`, in the schema of
    /// `Store::stats_snapshot_json`; an empty array once it read every row. A row longer than
    /// `max_bytes` goes alone, so every fetch before the last moves the cursor on.
    pub fn fetch(&mut self, max_bytes: usize) -> Vec<u8> {
        let mut batch = Vec::with_capacity(max_bytes.min(1 << 20));
        batch.push(b'[');
        let mut first = true;
        loop {
            while let Some(&end) = self.ends.front() {
                let row = &self.rest[self.start..end];
                // The row, its separator and the closing bracket must fit the batch.
                if !first && batch.len() + 1 + row.len() + 1 > max_bytes {
                    batch.push(b']');
                    return batch;
                }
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

            let Some((name, labels, revision)) = self.series.next() else {
                break;
            };
            let (rest, ends) = (&mut self.rest, &mut self.ends);
            self.core
                .read_series((&name, &labels, revision), |instrument, bucket| {
                    // Each row is written alone; the batch places the separators.
                    let mut alone = true;
                    write_stat_row_json(
                        rest, &mut alone, &name, instrument, &labels, revision, bucket,
                    );
                    ends.push_back(rest.len());
                });
        }
        batch.push(b']');
        batch
    }
}
