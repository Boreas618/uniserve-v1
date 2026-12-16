//! Diagnostic memory-trace bookkeeping for table-indexed KV cache pages.
//!
//! Populated exclusively when `platform::trace::wants("issue")` is active (memory tracing or live
//! device ledger verification); zero-cost no-op during normal serving.

use std::collections::{BTreeMap, HashMap, HashSet};

use platform::Stream;
use storage::runtime::Page;

use super::KvStorage;
use super::tables::{PageTable, TableEntry};
use crate::batch::ScheduleOutput;
use crate::error::Result;

/// Diagnostic page-access tracker held on [`KvStorage`] and populated only while
/// `platform::trace::wants("issue")` is enabled.
#[derive(Default)]
pub(super) struct TraceState {
    /// Newly attached pages per `(slot, class)` not yet read by a forward.
    pending_reads: HashMap<(u32, u8), Vec<Page>>,
    /// Currently writable blocks per `(slot, class)`.
    writable_blocks: HashMap<(u32, u8), BTreeMap<u32, Vec<Page>>>,
}

impl TraceState {
    /// Records one table-entry update for an appended class during page-table synchronization.
    pub(super) fn record_entry(&mut self, entry: TableEntry) {
        let key = (entry.slot, entry.class);
        match entry.page {
            Some(page) => {
                self.pending_reads.entry(key).or_default().push(page);
                if entry.writable {
                    self.writable_blocks
                        .entry(key)
                        .or_default()
                        .insert(entry.position, vec![page]);
                } else if let Some(blocks) = self.writable_blocks.get_mut(&key) {
                    blocks.remove(&entry.position);
                    if blocks.is_empty() {
                        self.writable_blocks.remove(&key);
                    }
                }
            }
            None => {
                self.pending_reads.remove(&key);
                if let Some(blocks) = self.writable_blocks.get_mut(&key) {
                    blocks.remove(&entry.position);
                    if blocks.is_empty() {
                        self.writable_blocks.remove(&key);
                    }
                }
            }
        }
    }

    pub(super) fn writable_blocks(
        &self,
        slot: u32,
        class: u8,
    ) -> Option<&BTreeMap<u32, Vec<Page>>> {
        self.writable_blocks.get(&(slot, class))
    }

    pub(super) fn take_pending_reads(&mut self, slot: u32, class: u8) -> Option<Vec<Page>> {
        self.pending_reads.remove(&(slot, class))
    }
}

impl KvStorage {
    /// Qualifies an arena page by this arena's base address so distinct TP ranks in one process do
    /// not collide on region number 0.
    pub(super) fn traced_arena(&self, page: &Page) -> platform::trace::Range {
        platform::trace::Range::Page {
            base: self.arena.address(0),
            arena: page.arena,
            offset: page.offset,
        }
    }

    /// Qualifies an arena or host-tier page by its owning mapping's base address.
    pub(super) fn traced_page(&self, page: &Page) -> platform::trace::Range {
        let is_arena = self.regions.as_ref().is_none_or(|regions| {
            u32::from(regions.arena) == page.arena
                || regions.arena_ro.map(u32::from) == Some(page.arena)
        });
        let base = if is_arena {
            self.arena.address(0)
        } else {
            self.host.as_ref().map_or(0, |host| host.base(page))
        };
        platform::trace::Range::Page {
            base,
            arena: page.arena,
            offset: page.offset,
        }
    }

    /// States a forward's partial writes and attention reads of active and newly attached cache
    /// pages on `stream`, binding `NoUninitRead` and cross-stream `Order` for table-indexed pages.
    ///
    /// No-op when neither memory tracing nor the live device ledger wants `issue` records.
    pub(crate) fn trace_forward_pages(
        &mut self,
        batch: &ScheduleOutput,
        tables: &PageTable,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let Some(stream) = stream else {
            return Ok(());
        };
        if !platform::trace::wants("issue") {
            return Ok(());
        }
        let page_size = batch.columns.page_size;
        if page_size == 0 {
            return Ok(());
        }
        let classes = self.config.layout.classes.len();
        let rows = &batch.columns.rows;
        if rows.calls.is_empty() {
            return Ok(());
        }
        let tokens = rows.tokens();
        let mut seen_blocks: HashSet<(u32, u8, u32)> = HashSet::new();
        let mut seen_pages: HashSet<(u32, u64)> = HashSet::new();
        let mut issue_ops: Vec<platform::trace::IssueOp> = Vec::new();

        for call in &rows.calls {
            let Ok(class) = u8::try_from(call.cache_group) else {
                continue;
            };
            if usize::from(class) >= classes || self.per_page(class).is_err() {
                continue;
            }
            let first = rows
                .query_offsets
                .get(call.rows.start as usize)
                .and_then(|o| usize::try_from(*o).ok())
                .filter(|&o| o <= tokens)
                .unwrap_or(0);
            let last = rows
                .query_offsets
                .get(call.rows.end as usize)
                .and_then(|o| usize::try_from(*o).ok())
                .filter(|&o| o <= tokens)
                .unwrap_or(first);

            let mut touched_any = false;
            for token in first..last {
                let Some(pos) = rows
                    .cache_positions
                    .get(token)
                    .and_then(|&p| u32::try_from(p).ok())
                else {
                    continue;
                };
                let block = pos / page_size;
                touched_any = true;
                if !seen_blocks.insert((call.slot, class, block)) {
                    continue;
                }
                let writable = tables.writable(call.slot, class, block);
                for page in tables.pages(call.slot, class, block) {
                    let range = self.traced_arena(page);
                    seen_pages.insert((page.arena, page.offset));
                    if writable {
                        issue_ops.push(platform::trace::IssueOp {
                            range,
                            write: true,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                    }
                    issue_ops.push(platform::trace::IssueOp {
                        range,
                        write: false,
                        fill: false,
                        moved: false,
                        lease: 0,
                    });
                }
            }

            // Progress/decode steps compute cache positions on device (`cache_positions` may be
            // `-1`): cover only the slot's currently writable tail blocks in O(1) per request so
            // partial writes and reads of freshly placed decode pages are checked without scanning
            // every committed block of a long context.
            if !touched_any && let Some(blocks) = self.trace.writable_blocks(call.slot, class) {
                for (&block, pages) in blocks {
                    if !seen_blocks.insert((call.slot, class, block)) {
                        continue;
                    }
                    for page in pages {
                        let range = self.traced_arena(page);
                        seen_pages.insert((page.arena, page.offset));
                        issue_ops.push(platform::trace::IssueOp {
                            range,
                            write: true,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                        issue_ops.push(platform::trace::IssueOp {
                            range,
                            write: false,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                    }
                }
            }

            if let Some(pending) = self.trace.take_pending_reads(call.slot, class) {
                issue_ops.reserve(pending.len());
                for page in pending {
                    if seen_pages.insert((page.arena, page.offset)) {
                        issue_ops.push(platform::trace::IssueOp {
                            range: self.traced_arena(&page),
                            write: false,
                            fill: false,
                            moved: false,
                            lease: 0,
                        });
                    }
                }
            }
        }
        platform::trace::try_issue_batch(stream.raw(), &issue_ops)?;
        Ok(())
    }
}
