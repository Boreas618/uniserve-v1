//! Range interning, fill/follow flags, and direct-mapping lifecycle for [`super::DeviceLedger`].

use std::collections::VecDeque;

use super::{FastMap, FastSet};
use crate::trace::Range;

/// Maximum unmapped-address tombstones retained to suppress immediate duplicate `release`/`unmap`
/// calls without growing unboundedly over long runs.
const MAX_UNMAPPED_TOMBSTONES: usize = 4096;

/// Bit flags per model range index (`range_flags[range_id]`).
pub(super) const FLAG_FOLLOWED: u8 = 1 << 0;
pub(super) const FLAG_IMPLICIT_FOLLOWED: u8 = 1 << 1;
pub(super) const FLAG_WRITTEN: u8 = 1 << 2;
pub(super) const FLAG_UNOBSERVED_WRITE: u8 = 1 << 3;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Held {
    Owned,
    Retiring,
}

/// Tracks interned direct (`Range::Address`) and paged (`Range::Page`) ranges, their per-range
/// tracking flags, and the live mapping/tombstone lifecycle of directly addressed ranges.
///
/// Invariant: `range_keys.len() == range_flags.len()`, indexed by `model_range_id`.
pub(super) struct RangeRegistry {
    /// Directly addressed range (`Range::Address(addr)`) -> `model_range_id`.
    direct_ranges: FastMap<u64, usize>,
    /// Arena page ranges grouped by `(base, arena)` so batched reads hash only one `u64` offset.
    page_ranges: FastMap<(u64, u32), FastMap<u64, usize>>,
    /// Reverse lookup `model_range_id -> Range`.
    range_keys: Vec<Range>,
    /// Per-model-range bit flags (`FLAG_FOLLOWED`, `FLAG_IMPLICIT_FOLLOWED`, `FLAG_WRITTEN`,
    /// `FLAG_UNOBSERVED_WRITE`).
    range_flags: Vec<u8>,
    /// Live mapping lifecycle (`Owned | Retiring`) of directly addressed ranges seen through
    /// `map`/`release`/`unmap`.
    mapped: FastMap<u64, Held>,
    /// Bounded FIFO of recently unmapped addresses suppressing immediate duplicate teardown calls.
    unmapped_order: VecDeque<u64>,
    unmapped_set: FastSet<u64>,
}

impl RangeRegistry {
    pub(super) fn new() -> Self {
        Self {
            direct_ranges: FastMap::default(),
            page_ranges: FastMap::default(),
            range_keys: Vec::new(),
            range_flags: Vec::new(),
            mapped: FastMap::default(),
            unmapped_order: VecDeque::new(),
            unmapped_set: FastSet::default(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.range_flags.len()
    }

    pub(super) fn key(&self, id: usize) -> Option<Range> {
        self.range_keys.get(id).copied()
    }

    #[inline]
    pub(super) fn flags(&self, id: usize) -> u8 {
        self.range_flags[id]
    }

    #[inline]
    pub(super) fn set_flags(&mut self, id: usize, flags: u8) {
        self.range_flags[id] = flags;
    }

    #[inline]
    pub(super) fn add_flags(&mut self, id: usize, mask: u8) {
        self.range_flags[id] |= mask;
    }

    #[inline]
    pub(super) fn clear_flags(&mut self, id: usize, mask: u8) {
        self.range_flags[id] &= !mask;
    }

    pub(super) fn get_direct(&self, address: u64) -> Option<usize> {
        self.direct_ranges.get(&address).copied()
    }

    pub(super) fn insert_direct(&mut self, address: u64, id: usize) {
        self.direct_ranges.insert(address, id);
        self.range_keys.push(Range::Address(address));
        self.range_flags.push(0);
    }

    pub(super) fn get_page(&self, base: u64, arena: u32, offset: u64) -> Option<usize> {
        self.page_ranges
            .get(&(base, arena))
            .and_then(|table| table.get(&offset).copied())
    }

    pub(super) fn insert_page(&mut self, base: u64, arena: u32, offset: u64, id: usize) {
        self.page_ranges
            .entry((base, arena))
            .or_default()
            .insert(offset, id);
        self.range_keys.push(Range::Page {
            base,
            arena,
            offset,
        });
        self.range_flags.push(0);
    }

    /// Temporarily detaches the per-arena page lookup map so `issue_batch` can resolve a run of
    /// pages in `(base, arena)` with a single outer map lookup and restore it afterwards.
    pub(super) fn take_page_table(&mut self, base: u64, arena: u32) -> FastMap<u64, usize> {
        std::mem::take(self.page_ranges.entry((base, arena)).or_default())
    }

    pub(super) fn restore_page_table(&mut self, base: u64, arena: u32, table: FastMap<u64, usize>) {
        self.page_ranges.insert((base, arena), table);
    }

    /// Records the reverse key and initial zero flags for a newly added page range whose offset
    /// was inserted into a detached page table during `issue_batch`.
    pub(super) fn push_range_slot(&mut self, range: Range) {
        self.range_keys.push(range);
        self.range_flags.push(0);
    }

    pub(super) fn mapping_state(&self, address: u64) -> Option<Held> {
        self.mapped.get(&address).copied()
    }

    pub(super) fn set_mapping(&mut self, address: u64, state: Held) {
        self.mapped.insert(address, state);
    }

    pub(super) fn is_unmapped(&self, address: u64) -> bool {
        self.unmapped_set.contains(&address)
    }

    pub(super) fn mark_unmapped(&mut self, address: u64) {
        self.mapped.remove(&address);
        if self.unmapped_set.insert(address) {
            self.unmapped_order.push_back(address);
            while self.unmapped_set.len() > MAX_UNMAPPED_TOMBSTONES {
                if let Some(oldest) = self.unmapped_order.pop_front() {
                    self.unmapped_set.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    pub(super) fn clear_unmapped(&mut self, address: u64) {
        self.unmapped_set.remove(&address);
    }
}
