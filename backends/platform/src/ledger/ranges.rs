//! Range interning, fill/follow flags, and direct-mapping lifecycle for [`super::DeviceMonitor`].

use std::collections::{BTreeMap, VecDeque};

use hlse_core::regions::RegionAccess;

use super::{FastMap, FastSet};
use crate::trace::Range;

/// Maximum unmapped-address tombstones retained to suppress immediate duplicate `release`/`unmap`
/// calls without growing unboundedly over long runs.
pub(crate) const MAX_UNMAPPED_TOMBSTONES: usize = 4096;

/// Bit flags per model range index (`range_flags[range_id]`).
///
/// - `FLAG_MAPPED`: this range is currently mapped in `DeviceModel` (via an explicit `map` /
///   `map_with`, or as a sub-slice derived from an already explicitly mapped `Owned` parent span).
/// - `FLAG_SUBSLICE`: this range is a sub-slice address strictly inside an explicitly mapped
///   parent region span `[base, end)`, released and unmapped when its parent region unmaps.
pub(super) const FLAG_MAPPED: u8 = 1 << 0;
pub(super) const FLAG_SUBSLICE: u8 = 1 << 1;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapState {
    Owned,
    Retiring,
}

/// Tracks interned direct (`Range::Address`) and paged (`Range::Page`) ranges, their per-range
/// tracking flags, region access spans, and the live mapping/tombstone lifecycle of directly
/// addressed ranges.
///
/// Owned by the process trace recorder (`crate::trace`) and borrowed by [`super::DeviceMonitor`]
/// so the recorder and live checker share one mapping table even when the ledger is inactive.
///
/// Invariant: `range_keys.len() == range_flags.len()`, indexed by `model_range_id`.
pub struct RangeRegistry {
    /// Directly addressed range (`Range::Address(addr)`) -> `model_range_id`.
    direct_ranges: FastMap<u64, usize>,
    /// Arena page ranges grouped by `(base, arena)` so batched reads hash only one `u64` offset.
    page_ranges: FastMap<(u64, u32), FastMap<u64, usize>>,
    /// Reverse lookup `model_range_id -> Range`.
    range_keys: Vec<Range>,
    /// Per-model-range bit flags (`FLAG_MAPPED`, `FLAG_SUBSLICE`).
    range_flags: Vec<u8>,
    /// Known non-overlapping region spans (`start -> (end, access)`) recorded from `map` /
    /// `remap` / guard declarations so sub-slices resolve to their containing region's access.
    region_spans: BTreeMap<u64, (u64, RegionAccess)>,
    /// Live mapping lifecycle (`Owned | Retiring`) of directly addressed ranges seen through
    /// `map`/`release`/`unmap`.
    mapped: FastMap<u64, MapState>,
    /// Bounded FIFO of recently unmapped addresses suppressing immediate duplicate teardown calls.
    unmapped_order: VecDeque<u64>,
    unmapped_set: FastSet<u64>,
}

impl Default for RangeRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl RangeRegistry {
    pub fn new() -> Self {
        Self {
            direct_ranges: FastMap::default(),
            page_ranges: FastMap::default(),
            range_keys: Vec::new(),
            range_flags: Vec::new(),
            region_spans: BTreeMap::new(),
            mapped: FastMap::default(),
            unmapped_order: VecDeque::new(),
            unmapped_set: FastSet::default(),
        }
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

    pub(super) fn remove_direct(&mut self, address: u64) -> Option<usize> {
        self.direct_ranges.remove(&address)
    }

    /// Returns whether any direct address inside `[start, end)` is currently registered.
    pub(crate) fn has_direct_in(&self, start: u64, end: u64) -> bool {
        self.direct_ranges
            .keys()
            .any(|&addr| start <= addr && addr < end)
    }

    /// Returns all currently registered direct `(address, model_range_id)` entries falling inside
    /// `[start, end)`.
    pub(super) fn direct_addresses_in(&self, start: u64, end: u64) -> Vec<(u64, usize)> {
        self.direct_ranges
            .iter()
            .filter_map(|(&addr, &id)| (start <= addr && addr < end).then_some((addr, id)))
            .collect()
    }

    /// Records the access permission of non-empty region `[start, start + bytes)`, replacing any
    /// overlapping stale span.
    pub(crate) fn insert_span(&mut self, start: u64, bytes: u64, access: RegionAccess) {
        if bytes == 0 {
            return;
        }
        let end = start.saturating_add(bytes);
        let overlapping: Vec<u64> = self
            .region_spans
            .range(..end)
            .filter_map(|(&s, &(e, _))| (e > start).then_some(s))
            .collect();
        for key in overlapping {
            self.region_spans.remove(&key);
        }
        self.region_spans.insert(start, (end, access));
    }

    /// Removes the region span starting at `start`, returning `(end, access)` if present.
    pub(crate) fn remove_span(&mut self, start: u64) -> Option<(u64, RegionAccess)> {
        self.region_spans.remove(&start)
    }

    /// Returns `(end, access)` if a recorded region span starts exactly at `start`.
    pub(super) fn span_starting_at(&self, start: u64) -> Option<(u64, RegionAccess)> {
        self.region_spans.get(&start).copied()
    }

    /// Finds the recorded region span containing `address`, returning `(start, end, access)`.
    pub(super) fn span_containing(&self, address: u64) -> Option<(u64, u64, RegionAccess)> {
        let (&start, &(end, access)) = self.region_spans.range(..=address).next_back()?;
        (address < end).then_some((start, end, access))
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

    pub(crate) fn mapping_state(&self, address: u64) -> Option<MapState> {
        self.mapped.get(&address).copied()
    }

    pub(crate) fn set_mapping(&mut self, address: u64, state: MapState) {
        self.mapped.insert(address, state);
    }

    pub(super) fn clear_mapping(&mut self, address: u64) {
        self.mapped.remove(&address);
    }

    pub(crate) fn is_unmapped(&self, address: u64) -> bool {
        self.unmapped_set.contains(&address)
    }

    pub(crate) fn mark_unmapped(&mut self, address: u64) {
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

    pub(crate) fn clear_unmapped(&mut self, address: u64) {
        self.unmapped_set.remove(&address);
    }

    #[cfg(test)]
    pub(crate) fn mapped_is_empty(&self) -> bool {
        self.mapped.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn tombstone_counts(&self) -> (usize, usize) {
        (self.unmapped_set.len(), self.unmapped_order.len())
    }
}
