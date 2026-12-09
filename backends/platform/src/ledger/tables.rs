//! Arena unit and device-table entry interning for [`super::DeviceLedger`].

use super::{FastMap, FastSet};

/// Sentinel stored in `entries_by_slot` for positions not yet registered with `DeviceModel`.
pub(super) const UNSET_ENTRY: usize = usize::MAX;

/// Tracks interned arena units, per-unit device-table entry reverse sets, and per-slot
/// device-table entry indices.
///
/// Invariants:
/// - `unit_addrs.len() == unit_entries.len() == units_seen.len()`, indexed by `model_unit_id`;
/// - `entry_keys.len() == entry_streams.len()`, indexed by `model_entry_id`.
pub(super) struct TableRegistry {
    units: FastMap<u64, usize>,
    /// Reverse lookup `model_unit_id -> unit_address`.
    unit_addrs: Vec<u64>,
    /// Model table entries that currently name (or recently named) each unit, avoiding O(total
    /// entries) scans during `pass_cleared_tables` and `unmap(dropped=true)`.
    unit_entries: Vec<FastSet<usize>>,
    /// Per-model-unit flag: whether the arena unit was already seen by an entry, map, or unmap
    /// (the startup `map` of an untouched held unit needs no `Grow`).
    units_seen: Vec<bool>,
    /// Device-table entries grouped by `(stream_handle, arena, class, slot)` and indexed directly
    /// by `position` (`UNSET_ENTRY` when unregistered) so batched slot table writes do one map
    /// lookup per slot instead of one per block.
    entries_by_slot: FastMap<(usize, u64, u8, u32), Vec<usize>>,
    /// Reverse lookup `model_entry_id -> (stream_handle, arena, class, slot, position)`.
    entry_keys: Vec<(usize, u64, u8, u32, u32)>,
    /// Model stream index owning each model table entry, for `pass_cleared_tables`.
    entry_streams: Vec<usize>,
}

impl TableRegistry {
    pub(super) fn new() -> Self {
        Self {
            units: FastMap::default(),
            unit_addrs: Vec::new(),
            unit_entries: Vec::new(),
            units_seen: Vec::new(),
            entries_by_slot: FastMap::default(),
            entry_keys: Vec::new(),
            entry_streams: Vec::new(),
        }
    }

    pub(super) fn unit_count(&self) -> usize {
        self.units.len()
    }

    pub(super) fn entry_count(&self) -> usize {
        self.entry_streams.len()
    }

    pub(super) fn get_unit(&self, unit_address: u64) -> Option<usize> {
        self.units.get(&unit_address).copied()
    }

    pub(super) fn insert_unit(&mut self, unit_address: u64, id: usize) {
        self.units.insert(unit_address, id);
        self.unit_addrs.push(unit_address);
        self.unit_entries.push(FastSet::default());
        self.units_seen.push(false);
    }

    pub(super) fn unit_addr(&self, id: usize) -> Option<u64> {
        self.unit_addrs.get(id).copied()
    }

    /// Marks `unit` as seen and returns whether this was the first time it was seen.
    pub(super) fn mark_unit_seen(&mut self, unit: usize) -> bool {
        !std::mem::replace(&mut self.units_seen[unit], true)
    }

    pub(super) fn record_unit_entry(&mut self, unit: usize, entry: usize) {
        self.unit_entries[unit].insert(entry);
    }

    pub(super) fn unit_entries_snapshot(&self, unit: usize) -> Vec<usize> {
        self.unit_entries[unit].iter().copied().collect()
    }

    pub(super) fn remove_unit_entry(&mut self, unit: usize, entry: usize) {
        self.unit_entries[unit].remove(&entry);
    }

    pub(super) fn get_entry(
        &self,
        stream_handle: usize,
        arena: u64,
        (class, slot, position): (u8, u32, u32),
    ) -> Option<usize> {
        self.entries_by_slot
            .get(&(stream_handle, arena, class, slot))
            .and_then(|positions| positions.get(position as usize).copied())
            .filter(|&id| id != UNSET_ENTRY)
    }

    pub(super) fn insert_entry(
        &mut self,
        stream_handle: usize,
        stream: usize,
        arena: u64,
        (class, slot, position): (u8, u32, u32),
        id: usize,
    ) {
        let pos = position as usize;
        let positions = self
            .entries_by_slot
            .entry((stream_handle, arena, class, slot))
            .or_default();
        self.entry_streams.push(stream);
        self.entry_keys
            .push((stream_handle, arena, class, slot, position));
        if pos >= positions.len() {
            positions.resize(pos + 1, UNSET_ENTRY);
        }
        positions[pos] = id;
    }

    /// Temporarily detaches the position array for `(stream_handle, arena, class, slot)` so
    /// `entry_batch` can resolve a run of writes in the same slot with a single map lookup.
    pub(super) fn take_slot_positions(
        &mut self,
        key: (usize, u64, u8, u32),
        min_len: usize,
    ) -> Vec<usize> {
        let mut positions = std::mem::take(self.entries_by_slot.entry(key).or_default());
        if min_len > positions.len() {
            positions.resize(min_len, UNSET_ENTRY);
        }
        positions
    }

    pub(super) fn restore_slot_positions(
        &mut self,
        key: (usize, u64, u8, u32),
        positions: Vec<usize>,
    ) {
        self.entries_by_slot.insert(key, positions);
    }

    pub(super) fn push_entry_metadata(
        &mut self,
        stream_id: usize,
        key: (usize, u64, u8, u32, u32),
    ) {
        self.entry_streams.push(stream_id);
        self.entry_keys.push(key);
    }

    pub(super) fn entry_stream(&self, entry: usize) -> usize {
        self.entry_streams[entry]
    }

    pub(super) fn entry_key(&self, entry: usize) -> Option<(usize, u64, u8, u32, u32)> {
        self.entry_keys.get(entry).copied()
    }
}
