//! KV page-table synchronization, per-page state resets/raises, and arena poison/readback.

use platform::{Event, Recording, Stream};
use storage::runtime::Page;

use super::KvStorage;
use super::layout;
use super::tables::{PageTable, PendingEntry, TableEntry};
use crate::error::{Error, Result};

/// Reusable per-step scratch buffers for [`KvStorage::sync_entries`] so steady-state
/// table/reset synchronization performs zero per-step heap allocations.
#[derive(Default)]
pub(super) struct ApplyScratch {
    entries: Vec<TableEntry>,
    resets: Vec<(u8, usize)>,
    raised: Vec<(u8, usize)>,
    cleared_rw: Vec<(u64, u64)>,
    cleared_ro: Vec<(u64, u64)>,
    cleared_pages: Vec<Page>,
    byte_runs: Vec<(u64, u64)>,
    index_runs: Vec<(u8, usize, usize)>,
}

impl ApplyScratch {
    /// Clears all scratch vectors while retaining their heap capacities.
    fn clear(&mut self) {
        self.entries.clear();
        self.resets.clear();
        self.raised.clear();
        self.cleared_rw.clear();
        self.cleared_ro.clear();
        self.cleared_pages.clear();
        self.byte_runs.clear();
        self.index_runs.clear();
    }
}

impl KvStorage {
    /// Marks `[first, first + count)` written (`1u8`) in appended class `class`'s per-page state
    /// through the base-private `Lease<ReadWrite>` (for immutable pages) or RW `Lease` (for
    /// mutable pages).
    pub fn mark_pages_written(
        &self,
        class: u8,
        first: usize,
        count: usize,
        stream: &Stream,
    ) -> Result<Event<Recording>> {
        self.per_page(class)?.mark_written(first, count, stream)
    }

    /// Synchronizes all pending entries from the worker's host [`PageTable`] into this rank's
    /// device page tables and per-page state on `stream` (`None` for a meta arena), with zero
    /// intermediate `Change` queue allocations.
    pub fn sync_tables(&mut self, host: &PageTable, stream: Option<&Stream>) -> Result<()> {
        self.sync_entries(host.pending(), stream)
    }

    /// Two-phase lock-safe wrapper around [`Self::sync_tables`] for callers holding a shared
    /// `Mutex<KvStorage>`: inspects whether any pending overwritten-class slot requires mapping
    /// new `column = 1` step-page VMM chunks, releases `Mutex<KvStorage>` BEFORE invoking
    /// [`StepGrowHandle::map_to`] (which performs `private::reserve` RPC, `cuMemMap`, and
    /// `fill_u8`), then re-acquires the lock only to retain any async zeroing event and apply
    /// device page-table updates. On the steady-state fast path where step chunks are already
    /// mapped, executes in a single lock acquisition with zero extra synchronization.
    pub fn sync_tables_unlocked(
        cache: &std::sync::Mutex<Self>,
        host: &PageTable,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let mut pending_zero: Vec<Event<Recording>> = Vec::new();
        loop {
            let mut guard = service::lock(cache);
            for event in pending_zero.drain(..) {
                guard.retain_work(event)?;
            }

            let classes = &guard.config.layout.classes;
            let mut max_overwritten_slot: u32 = 0;
            for entry in host.pending() {
                if !entry.pages.is_empty()
                    && matches!(
                        classes.get(usize::from(entry.class)),
                        Some(layout::Class::Overwritten(_))
                    )
                {
                    max_overwritten_slot = max_overwritten_slot.max(entry.slot);
                }
            }

            if max_overwritten_slot > 0
                && let Some((handle, needed)) = guard.pending_step_grow(max_overwritten_slot)
            {
                drop(guard);
                let (_, zero_event) = handle.map_to(needed, stream, false)?;
                if let Some(event) = zero_event {
                    pending_zero.push(event);
                }
                continue;
            }

            return guard.sync_tables(host, stream);
        }
    }

    /// Synchronizes borrowed [`PendingEntry`] updates into this rank's device page tables and
    /// per-page state on `stream` (`None` for a meta arena): validates every page against its
    /// sub-arena's held extent, enforces that writable entries never address hardware-RO
    /// `ImmutableArena`, translates `(arena, offset)` to arena VA offsets (`ImmutableArena` at
    /// `[0, region)`, `MutableArena` at `[mut_va_start, mut_va_start + region)`), resets per-page
    /// state, clears placed pages when requested, and writes changed table entries with zero
    /// steady-state per-step heap allocations.
    pub fn sync_entries<'a>(
        &mut self,
        entries: impl IntoIterator<Item = PendingEntry<'a>>,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let (arena_rw, arena_ro) = self.region_ids();
        let mut scratch = std::mem::take(&mut self.apply_scratch);
        scratch.clear();
        let result =
            self.sync_entries_with_scratch(entries, &mut scratch, arena_rw, arena_ro, stream);
        scratch.clear();
        self.apply_scratch = scratch;
        result
    }

    fn sync_entries_with_scratch<'a>(
        &mut self,
        entries: impl IntoIterator<Item = PendingEntry<'a>>,
        scratch: &mut ApplyScratch,
        arena_rw: Option<u32>,
        arena_ro: Option<u32>,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let classes = self.config.layout.classes.len();
        let clears = self.config.layout.clears_placed_pages();
        let trace_issues = platform::trace::wants("issue");
        let trace_places = platform::trace::wants("place");
        let mut max_overwritten_slot: u32 = 0;

        // Validate every page against its sub-arena's held extent and translate `page.offset`
        // into arena VA offsets before touching per-page state or device `PageTable` so any
        // refusal leaves state untouched.
        for entry in entries {
            if usize::from(entry.class) >= classes {
                continue;
            }
            let page = match entry.pages {
                [] => None,
                [single] => {
                    if self.arena.is_dual() && entry.writable && arena_ro == Some(single.arena) {
                        return Err(Error::Invalid(format!(
                            "writable block table entry (slot={}, class={}, position={}) cannot \
                             address read-only ImmutableArena page (arena={}, offset={})",
                            entry.slot, entry.class, entry.position, single.arena, single.offset
                        )));
                    }
                    let translated = self.arena.translate_page(single, arena_rw, arena_ro)?;
                    Some(Page {
                        arena: single.arena,
                        offset: translated,
                        bytes: single.bytes,
                    })
                }
                many => {
                    return Err(Error::Invalid(format!(
                        "the change of position {} of class {} of request slot {} is refused: \
                         {} pages for a block of one",
                        entry.position,
                        entry.class,
                        entry.slot,
                        many.len()
                    )));
                }
            };

            if let Some(page) = page
                && (entry.imported || entry.reset)
                && let layout::Class::Appended(appended) =
                    &self.config.layout.classes[usize::from(entry.class)]
                && let Some(per_page) = self.per_page.iter().find(|p| p.class == entry.class)
            {
                let align = per_page.align;
                if entry.imported {
                    for layer in 0..appended.layers {
                        let offset = appended.layer_offset(layer);
                        scratch
                            .raised
                            .push((entry.class, ((page.offset + offset) / align) as usize));
                    }
                }
                if entry.reset {
                    for layer in 0..appended.layers {
                        let offset = appended.layer_offset(layer);
                        scratch
                            .resets
                            .push((entry.class, ((page.offset + offset) / align) as usize));
                    }
                    // The whole block is cleared: every page of it lies inside it.
                    if clears {
                        if self.arena.is_dual() && arena_ro == Some(page.arena) {
                            scratch
                                .cleared_ro
                                .push((page.offset, page.offset + page.bytes));
                        } else {
                            scratch
                                .cleared_rw
                                .push((page.offset, page.offset + page.bytes));
                        }
                        if trace_places || trace_issues {
                            scratch.cleared_pages.push(page);
                        }
                    }
                }
            }

            if page.is_some()
                && matches!(
                    self.config.layout.classes[usize::from(entry.class)],
                    layout::Class::Overwritten(_)
                )
            {
                max_overwritten_slot = max_overwritten_slot.max(entry.slot);
            }

            scratch.entries.push(TableEntry {
                slot: entry.slot,
                class: entry.class,
                position: entry.position,
                page,
                writable: entry.writable,
            });
        }

        // Demand-map any unmapped step-page chunks required by newly active overwritten request
        // slots BEFORE mutating per-page state or device page tables. Pre-copy only places
        // appended KV blocks (`max_overwritten_slot == 0`), so it never maps step chunks.
        if max_overwritten_slot > 0 {
            self.ensure_step_slots(max_overwritten_slot, stream)?;
        }

        if let Some(stream) = stream {
            // State placements before their clearing fills so `DeviceModel` (`NoUninitRead`)
            // enforces that placed pages in mixed/hybrid arenas are cleared before any forward
            // reads them.
            if trace_places && !scratch.cleared_pages.is_empty() {
                let places: Vec<platform::trace::Range> = scratch
                    .cleared_pages
                    .iter()
                    .map(|page| self.traced_arena(page))
                    .collect();
                platform::trace::try_place_batch(&places)?;
            }

            let mut filled = Event::recording(stream);

            // One fill per range of side-by-side placed blocks, using `Lease<ReadWrite>` if any
            // cleared range falls in hardware-RO `ImmutableArena`.
            if !scratch.cleared_rw.is_empty() {
                byte_runs_into(&mut scratch.cleared_rw, &mut scratch.byte_runs);
                for &(start, end) in &scratch.byte_runs {
                    let range = self.arena.range(start, end - start)?;
                    filled.join(platform::fill_u8(&range, 0, stream)?)?;
                }
            }
            if !scratch.cleared_ro.is_empty() {
                byte_runs_into(&mut scratch.cleared_ro, &mut scratch.byte_runs);
                for &(start, end) in &scratch.byte_runs {
                    let write = self.arena.write_lease_at(start, end - start)?;
                    filled.join(platform::fill_u8(&write, 0, stream)?)?;
                }
            }
            if trace_issues && !scratch.cleared_pages.is_empty() {
                let fills: Vec<platform::trace::IssueOp> = scratch
                    .cleared_pages
                    .iter()
                    .map(|page| platform::trace::IssueOp {
                        range: self.traced_arena(page),
                        write: true,
                        fill: true,
                        moved: false,
                        lease: 0,
                    })
                    .collect();
                platform::trace::try_issue_batch(stream.raw(), &fills)?;
            }

            // One fill per run of consecutive page indices of a class.
            if !scratch.resets.is_empty() {
                index_runs_into(&mut scratch.resets, &mut scratch.index_runs);
                for &(class, first, count) in &scratch.index_runs {
                    let per_page = self.per_page(class)?;
                    filled.join(per_page.reset_run(first, count, stream)?)?;
                }
            }
            if !scratch.raised.is_empty() {
                index_runs_into(&mut scratch.raised, &mut scratch.index_runs);
                for &(class, first, count) in &scratch.index_runs {
                    let per_page = self.per_page(class)?;
                    filled.join(per_page.mark_written(first, count, stream)?)?;
                }
            }
            if !scratch.cleared_rw.is_empty()
                || !scratch.cleared_ro.is_empty()
                || !scratch.resets.is_empty()
                || !scratch.raised.is_empty()
            {
                self.retain_work(filled)?;
            }
        }
        if trace_issues {
            for &entry in &scratch.entries {
                if self.per_page(entry.class).is_ok() {
                    self.trace.record_entry(entry);
                }
            }
        }
        // The memory trace states each entry written, naming the unit its block's pages lie in.
        if let Some(stream) = stream
            && platform::trace::wants("entry")
            && !scratch.entries.is_empty()
        {
            let unit_bytes = self.arena.unit_bytes();
            let entries: Vec<platform::trace::EntryWrite> = scratch
                .entries
                .iter()
                .map(|entry| {
                    let unit = entry
                        .page
                        .map(|page| self.arena.address((page.offset / unit_bytes) * unit_bytes));
                    platform::trace::EntryWrite {
                        entry: (entry.class, entry.slot, entry.position),
                        unit,
                    }
                })
                .collect();
            platform::trace::try_entry_batch(stream.raw(), self.arena.address(0), &entries)?;
        }
        self.tables.apply_entries(&scratch.entries, stream)
    }

    /// Poisons the entire held arena on `stream` with the canonical quiet-NaN word `poison_word`
    /// (`0x7FC0_0000`, never zero-filling the whole arena), zeroes only the explicitly allocated
    /// active byte ranges `active_zero_runs`, and resets every page's per-page state (written
    /// flags cleared, scales one).
    ///
    /// Every unallocated block, bystander guard block, alignment gap, and trailing byte remains
    /// filled with `poison_word` so any out-of-bounds read produces NaN and any out-of-bounds
    /// write is caught by [`Self::read_arena_ranges`].
    ///
    /// # Errors
    ///
    /// An arena that holds no device, an out-of-range active slice, or the driver's refusal.
    pub(crate) fn poison_arena(
        &self,
        stream: &Stream,
        poison_word: u32,
        active_zero_runs: &[(u64, u64)],
    ) -> Result<()> {
        let mut filled = Event::recording(stream);
        if self.arena.is_dual() {
            // In `write_protection = "always"` mode, `[ImmutableArena | GuardPage | MutableArena]`
            // cannot be filled as one contiguous range: `ImmutableArena` is hardware-RO at kernel
            // VA and must be filled through `write_lease_at` (`immut_rw`), while `MutableArena`
            // starts past `GuardPage` at `mut_va_start()`.
            let ro_held = self.arena.immutable_held_bytes();
            let ro_aligned = ro_held & !3_u64;
            if ro_aligned > 0 {
                filled.join(platform::fill_u32(
                    &self.arena.write_lease_at(0, ro_aligned)?,
                    poison_word,
                    stream,
                )?)?;
            }
            let mut_start = self.arena.mut_va_start();
            let rw_held = self.arena.mutable_held_bytes();
            let mut_end = mut_start + rw_held;
            let rw_aligned = rw_held & !3_u64;
            if rw_aligned > 0 {
                filled.join(platform::fill_u32(
                    &self.arena.range(mut_start, rw_aligned)?,
                    poison_word,
                    stream,
                )?)?;
            }
            // Only active batch slots' own allocated blocks are zero-initialized (matching serving
            // `KvStorage::apply` semantics for masked attention tails and initial recurrent
            // states); every bystander guard block and unallocated byte stays poisoned.
            for &(offset, len) in active_zero_runs {
                if len == 0 {
                    continue;
                }
                let end = offset
                    .checked_add(len)
                    .ok_or_else(|| Error::Invalid("active zero range overflows u64".into()))?;
                if end <= ro_held {
                    filled.join(platform::fill_u8(
                        &self.arena.write_lease_at(offset, len)?,
                        0,
                        stream,
                    )?)?;
                } else if offset >= mut_start && end <= mut_end {
                    filled.join(platform::fill_u8(
                        &self.arena.range(offset, len)?,
                        0,
                        stream,
                    )?)?;
                } else {
                    return Err(Error::Invalid(format!(
                        "active zero range [{offset}..{end}) lies outside dual-arena held regions \
                         (immutable [0..{ro_held}), mutable [{mut_start}..{mut_end}))"
                    )));
                }
            }
        } else {
            let bytes = self.arena.held_bytes();
            let aligned_bytes = bytes & !3_u64;
            if aligned_bytes > 0 {
                filled.join(platform::fill_u32(
                    &self.arena.range(0, aligned_bytes)?,
                    poison_word,
                    stream,
                )?)?;
            }
            // Only active batch slots' own allocated blocks are zero-initialized (matching serving
            // `KvStorage::apply` semantics for masked attention tails and initial recurrent
            // states); every bystander guard block and unallocated byte stays poisoned.
            for &(offset, len) in active_zero_runs {
                if len == 0 {
                    continue;
                }
                if offset.saturating_add(len) > bytes {
                    return Err(Error::Invalid(format!(
                        "active zero range [{offset}..{}) exceeds held arena ({bytes} bytes)",
                        offset.saturating_add(len)
                    )));
                }
                filled.join(platform::fill_u8(
                    &self.arena.range(offset, len)?,
                    0,
                    stream,
                )?)?;
            }
        }
        for per_page in &self.per_page {
            filled.join(per_page.reset_all(stream)?)?;
        }
        drop(filled);
        Ok(())
    }

    /// Exact bytes currently held in the device arena region.
    pub(crate) fn arena_held_bytes(&self) -> u64 {
        self.arena.held_bytes()
    }

    /// Reads the exact byte contents of every `(offset, len)` range from the device arena onto
    /// the host behind `stream` (one synchronization for the full batch of ranges).
    ///
    /// # Errors
    ///
    /// A range past the held arena, or the driver's refusal of a copy or synchronize.
    pub(crate) fn read_arena_ranges(
        &self,
        ranges: &[(u64, u64)],
        stream: &Stream,
    ) -> Result<Vec<Vec<u8>>> {
        let held = self.arena.held_bytes();
        let mut buffers = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            if len == 0 {
                buffers.push(Vec::new());
                continue;
            }
            if offset.saturating_add(len) > held {
                return Err(Error::Invalid(format!(
                    "arena read range [{offset}..{}) exceeds held arena ({held} bytes)",
                    offset.saturating_add(len)
                )));
            }
            let mut host = vec![0_u8; len as usize];
            let lease = self.arena.range(offset, len)?;
            platform::copy_to_host(&mut host, &lease, stream)?;
            buffers.push(host);
        }
        stream.synchronize()?;
        Ok(buffers)
    }
}

/// Coalesces `[start, end)` byte ranges in `pages` into sorted, non-overlapping runs inside
/// `runs` (reusing `runs`'s allocation).
pub(super) fn byte_runs_into(pages: &mut [(u64, u64)], runs: &mut Vec<(u64, u64)>) {
    pages.sort_unstable();
    runs.clear();
    for &(start, end) in pages.iter() {
        match runs.last_mut() {
            Some((_, last)) if start <= *last => *last = (*last).max(end),
            _ => runs.push((start, end)),
        }
    }
}

/// Coalesces `(class, index)` pairs in `resets` into deduplicated consecutive runs
/// `(class, first, count)` inside `runs` (reusing `runs`'s allocation).
pub(super) fn index_runs_into(resets: &mut Vec<(u8, usize)>, runs: &mut Vec<(u8, usize, usize)>) {
    resets.sort_unstable();
    resets.dedup();
    runs.clear();
    for &(class, index) in resets.iter() {
        match runs.last_mut() {
            Some((held, first, count)) if *held == class && *first + *count == index => {
                *count += 1;
            }
            _ => runs.push((class, index, 1)),
        }
    }
}
