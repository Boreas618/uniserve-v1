//! KV page-table synchronization, per-page state resets/raises, and arena poison/readback.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use platform::{Background, Event, Lease, ReadWrite, Recording, Stream};
use service::lock;
use storage::runtime::Page;
use tensor::DType;

use super::KvStorage;
use super::arena::InFlightWorkGuard;
use super::layout;
use super::per_page::UNIT_SCALE;
use super::tables::{PageTable, PendingEntry, PreparedTableWrites, TableEntry};
use crate::error::{Error, Result};

/// Cold-path context passed into [`KvStorage::diagnose_numerical_fault`] and
/// [`crate::runner::Runner::diagnose_numerical_fault`] when a completed step observes
/// [`crate::batch::ErrorCode::NumericalFault`].
pub struct NumericalFaultContext<'a> {
    /// Batch identifier of the step that observed the fault.
    pub batch: u64,
    /// Numbered sequence id of the step that observed the fault.
    pub sequence: u64,
    /// Served function name (e.g. `"verify_sampled"`).
    pub function: &'a str,
    /// Unique request slots whose calls failed with `NumericalFault`.
    pub slots: &'a [u32],
    /// Recent `carry_moves` `(sequence, from, to)` carried within the active pipeline window.
    pub recent_moves: &'a [(u64, Page, Page)],
    /// Recent `copy_states` `(sequence, slot, checkpoint_position)` issued within the active
    /// pipeline window.
    pub recent_state_copies: &'a [(u64, u32, u32)],
}

/// Scans `bytes` interpreted as packed little-endian elements of `dtype`, returning
/// `(non_finite_count, first_bad)` where `first_bad` is `(byte_offset, raw_bits)` of the first
/// NaN or Inf element.
pub(crate) fn scan_dtype_non_finite(bytes: &[u8], dtype: DType) -> (usize, Option<(usize, u32)>) {
    let mut count = 0usize;
    let mut first: Option<(usize, u32)> = None;
    match dtype {
        DType::F32 => {
            for (idx, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let bits = u32::from_le_bytes(chunk);
                if !f32::from_bits(bits).is_finite() {
                    count += 1;
                    if first.is_none() {
                        first = Some((idx * 4, bits));
                    }
                }
            }
        }
        DType::BF16 => {
            for (idx, &chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u16::from_le_bytes(chunk);
                // IEEE-style BF16: all-ones 8-bit exponent (`0x7F80`) is Inf or NaN.
                if (bits & 0x7F80) == 0x7F80 {
                    count += 1;
                    if first.is_none() {
                        first = Some((idx * 2, u32::from(bits)));
                    }
                }
            }
        }
        DType::F16 => {
            for (idx, &chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u16::from_le_bytes(chunk);
                // IEEE 754 binary16: all-ones 5-bit exponent (`0x7C00`) is Inf or NaN.
                if (bits & 0x7C00) == 0x7C00 {
                    count += 1;
                    if first.is_none() {
                        first = Some((idx * 2, u32::from(bits)));
                    }
                }
            }
        }
        DType::F8E4M3 => {
            for (idx, &bits) in bytes.iter().enumerate() {
                // OCP FP8 E4M3FN has no Inf; only `0x7F` (+NaN) and `0xFF` (-NaN) are non-finite.
                if (bits & 0x7F) == 0x7F {
                    count += 1;
                    if first.is_none() {
                        first = Some((idx, u32::from(bits)));
                    }
                }
            }
        }
        _ => {}
    }
    (count, first)
}

/// Reusable per-step scratch buffers for [`KvStorage::sync_entries`] so steady-state
/// table/reset synchronization performs zero per-step heap allocations.
#[derive(Default)]
pub(super) struct ApplyScratch {
    entries: Vec<TableEntry>,
    /// Untranslated `(arena, raw_offset)` table entries mirrored into [`super::trace::TraceState`]
    /// when `platform::trace::wants("issue")` is active so `Range::Page` offsets match
    /// `PageTable::pages` and `move_pages`/`copy_states` in dual-arena mode.
    trace_entries: Vec<TableEntry>,
    resets: Vec<(u8, usize)>,
    raised: Vec<(u8, usize)>,
    cleared_rw: Vec<(u64, u64)>,
    cleared_ro: Vec<(u64, u64)>,
    /// Raw `(arena, offset)` pages explicitly cleared by `fill_u8(0)` in mixed/hybrid arenas.
    cleared_pages: Vec<Page>,
    /// Raw `(arena, offset)` pages initialized by segment creation zeroing (`!clears` or
    /// overwritten classes) or external Transfer Server writes (`entry.imported`).
    filled_pages: Vec<Page>,
    byte_runs: Vec<(u64, u64)>,
    index_runs: Vec<(u8, usize, usize)>,
}

impl ApplyScratch {
    /// Clears all scratch vectors while retaining their heap capacities.
    fn clear(&mut self) {
        self.entries.clear();
        self.trace_entries.clear();
        self.resets.clear();
        self.raised.clear();
        self.cleared_rw.clear();
        self.cleared_ro.clear();
        self.cleared_pages.clear();
        self.filled_pages.clear();
        self.byte_runs.clear();
        self.index_runs.clear();
    }
}

/// Pre-validated GPU table synchronization work prepared under `Mutex<KvStorage>` and submitted
/// on `stream` strictly outside `Mutex<KvStorage>`.
///
/// Holding `in_flight_guard` (acquired before releasing `Mutex<KvStorage>`) together with every
/// `Extent`-backed fill [`Lease`] guarantees that concurrent dual-arena retires (`SplitRelease` /
/// `DualPool`) observe and await every out-of-lock fill before unmapping any segment, while CUDA
/// driver backpressure on `cuMemsetD8Async` / `cuMemsetD32Async` / `scatter_u32` never blocks
/// control-plane readers or VMM operations on `Mutex<KvStorage>`.
pub(crate) struct PreparedTableSync {
    cleared_rw: Vec<Lease>,
    cleared_ro: Vec<Lease<ReadWrite>>,
    reset_flags: Vec<Lease>,
    reset_scales: Vec<Lease>,
    raised_flags: Vec<Lease>,
    in_flight_guard: Option<InFlightWorkGuard>,
    pub(super) trace_places: Vec<platform::trace::Range>,
    pub(super) trace_fills: Vec<platform::trace::IssueOp>,
    trace_entries: Option<(u64, Vec<platform::trace::EntryWrite>)>,
    table_writes: Option<PreparedTableWrites>,
}

impl PreparedTableSync {
    /// Submits all prepared fills and device page-table updates on `stream` outside
    /// `Mutex<KvStorage>`.
    pub(crate) fn submit(self, stream: &Stream) -> Result<()> {
        if !self.trace_places.is_empty() {
            platform::trace::try_place_batch(&self.trace_places)?;
        }

        let has_fills = !self.cleared_rw.is_empty()
            || !self.cleared_ro.is_empty()
            || !self.reset_flags.is_empty()
            || !self.reset_scales.is_empty()
            || !self.raised_flags.is_empty();
        if has_fills {
            let mut filled = Event::recording(stream);
            for range in &self.cleared_rw {
                filled.join(platform::fill_u8(range, 0, stream)?)?;
            }
            for write in &self.cleared_ro {
                filled.join(platform::fill_u8(write, 0, stream)?)?;
            }
            if !self.trace_fills.is_empty() {
                platform::trace::try_issue_batch(stream.raw(), &self.trace_fills)?;
            }
            for flags in &self.reset_flags {
                filled.join(platform::fill_u8(flags, 0, stream)?)?;
            }
            for scales in &self.reset_scales {
                filled.join(platform::fill_u32(scales, UNIT_SCALE, stream)?)?;
            }
            for flags in &self.raised_flags {
                filled.join(platform::fill_u8(flags, 1, stream)?)?;
            }
            if let Some(guard) = self.in_flight_guard {
                filled.hold_guard(guard);
            }
            // Drop records the event and hands lease/guard retirement to `cuda-reclaim-pa`,
            // matching `KvStorage::retain_work` without holding `Mutex<KvStorage>`.
            drop(filled.record()?);
        } else if !self.trace_fills.is_empty() {
            platform::trace::try_issue_batch(stream.raw(), &self.trace_fills)?;
        }

        if let Some((base, entries)) = self.trace_entries
            && !entries.is_empty()
        {
            platform::trace::try_entry_batch(stream.raw(), base, &entries)?;
        }

        if let Some(table_writes) = self.table_writes {
            table_writes.submit(stream)?;
        }
        Ok(())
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

    /// Synchronizes all pending entries from `host` into `cache_arc`'s device page tables and
    /// per-page state on `stream`, releasing `Mutex<KvStorage>` strictly before submitting any
    /// CUDA fills (`cuMemsetD8Async` / `cuMemsetD32Async`) or table scatters (`scatter_u32` /
    /// `cuMemcpyAsync`).
    pub(crate) fn sync_tables_locked(
        cache_arc: &Arc<Mutex<Self>>,
        host: &PageTable,
        stream: Option<&Stream>,
    ) -> Result<()> {
        let prepared = {
            let mut cache = lock(cache_arc);
            cache.prepare_sync_entries(host.pending(), stream.is_some())?
        };
        if let Some(stream) = stream {
            prepared.submit(stream)?;
        }
        Ok(())
    }

    /// Synchronizes all pending entries from the worker's host [`PageTable`] into this rank's
    /// device page tables and per-page state on `stream` (`None` for a meta arena), with zero
    /// intermediate `Change` queue allocations and zero hot-path VMM mapping.
    pub fn sync_tables(&mut self, host: &PageTable, stream: Option<&Stream>) -> Result<()> {
        self.sync_entries(host.pending(), stream)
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
        let prepared = self.prepare_sync_entries(entries, stream.is_some())?;
        if let Some(stream) = stream {
            prepared.submit(stream)?;
        }
        Ok(())
    }

    /// Pure-CPU preparation phase of [`Self::sync_entries`] under `Mutex<KvStorage>`: validates
    /// every entry, updates the host table mirror, clones every fill/table `Lease`, and acquires
    /// `InFlightWorkGuard` (when device fills exist) so callers can drop `Mutex<KvStorage>` before
    /// issuing any CUDA driver work via [`PreparedTableSync::submit`].
    pub(crate) fn prepare_sync_entries<'a>(
        &mut self,
        entries: impl IntoIterator<Item = PendingEntry<'a>>,
        has_stream: bool,
    ) -> Result<PreparedTableSync> {
        let (arena_rw, arena_ro) = self.region_ids();
        let mut scratch = std::mem::take(&mut self.apply_scratch);
        scratch.clear();
        let result = self.prepare_sync_entries_with_scratch(
            entries,
            &mut scratch,
            arena_rw,
            arena_ro,
            has_stream,
        );
        scratch.clear();
        self.apply_scratch = scratch;
        result
    }

    fn prepare_sync_entries_with_scratch<'a>(
        &mut self,
        entries: impl IntoIterator<Item = PendingEntry<'a>>,
        scratch: &mut ApplyScratch,
        arena_rw: Option<u32>,
        arena_ro: Option<u32>,
        has_stream: bool,
    ) -> Result<PreparedTableSync> {
        let classes = self.config.layout.classes.len();
        let clears = self.config.layout.clears_placed_pages();
        let trace_issues = platform::trace::wants("issue");
        let trace_places = platform::trace::wants("place");

        // Validate every page against its sub-arena's held extent and translate `page.offset`
        // into arena VA offsets before touching per-page state or device `PageTable` so any
        // refusal leaves state untouched.
        for entry in entries {
            if usize::from(entry.class) >= classes {
                continue;
            }
            let (raw_page, page) = match entry.pages {
                [] => (None, None),
                [single] => {
                    if self.arena.is_dual() && entry.writable && arena_ro == Some(single.arena) {
                        return Err(Error::Invalid(format!(
                            "writable block table entry (slot={}, class={}, position={}) cannot \
                             address read-only ImmutableArena page (arena={}, offset={})",
                            entry.slot, entry.class, entry.position, single.arena, single.offset
                        )));
                    }
                    let translated = self.arena.translate_page(single, arena_rw, arena_ro)?;
                    (
                        Some(*single),
                        Some(Page {
                            arena: single.arena,
                            offset: translated,
                            bytes: single.bytes,
                        }),
                    )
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

            if let (Some(raw_page), Some(page)) = (raw_page, page)
                && (entry.imported || entry.reset)
            {
                match &self.config.layout.classes[usize::from(entry.class)] {
                    layout::Class::Appended(appended) => {
                        if let Some(per_page) =
                            self.per_page.iter().find(|p| p.class == entry.class)
                        {
                            let align = per_page.align;
                            if entry.imported {
                                for layer in 0..appended.layers {
                                    let offset = appended.layer_offset(layer);
                                    scratch.raised.push((
                                        entry.class,
                                        ((page.offset + offset) / align) as usize,
                                    ));
                                }
                                if trace_issues {
                                    scratch.filled_pages.push(raw_page);
                                }
                            }
                            if entry.reset {
                                for layer in 0..appended.layers {
                                    let offset = appended.layer_offset(layer);
                                    scratch.resets.push((
                                        entry.class,
                                        ((page.offset + offset) / align) as usize,
                                    ));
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
                                        scratch.cleared_pages.push(raw_page);
                                    }
                                } else if trace_issues {
                                    // Homogeneous single-dtype arenas zero every segment at
                                    // creation/wake; witness initialization for `DeviceModel`
                                    // without clearing on every placement.
                                    scratch.filled_pages.push(raw_page);
                                }
                            }
                        }
                    }
                    layout::Class::Overwritten(_) => {
                        if trace_issues {
                            scratch.filled_pages.push(raw_page);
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
                // The step-page chunk the slot keeps its spare pages in must be mapped before any
                // per-page state or device page table changes: the worker thread never maps
                // memory, asks for quota, or allocates. Chunks map on their own, so each slot's
                // own chunk is checked (one atomic load). Pre-copy only places appended KV blocks,
                // so it names no such slot.
                self.require_step_slot_mapped(entry.slot)?;
            }

            scratch.entries.push(TableEntry {
                slot: entry.slot,
                class: entry.class,
                position: entry.position,
                page,
                writable: entry.writable,
            });
            if trace_issues {
                scratch.trace_entries.push(TableEntry {
                    slot: entry.slot,
                    class: entry.class,
                    position: entry.position,
                    page: raw_page,
                    writable: entry.writable,
                });
            }
        }

        let mut cleared_rw = Vec::new();
        let mut cleared_ro = Vec::new();
        let mut reset_flags = Vec::new();
        let mut reset_scales = Vec::new();
        let mut raised_flags = Vec::new();
        let places = if trace_places && !scratch.cleared_pages.is_empty() {
            scratch
                .cleared_pages
                .iter()
                .map(|page| self.traced_arena(page))
                .collect()
        } else {
            Vec::new()
        };
        let fills = if trace_issues
            && (!scratch.cleared_pages.is_empty() || !scratch.filled_pages.is_empty())
        {
            scratch
                .cleared_pages
                .iter()
                .chain(&scratch.filled_pages)
                .map(|page| platform::trace::IssueOp {
                    range: self.traced_arena(page),
                    write: true,
                    fill: true,
                    moved: false,
                    lease: 0,
                })
                .collect()
        } else {
            Vec::new()
        };

        if has_stream {
            if !scratch.cleared_rw.is_empty() {
                byte_runs_into(&mut scratch.cleared_rw, &mut scratch.byte_runs);
                cleared_rw.reserve(scratch.byte_runs.len());
                for &(start, end) in &scratch.byte_runs {
                    cleared_rw.push(self.arena.range(start, end - start)?);
                }
            }
            if !scratch.cleared_ro.is_empty() {
                byte_runs_into(&mut scratch.cleared_ro, &mut scratch.byte_runs);
                cleared_ro.reserve(scratch.byte_runs.len());
                for &(start, end) in &scratch.byte_runs {
                    cleared_ro.push(self.arena.write_lease_at(start, end - start)?);
                }
            }

            if !scratch.resets.is_empty() {
                index_runs_into(&mut scratch.resets, &mut scratch.index_runs);
                for &(class, first, count) in &scratch.index_runs {
                    let per_page = self.per_page(class)?;
                    if let Some((flags, scales)) = per_page.reset_leases(first, count)? {
                        reset_flags.push(flags);
                        reset_scales.extend(scales);
                    }
                }
            }
            if !scratch.raised.is_empty() {
                index_runs_into(&mut scratch.raised, &mut scratch.index_runs);
                for &(class, first, count) in &scratch.index_runs {
                    let per_page = self.per_page(class)?;
                    if let Some(flags) = per_page.written_lease(first, count)? {
                        raised_flags.push(flags);
                    }
                }
            }
        }

        // Validate and apply host-mirror table updates BEFORE acquiring `in_flight_guard` or
        // recording trace entries so any table refusal leaves all state untouched.
        let table_writes = self
            .tables
            .prepare_apply_entries(&scratch.entries, has_stream)?;

        if trace_issues {
            for &entry in &scratch.trace_entries {
                if self.per_page(entry.class).is_ok() {
                    self.trace.record_entry(entry);
                }
            }
        }

        let trace_entries =
            if has_stream && platform::trace::wants("entry") && !scratch.entries.is_empty() {
                let entries: Vec<platform::trace::EntryWrite> = scratch
                    .entries
                    .iter()
                    .map(|entry| {
                        let unit = entry.page.map(|page| self.arena.unit_address(page.offset));
                        platform::trace::EntryWrite {
                            entry: (entry.class, entry.slot, entry.position),
                            unit,
                        }
                    })
                    .collect();
                Some((self.arena.address(0), entries))
            } else {
                None
            };

        let has_fills = !cleared_rw.is_empty()
            || !cleared_ro.is_empty()
            || !reset_flags.is_empty()
            || !reset_scales.is_empty()
            || !raised_flags.is_empty();
        // Acquire `InFlightWorkGuard` strictly BEFORE releasing `Mutex<KvStorage>` so any
        // concurrent dual-arena retire observes and awaits these fills before unmapping.
        let in_flight_guard = has_fills.then(|| self.in_flight_work.enter());

        Ok(PreparedTableSync {
            cleared_rw,
            cleared_ro,
            reset_flags,
            reset_scales,
            raised_flags,
            in_flight_guard,
            trace_places: places,
            trace_fills: fills,
            trace_entries,
            table_writes,
        })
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
        background: &Background,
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
            platform::copy_to_host(background, &mut host, &lease, stream)?;
            buffers.push(host);
        }
        stream.synchronize()?;
        Ok(buffers)
    }

    /// Cold-path single-shot forensic snapshot invoked strictly after a step observes
    /// [`crate::batch::ErrorCode::NumericalFault`].
    ///
    /// Logs this rank's arena extent, any recent `carry_moves` / `copy_states` touching the
    /// faulted slots within the active pipeline window, and per-rank device readback finiteness
    /// scans across every faulted slot's overwritten live/checkpoint pages, `StepPages` spare ring
    /// pages, and appended KV blocks so a single repro isolates the exact rank, arena, unit, page,
    /// layer, field, and bit pattern. Zero cost on healthy batches.
    pub fn diagnose_numerical_fault(
        &self,
        background: &Background,
        tables: &PageTable,
        ctx: &NumericalFaultContext<'_>,
        stream: Option<&Stream>,
    ) {
        let (arena_rw, arena_ro) = self.region_ids();
        let unit_bytes = self.config.unit_bytes.max(1);
        let step_va_start = self.arena.step_va_start();
        let step_mapped = self.arena.step_mapped_bytes();
        let step_end = step_va_start.saturating_add(step_mapped);

        tracing::error!(
            device = ?self.arena.device_id(),
            batch = ctx.batch,
            sequence = ctx.sequence,
            function = ctx.function,
            slots = ?ctx.slots,
            ?arena_rw,
            ?arena_ro,
            dual = self.arena.is_dual(),
            ro_held = self.arena.immutable_held_bytes(),
            rw_held = self.arena.mutable_held_bytes(),
            mut_va_start = self.arena.mut_va_start(),
            step_va_start,
            step_mapped,
            unit_bytes = self.config.unit_bytes,
            recent_moves = ctx.recent_moves.len(),
            recent_state_copies = ctx.recent_state_copies.len(),
            "NumericalFault forensic snapshot: rank arena summary"
        );

        let Some(stream) = stream else {
            return;
        };

        struct BadStateField {
            layer: usize,
            field: String,
            dtype: DType,
            field_off: u64,
            count: usize,
            byte_off: usize,
            raw_bits: u32,
        }

        impl std::fmt::Debug for BadStateField {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "layer={} field={} dtype={:?} field_off={} count={} byte_off={} raw=0x{:08x}",
                    self.layer,
                    self.field,
                    self.dtype,
                    self.field_off,
                    self.count,
                    self.byte_off,
                    self.raw_bits
                )
            }
        }

        struct BadSpareField {
            spare: u32,
            field_idx: usize,
            field: String,
            dtype: DType,
            offset: u64,
            count: usize,
            byte_off: usize,
            raw_bits: u32,
        }

        impl std::fmt::Debug for BadSpareField {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "spare={} field_idx={} field={} dtype={:?} offset={} count={} byte_off={} raw=0x{:08x}",
                    self.spare,
                    self.field_idx,
                    self.field,
                    self.dtype,
                    self.offset,
                    self.count,
                    self.byte_off,
                    self.raw_bits
                )
            }
        }

        struct BadKvBlock {
            pos: u32,
            arena: u32,
            offset: u64,
            translated: u64,
            unit_idx: u64,
            writable: bool,
            layer: u32,
            part: String,
            dtype: DType,
            count: usize,
            byte_off: usize,
            raw_bits: u32,
        }

        impl std::fmt::Debug for BadKvBlock {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    "pos={} arena={} offset={} translated={} unit={} writable={} layer={} part={} dtype={:?} count={} byte_off={} raw=0x{:08x}",
                    self.pos,
                    self.arena,
                    self.offset,
                    self.translated,
                    self.unit_idx,
                    self.writable,
                    self.layer,
                    self.part,
                    self.dtype,
                    self.count,
                    self.byte_off,
                    self.raw_bits
                )
            }
        }

        let mut buf: Vec<u8> = Vec::new();
        for (slot_idx, &slot) in ctx.slots.iter().enumerate() {
            let mut slot_places: HashSet<(u32, u64)> = HashSet::new();
            for class in 0..self.config.layout.classes.len() {
                for (_, pages) in tables.entries(slot, class as u8) {
                    for page in pages {
                        slot_places.insert((page.arena, page.offset));
                    }
                }
            }
            let matched_moves: Vec<(u64, u32, u64, u32, u64)> = ctx
                .recent_moves
                .iter()
                .filter(|(_, from, to)| {
                    slot_places.contains(&(from.arena, from.offset))
                        || slot_places.contains(&(to.arena, to.offset))
                })
                .map(|(seq, from, to)| (*seq, from.arena, from.offset, to.arena, to.offset))
                .collect();
            let matched_copies: Vec<(u64, u32)> = ctx
                .recent_state_copies
                .iter()
                .filter(|(_, copy_slot, _)| *copy_slot == slot)
                .map(|(seq, _, pos)| (*seq, *pos))
                .collect();
            if !matched_moves.is_empty() || !matched_copies.is_empty() {
                tracing::error!(
                    device = ?self.arena.device_id(),
                    batch = ctx.batch,
                    slot,
                    ?matched_moves,
                    ?matched_copies,
                    "NumericalFault forensic snapshot: recent moves/state_copies touching slot"
                );
            }

            for (class, overwritten) in self.config.layout.overwritten() {
                let mut live: Option<(u32, Page)> = None;
                let mut latest_ckpt: Option<(u32, Page)> = None;
                for (pos, pages) in tables.entries(slot, class) {
                    let Some(&page) = pages.first() else {
                        continue;
                    };
                    if pos == 0 {
                        live = Some((pos, page));
                    } else if latest_ckpt.is_none_or(|(prev, _)| pos > prev) {
                        latest_ckpt = Some((pos, page));
                    }
                }
                for (role, entry) in [("live", live), ("latest_ckpt", latest_ckpt)] {
                    let Some((pos, page)) = entry else {
                        continue;
                    };
                    let writable = tables.writable(slot, class, pos);
                    let translated = match self.arena.translate_page(&page, arena_rw, arena_ro) {
                        Ok(off) => off,
                        Err(error) => {
                            tracing::error!(
                                device = ?self.arena.device_id(),
                                batch = ctx.batch,
                                slot,
                                class,
                                role,
                                pos,
                                arena = page.arena,
                                offset = page.offset,
                                %error,
                                "NumericalFault forensic snapshot: overwritten page translation failed"
                            );
                            continue;
                        }
                    };
                    let mut total_nf = 0usize;
                    let mut first_bad: Option<BadStateField> = None;
                    let mut read_err: Option<String> = None;
                    for (layer_idx, layer_pages) in overwritten.layers.iter().enumerate() {
                        for (field_idx, state_page) in layer_pages.iter().enumerate() {
                            let Some(field_off) = overwritten.page_offset(layer_idx, field_idx)
                            else {
                                continue;
                            };
                            let Ok(len) = usize::try_from(state_page.bytes) else {
                                continue;
                            };
                            buf.resize(len, 0);
                            let read = self
                                .arena
                                .range(translated + field_off, state_page.bytes)
                                .and_then(|lease| {
                                    Ok(platform::copy_to_host(
                                        background, &mut buf, &lease, stream,
                                    )?)
                                });
                            if let Err(error) = read {
                                read_err = Some(error.to_string());
                                break;
                            }
                            let (nf, bad) = scan_dtype_non_finite(&buf, state_page.field.dtype);
                            total_nf += nf;
                            if first_bad.is_none()
                                && let Some((byte_off, raw_bits)) = bad
                            {
                                first_bad = Some(BadStateField {
                                    layer: layer_idx,
                                    field: state_page.field.name.clone(),
                                    dtype: state_page.field.dtype,
                                    field_off,
                                    count: nf,
                                    byte_off,
                                    raw_bits,
                                });
                            }
                        }
                        if read_err.is_some() {
                            break;
                        }
                    }
                    tracing::error!(
                        device = ?self.arena.device_id(),
                        batch = ctx.batch,
                        slot,
                        class,
                        role,
                        pos,
                        arena = page.arena,
                        offset = page.offset,
                        translated,
                        unit_idx = page.offset / unit_bytes,
                        bytes = page.bytes,
                        writable,
                        non_finite = total_nf,
                        ?first_bad,
                        ?read_err,
                        "NumericalFault forensic snapshot: overwritten state scan"
                    );
                }
            }

            // Scan this slot's `StepPages` spare ring pages (critical for speculative verification
            // where `rotation[slot]` addresses a spare ring page rather than live column 0).
            let spares_per_slot = self.step.spares_per_slot(self.config.slots);
            if spares_per_slot > 0 && !self.config.layout.fields.is_empty() {
                let mut spare_counts = Vec::with_capacity(spares_per_slot as usize);
                let mut first_spare_bad: Option<BadSpareField> = None;
                let mut spare_read_err: Option<String> = None;
                for spare_idx in 0..spares_per_slot {
                    let mut nf_spare = 0usize;
                    for (field_idx, state_page) in self.config.layout.fields.iter().enumerate() {
                        let Some(offset) = self.step.slot_spare_offset(
                            &self.config.layout,
                            slot,
                            self.config.slots,
                            field_idx,
                            spare_idx,
                        ) else {
                            continue;
                        };
                        if offset.saturating_add(state_page.bytes) > step_end {
                            continue;
                        }
                        let Ok(len) = usize::try_from(state_page.bytes) else {
                            continue;
                        };
                        buf.resize(len, 0);
                        let read = self
                            .arena
                            .range(offset, state_page.bytes)
                            .and_then(|lease| {
                                Ok(platform::copy_to_host(
                                    background, &mut buf, &lease, stream,
                                )?)
                            });
                        if let Err(error) = read {
                            spare_read_err = Some(error.to_string());
                            break;
                        }
                        let (nf, bad) = scan_dtype_non_finite(&buf, state_page.field.dtype);
                        nf_spare += nf;
                        if first_spare_bad.is_none()
                            && let Some((byte_off, raw_bits)) = bad
                        {
                            first_spare_bad = Some(BadSpareField {
                                spare: spare_idx,
                                field_idx,
                                field: state_page.field.name.clone(),
                                dtype: state_page.field.dtype,
                                offset,
                                count: nf,
                                byte_off,
                                raw_bits,
                            });
                        }
                    }
                    spare_counts.push(nf_spare);
                    if spare_read_err.is_some() {
                        break;
                    }
                }
                tracing::error!(
                    device = ?self.arena.device_id(),
                    batch = ctx.batch,
                    slot,
                    spares_per_slot,
                    ?spare_counts,
                    ?first_spare_bad,
                    ?spare_read_err,
                    "NumericalFault forensic snapshot: step-page spare ring scan"
                );
            }

            // Scan appended KV blocks: scan every block for the first faulted slot and the tail
            // blocks for remaining faulted slots to bound single-shot fault dump latency.
            for (class, appended) in self.config.layout.appended() {
                let entries: Vec<(u32, Page, bool)> = tables
                    .entries(slot, class)
                    .filter_map(|(pos, pages)| {
                        pages
                            .first()
                            .copied()
                            .map(|page| (pos, page, tables.writable(slot, class, pos)))
                    })
                    .collect();
                let total_blocks = entries.len();
                let ro_blocks = entries
                    .iter()
                    .filter(|(_, p, _)| arena_ro == Some(p.arena))
                    .count();
                let rw_blocks = total_blocks.saturating_sub(ro_blocks);
                let writable_blocks = entries.iter().filter(|(_, _, w)| *w).count();
                let scan_start = if slot_idx == 0 {
                    0
                } else {
                    total_blocks.saturating_sub(1)
                };

                let mut scanned_blocks = 0usize;
                let mut bad_blocks = 0usize;
                let mut total_nf = 0usize;
                let mut first_bad: Option<BadKvBlock> = None;
                let mut read_err: Option<String> = None;

                for &(pos, page, writable) in &entries[scan_start..] {
                    let translated = match self.arena.translate_page(&page, arena_rw, arena_ro) {
                        Ok(off) => off,
                        Err(error) => {
                            read_err = Some(format!("pos {pos}: {error}"));
                            break;
                        }
                    };
                    let Ok(len) = usize::try_from(page.bytes) else {
                        continue;
                    };
                    buf.resize(len, 0);
                    let read = self.arena.range(translated, page.bytes).and_then(|lease| {
                        Ok(platform::copy_to_host(
                            background, &mut buf, &lease, stream,
                        )?)
                    });
                    if let Err(error) = read {
                        read_err = Some(format!("pos {pos}: {error}"));
                        break;
                    }
                    scanned_blocks += 1;
                    let mut block_nf = 0usize;
                    for layer in 0..appended.layers {
                        let layer_off = appended.layer_offset(layer) as usize;
                        for part in &appended.parts {
                            let start = layer_off.saturating_add(part.offset as usize);
                            let end = start.saturating_add(part.bytes as usize);
                            let Some(slice) = buf.get(start..end) else {
                                continue;
                            };
                            let (nf, bad) = scan_dtype_non_finite(slice, part.dtype);
                            block_nf += nf;
                            if first_bad.is_none()
                                && let Some((byte_off, raw_bits)) = bad
                            {
                                first_bad = Some(BadKvBlock {
                                    pos,
                                    arena: page.arena,
                                    offset: page.offset,
                                    translated,
                                    unit_idx: page.offset / unit_bytes,
                                    writable,
                                    layer,
                                    part: part.name.clone(),
                                    dtype: part.dtype,
                                    count: nf,
                                    byte_off,
                                    raw_bits,
                                });
                            }
                        }
                    }
                    if block_nf > 0 {
                        bad_blocks += 1;
                        total_nf += block_nf;
                    }
                }

                tracing::error!(
                    device = ?self.arena.device_id(),
                    batch = ctx.batch,
                    slot,
                    class,
                    total_blocks,
                    ro_blocks,
                    rw_blocks,
                    writable_blocks,
                    scanned_blocks,
                    bad_blocks,
                    non_finite = total_nf,
                    ?first_bad,
                    ?read_err,
                    "NumericalFault forensic snapshot: appended KV scan"
                );
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_dtype_non_finite_detects_exact_bit_patterns() {
        // F32: finite, -0.0, subnormal, +Inf, qNaN.
        let mut f32_bytes = Vec::new();
        for bits in [
            0.0_f32.to_bits(),
            (-0.0_f32).to_bits(),
            1u32,            // subnormal
            0x7F80_0000_u32, // +Inf
            0x7FC0_0001_u32, // qNaN
            1.5_f32.to_bits(),
        ] {
            f32_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        assert_eq!(
            scan_dtype_non_finite(&f32_bytes, DType::F32),
            (2, Some((12, 0x7F80_0000)))
        );

        // BF16: finite (0x3F80), max finite (0x7F7F), -Inf (0xFF80), +NaN (0x7FC0).
        let mut bf16_bytes = Vec::new();
        for bits in [0x3F80_u16, 0x7F7F_u16, 0xFF80_u16, 0x7FC0_u16] {
            bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        assert_eq!(
            scan_dtype_non_finite(&bf16_bytes, DType::BF16),
            (2, Some((4, 0xFF80)))
        );

        // F16: finite (0x3C00), max finite (0x7BFF), +Inf (0x7C00), -NaN (0xFE00).
        let mut f16_bytes = Vec::new();
        for bits in [0x3C00_u16, 0x7BFF_u16, 0x7C00_u16, 0xFE00_u16] {
            f16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        assert_eq!(
            scan_dtype_non_finite(&f16_bytes, DType::F16),
            (2, Some((4, 0x7C00)))
        );

        // OCP FP8 E4M3FN: finite max (0x7E), -finite max (0xFE), +NaN (0x7F), -NaN (0xFF).
        let fp8_bytes = [0x00_u8, 0x7E, 0xFE, 0x7F, 0xFF];
        assert_eq!(
            scan_dtype_non_finite(&fp8_bytes, DType::F8E4M3),
            (2, Some((3, 0x7F)))
        );

        // All-finite input reports zero non-finite elements.
        let finite = [0x00_u8, 0x3F, 0x80, 0x3F];
        assert_eq!(scan_dtype_non_finite(&finite, DType::BF16), (0, None));
    }
}
