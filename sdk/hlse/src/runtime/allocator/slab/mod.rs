//! Slabs: an allocator that cuts each arena into cells and gives each run of cells pages of one
//! size (Bonwick's slab allocator, 1994).
//!
//! An arena's cell is the fewest slab quanta side by side, from those its largest page's slot
//! needs, whose bytes every page slot of the arena ([`Arena::pages`]) divides to within 1/64,
//! with the base slab quantum bounded by the largest declared aligned slot size and aligned to
//! every declared page alignment (so coarse physical VMM granularities never inflate logical
//! cells). A run of every size the arena states is one cell, so no size wastes more than 1/64 of
//! its run, and a cell the pages of any size left is a place for a run of every size: room for
//! one size never waits on runs of another size whose spans cross its window. A size the base did
//! not state takes the fewest cells it divides to within 1/64. An arena whose pages the base does
//! not state has cells of one [`Arena::granularity`] slab. The bytes past the arena's last whole
//! cell take no page.
//!
//! A page takes a slot of a run that holds pages of its size, the fullest open run first, so
//! partly used runs fill before free cells are taken. A slot is the page's bytes rounded up to its
//! alignment and a run starts at a cell, so every slot starts at a multiple of an alignment that
//! divides the arena's cell bytes: every declared page's alignment, as the engine states its
//! pages' alignments. A page whose alignment does not divide the cell takes no slot (`allocate`
//! leaves it unplaced, `room` counts none for it and `migrate` empties no cell for it), so no
//! offset the allocator answers misses its page's alignment. A run's pages all have the same
//! bytes, so a page the allocator moves is named by the bytes the base holds it with, which the
//! base requires of a move; a run whose last page leaves is free again for pages of any size.
//!
//! When pages find no room, the windows of cells side by side that hold the fewest live bytes
//! give their pages to free slots of their sizes elsewhere, which leaves a free window. Ahead of
//! that, [`Allocator::room`] answers for each size the pages it places now and those it places
//! once the cells it can empty are empty (a compaction): one-cell runs of other sizes whose live
//! pages all find vacant slots of their size in other runs, the runs of the fewest live pages
//! first. The sizes whose room now falls short of that are recorded, and the next `migrate` with
//! nothing unplaced empties cells for them within the caller's copy budget. A run being
//! emptied is closed: no page takes its vacant slots, and its cell counts as room of every
//! one-cell size until its last page left, when the cell is free; a move the base did not carry
//! out (its destination returned while its source stays) opens the run again once no other move
//! of it is in flight. A run that moves in flight arrive in is no window's or compaction's to
//! empty until they ended, so no page is the source of one move while it is the destination of
//! another.
//!
//! The base refuses to move a page whose block another engine's tables name as well (every page
//! live when the arena's lease passed to this engine, a page another session pins, a page a step
//! of an engine without the lease placed), and states those pages fixed before any call that
//! follows ([`Allocator::fix`]). A run that holds a fixed page is no window's or compaction's to
//! empty, and `room` counts for a compaction only the runs that hold none, so no move the
//! allocator chooses is refused and no room it counts waits on one. A page is fixed until the
//! base releases it or gives it up, and a run counts its fixed pages, so a run whose last fixed
//! page left is a compaction's again.
//!
//! Each arena of the host (a GPU's, the host's) has cells of its own. An optional page that
//! copies bytes held elsewhere (a host copy of a device page, a prefetch) is always kept; one a
//! step computes (a recurrent state's copy) is kept every `interval` positions and at the
//! position a request ends at, as SGLang's `--mamba-track-interval` keeps them.
//!
//! An arena's bytes may end before pages the base holds past them: the base lowered its quota
//! and waits for those pages to leave (a bound). The cells past the end take no new page, and a
//! run there takes none in its vacant slots; each is given up once its last page left.
//!
//! The first time it names an arena, the allocator reads the pages the base already holds there
//! ([`hlse::allocator::held`]): a page that lies where a run of its size would hold it joins that run,
//! and any other page keeps every cell it overlaps out of use until it leaves. It records each
//! page as the base delivers it, so learning an arena another epoch filled costs each batch of
//! pages the base delivers its own share of the call's budget, never the whole arena's at once.
//!
//! # Work per call
//!
//! The choices are those of a scan of every cell for every page, made from indexes instead, so a
//! call's work grows with the pages it names and not with the arena's cells, within the fuel a
//! schedule's call is given for the largest admissions of a full arena (the call that first names
//! an arena also records the pages the base holds there, within the budget each batch of them
//! re-arms):
//!
//! - for each size, a tree of maxima over the cells whose root is the fullest open run with a
//!   vacant slot, ties to the highest first cell (the run the scan keeps last), and the vacant
//!   slots of all its open runs;
//! - a bitset of the free cells and their count, searched a word at a time for the lowest free
//!   window, and the fewest cells side by side a search found no window of, so pages of a size
//!   that finds no room walk the bitset once until a cell is freed, not once each;
//! - while a migration ranks the windows it may empty, a heap of them by their live bytes, from
//!   which it takes only the windows ranked before the one it empties. A window whose runs are
//!   each one cell is judged before any page moves, by counting the vacant slots of each size and
//!   the free cells outside it, which tells exactly whether its trial would fail; when no such
//!   window can fit, the migration knows it without judging any. Any other window's trial whose
//!   pages do not all find a slot is undone from a record of what it changed.
//!
//! The indexes cover the arena's cells, so they are built when a call first names an arena,
//! extended when its bytes change, and rebuilt whole when the arena grows past a power of two of
//! cells (a size's tree of maxima doubles); a migration ranks the windows of the arena's cells,
//! and `room` counts the cells a compaction can empty by one pass over the runs: work that grows
//! with the arena, which the base gives a call fuel for by the arena's granules
//! ([`Arena::granularity`], one per slab, so at least one per cell). The base gives that fuel
//! to the first call that names an arena at its bytes, so each call brings the index of every
//! arena it names up to date before anything else, whether or not it then places there. Through
//! the built-in packages' module a call that rebuilds them over 16,385 cells of three page sizes
//! takes about 7.1 million instructions, some 430 a cell, far within a granule's share of a
//! call's fuel.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use hlse::allocator::{Allocator, Arena, Demand, Fit, Location, Move, Page, Room, Vacancy};
use hlse::request::RequestId;

pub mod index;
mod migrate;

use index::{
    Cell, Change, Class, Open, Promised, Run, Trial, Windows, bits_in, cell_of, span_of, starts_of,
};

use super::arena::{ArenaState, ArenaTable, aligned_size};

/// Normalizes half-open byte intervals `[start, end)`: drops empty intervals (`start >= end`),
/// sorts ascending, and merges overlapping or adjacent intervals.
pub fn normalize_fenced(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = ranges
        .iter()
        .copied()
        .filter(|&(start, end)| start < end)
        .collect();
    out.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(out.len());
    for (start, end) in out {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// Whether the byte span `[offset, offset + bytes)` overlaps any half-open interval in `fenced`.
pub fn overlaps_fenced(offset: u64, bytes: u64, fenced: &[(u64, u64)]) -> bool {
    if bytes == 0 || fenced.is_empty() {
        return false;
    }
    let end = offset.saturating_add(bytes);
    fenced
        .iter()
        .any(|&(f_start, f_end)| offset < f_end && end > f_start)
}

/// Converts normalized byte intervals `[start, end)` into merged half-open cell ranges for `unit`.
fn fenced_cell_ranges(fenced: &[(u64, u64)], unit: u64) -> Vec<Range<usize>> {
    if fenced.is_empty() || unit == 0 {
        return Vec::new();
    }
    let mut ranges: Vec<Range<usize>> = Vec::with_capacity(fenced.len());
    for &(start, end) in fenced {
        if start >= end {
            continue;
        }
        let c_start = usize::try_from(start / unit).unwrap_or(usize::MAX);
        let c_end = usize::try_from(end.div_ceil(unit)).unwrap_or(usize::MAX);
        if c_start >= c_end {
            continue;
        }
        if let Some(last) = ranges.last_mut()
            && c_start <= last.end
        {
            last.end = last.end.max(c_end);
        } else {
            ranges.push(c_start..c_end);
        }
    }
    ranges
}

/// Counts non-overlapping `span`-cell windows across `[0, total_cells)` that avoid `fenced_cells`.
fn unfenced_windows(total_cells: u64, span: u64, fenced_cells: &[Range<usize>]) -> u64 {
    if span == 0 || total_cells < span {
        return 0;
    }
    let mut cursor = 0u64;
    let mut windows = 0u64;
    for range in fenced_cells {
        let f_start = (range.start as u64).min(total_cells);
        let f_end = (range.end as u64).min(total_cells);
        if f_start > cursor {
            windows = windows.saturating_add((f_start - cursor) / span);
        }
        cursor = cursor.max(f_end);
        if cursor >= total_cells {
            break;
        }
    }
    if total_cells > cursor {
        windows = windows.saturating_add((total_cells - cursor) / span);
    }
    windows
}

/// One arena as the allocator records it.
#[derive(Debug)]
struct Mirror {
    /// The arena's number, which every page this mirror records lies in.
    arena: u32,
    /// The arena's cells, and past `end` the cells of the runs and held pages that still lie
    /// there; the last is never a free cell past `end`.
    cells: Vec<Cell>,
    /// The cells the arena's bytes hold: no page is placed past them.
    end: usize,
    /// Exact byte bound currently stated by the host for this arena (`end == (limit_bytes / unit)`),
    /// used by tail evacuation to move only pages with `page.end() > limit_bytes` below `end`.
    limit_bytes: u64,
    /// Bit `index % 64` of word `index / 64` is set while cell `index` is free and before `end`.
    free: Vec<u64>,
    /// The free cells before `end`.
    unused: usize,
    /// The fewest cells side by side that no window of free cells before `end` is known to hold,
    /// or `usize::MAX` while none is known: a search that walked the whole bitset and found no
    /// window of `span` free cells records `span` here, and every later search for `span` or
    /// more answers at once. Taking cells only narrows the windows, so the fact stands until a
    /// cell becomes free ([`Self::set_free`]), which forgets it.
    short: usize,
    /// The runs of each slot size the arena has held, in the order the sizes came: an arena
    /// holds pages of a few sizes, which a search of this list finds sooner than a map would.
    classes: Vec<Class>,
    /// The pages the base held when the allocator named the arena that no run holds, by their
    /// first byte, with their bytes.
    pinned: BTreeMap<u64, u64>,
    /// Offsets of `pinned` pages explicitly marked fixed via `fix()`.
    fixed_pinned: BTreeSet<u64>,
    /// Total live page bytes currently held in this arena (runs + `pinned`), maintained in O(1).
    held_bytes: u64,
    /// The bytes of a cell ([`cell_of`]), fixed once the arena has a descriptor or non-zero size.
    unit: u64,
    /// Whether `unit` has been settled from a host descriptor (`granularity > 0` or declared
    /// `pages`) or non-zero capacity/held pages, distinguishing an explicit `granularity == 1`
    /// from an empty zero-capacity placeholder awaiting its first real descriptor.
    unit_settled: bool,
    /// The cells of the closed runs ([`Run::closing`]), free once their moves ended.
    closing: usize,
    /// Normalized half-open byte intervals `[start, end)` where no new page may be placed
    /// (hole fences).
    fenced_bytes: Vec<(u64, u64)>,
    /// Cell ranges overlapping [`Self::fenced_bytes`]: free cells and runs overlapping these
    /// ranges are excluded from `free`/`unused`/`open`/`vacant`/`movable`/`closing`.
    fenced_cells: Vec<Range<usize>>,
    /// In-flight move endpoints whose page is held in [`Self::pinned`] rather than a [`Run`]:
    /// `offset -> (partner_offset, is_source)`. Empty in steady state.
    pinned_moves: BTreeMap<u64, (u64, bool)>,
}

impl Mirror {
    /// An arena of `bytes` bytes in which the base holds `held`, which come by offset
    /// ([`hlse::allocator::held`]) and are recorded as they come.
    /// Its cells are `unit` bytes ([`cell_of`]), and `pages` lists the `(bytes, align)` pairs the
    /// base declared for the arena ([`Arena::pages`]) so held pages rebuild runs at their exact
    /// aligned slot sizes.
    fn new(
        arena: u32,
        bytes: u64,
        unit: u64,
        unit_settled: bool,
        pages: &[(u64, u64)],
        held: impl IntoIterator<Item = Page>,
    ) -> Self {
        let count = usize::try_from(bytes / unit).unwrap_or(usize::MAX);
        let mut free = vec![0; count.div_ceil(64)];
        for (word, bits) in free.iter_mut().enumerate() {
            *bits = bits_in(word, &(0..count));
        }

        let mut mirror = Self {
            arena,
            cells: vec![Cell::Free; count],
            end: count,
            limit_bytes: bytes,
            free,
            unused: count,
            short: usize::MAX,
            classes: Vec::new(),
            pinned: BTreeMap::new(),
            fixed_pinned: BTreeSet::new(),
            held_bytes: 0,
            unit,
            unit_settled,
            closing: 0,
            fenced_bytes: Vec::new(),
            fenced_cells: Vec::new(),
            pinned_moves: BTreeMap::new(),
        };
        for page in held {
            mirror.adopt(page, pages);
        }
        if !mirror.pinned.is_empty() || !mirror.classes.is_empty() {
            mirror.unit_settled = true;
        }

        mirror
    }

    /// Whether cell `index` overlaps any active hole fence.
    pub(super) fn is_fenced_cell(&self, index: usize) -> bool {
        self.fenced_cells
            .iter()
            .any(|range| index >= range.start && index < range.end)
    }

    /// Whether the cell span `[head, head + span)` overlaps any active hole fence.
    pub(super) fn overlaps_fence(&self, head: usize, span: usize) -> bool {
        let end = head.saturating_add(span);
        self.fenced_cells
            .iter()
            .any(|range| head < range.end && end > range.start)
    }

    /// Whether the cell span `[head, head + span)` lies strictly inside `[0, self.end)` and
    /// overlaps no active hole fence.
    pub(super) fn cell_inside(&self, head: usize, span: usize) -> bool {
        head + span <= self.end && !self.overlaps_fence(head, span)
    }

    /// Updates the arena's hole fences (`[start, end)` byte intervals where no new page may be
    /// placed), updating free-cell bitsets and open/closing run accounting in place.
    fn set_fenced(&mut self, fenced: &[(u64, u64)]) {
        let normalized = normalize_fenced(fenced);
        if normalized == self.fenced_bytes {
            return;
        }
        let new_cells = fenced_cell_ranges(&normalized, self.unit);
        let old_cells = std::mem::replace(&mut self.fenced_cells, new_cells);
        self.fenced_bytes = normalized;

        let was_fenced = |head: usize, span: usize| {
            let end = head.saturating_add(span);
            old_cells
                .iter()
                .any(|range| head < range.end && end > range.start)
        };

        for index in 0..self.end.min(self.cells.len()) {
            if matches!(self.cells[index], Cell::Free) {
                self.set_free(index, true);
            }
        }
        for head in 0..self.cells.len() {
            let Some((span, closing, closing_counted)) = (match &self.cells[head] {
                Cell::Head(run) => Some((run.span, run.closing, run.closing_counted)),
                _ => None,
            }) else {
                continue;
            };
            let was = head + span <= self.end && !was_fenced(head, span);
            let now = self.cell_inside(head, span);
            if closing == 0 {
                if now != was {
                    self.count(head, now);
                }
            } else if now != closing_counted {
                if now {
                    self.closing += span;
                } else {
                    self.closing -= span;
                }
                if let Cell::Head(run) = &mut self.cells[head] {
                    run.closing_counted = now;
                }
            }
        }
    }

    /// The arena now holds `bytes`: a grown arena's new cells join it free, and a shrunk one
    /// gives back its free cells past the new end. A shrink below pages the base still holds
    /// (a bound) keeps the runs and held pages past the end, which take no new page and are given
    /// up as their last page leaves ([`Self::trim`]).
    fn resize(&mut self, bytes: u64) {
        let count = usize::try_from(bytes / self.unit).unwrap_or(usize::MAX);
        let before = self.end;
        self.end = count;
        self.limit_bytes = bytes;
        if count > self.cells.len() {
            self.cover(count);
        }

        // The free cells between the two ends join the free ones before the end, or leave them;
        // and a run the end now cuts, or no longer cuts, leaves its class's open runs, or joins
        // them.
        let lo = before.min(count);
        let hi = before.max(count).min(self.cells.len());
        for index in lo..hi {
            if matches!(self.cells[index], Cell::Free) {
                self.set_free(index, index < count);
            }
        }
        // Only a run whose tail crosses `(lo, hi]` can change `head + span <= count` vs
        // `head + span <= before`, so `head` must lie in `[lo - max_span, hi)`. Skip 64-cell
        // all-free words in `self.free` in O(1).
        let max_span = self
            .classes
            .iter()
            .map(|class| span_of(class.size, self.unit))
            .max()
            .unwrap_or(1);
        let scan_start = lo.saturating_sub(max_span);
        let scan_end = hi;
        if scan_start < scan_end {
            let first_word = scan_start / 64;
            let last_word = (scan_end - 1) / 64;
            for word_idx in first_word..=last_word {
                let word_base = word_idx * 64;
                let mut mask = !self.free[word_idx];
                if word_idx == first_word {
                    mask &= u64::MAX << (scan_start - word_base);
                }
                if word_idx == last_word {
                    let rem = scan_end - word_base;
                    if rem < 64 {
                        mask &= (1u64 << rem) - 1;
                    }
                }
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let head = word_base + bit;
                    let Some((span, closing, closing_counted)) = (match &self.cells[head] {
                        Cell::Head(run) => Some((run.span, run.closing, run.closing_counted)),
                        _ => None,
                    }) else {
                        continue;
                    };
                    let unfenced = !self.overlaps_fence(head, span);
                    let (inside, was) = (
                        head + span <= count && unfenced,
                        head + span <= before && unfenced,
                    );
                    if closing == 0 {
                        if inside != was {
                            self.count(head, inside);
                        }
                    } else if inside != closing_counted {
                        if inside {
                            self.closing += span;
                        } else {
                            self.closing -= span;
                        }
                        if let Cell::Head(run) = &mut self.cells[head] {
                            run.closing_counted = inside;
                        }
                    }
                }
            }
        }
        self.trim();
    }

    /// Extends the cells to `count`, the new ones free: the arena grew, or a page the base holds
    /// past its end needs cells to be recorded in.
    fn cover(&mut self, count: usize) {
        let before = self.cells.len();
        self.cells.resize(count, Cell::Free);
        self.free.resize(count.div_ceil(64), 0);
        for index in before..count {
            self.set_free(index, true);
        }

        // Each size's tree of open runs covers the new cells, where its runs may start.
        for class in &mut self.classes {
            if class.open.leaves < count {
                class.open = class.open.grown(count);
            }
        }
    }

    /// Gives up the free cells past the end at the top of the cells.
    fn trim(&mut self) {
        while self.cells.len() > self.end && matches!(self.cells.last(), Some(Cell::Free)) {
            self.cells.pop();
        }
        self.free.truncate(self.cells.len().div_ceil(64));
    }

    /// Marks cell `index` free or not; a cell past the end or inside a hole fence is never free,
    /// so no run starts there.
    fn set_free(&mut self, index: usize, free: bool) {
        let free = free && index < self.end && !self.is_fenced_cell(index);
        let bit = 1u64 << (index % 64);
        let word = &mut self.free[index / 64];
        if (*word & bit != 0) == free {
            return;
        }
        if free {
            *word |= bit;
            self.unused += 1;
            // A cell freed may join others into a window the last failed search did not find.
            self.short = usize::MAX;
        } else {
            *word &= !bit;
            self.unused -= 1;
        }
    }

    fn run_at(&self, head: usize) -> &Run {
        match &self.cells[head] {
            Cell::Head(run) => run,
            _ => unreachable!("a run starts at its head"),
        }
    }

    /// The live bytes of cell `index`'s run, counted at its head.
    fn live(&self, index: usize) -> u64 {
        match &self.cells[index] {
            Cell::Head(run) => run.size * u64::from(run.live),
            Cell::Free | Cell::Tail { .. } | Cell::Held { .. } => 0,
        }
    }

    /// Physical slab bytes occupied by carved runs and pinned pages in this arena.
    ///
    /// Unlike `held_bytes` (the sum of logical page byte sizes), this counts every whole
    /// `self.unit` cell that is not `Cell::Free` — including cells carved for small page classes
    /// whose vacant slots cannot serve a larger page class until the run empties. O(1) when
    /// unbounded (`cells.len() == end`).
    fn occupied_bytes(&self) -> u64 {
        if self.unit == 0 {
            return self.held_bytes;
        }
        let in_end = self.end.saturating_sub(self.unused);
        let past_end = self.cells.get(self.end..).map_or(0, |tail| {
            tail.iter()
                .filter(|cell| !matches!(cell, Cell::Free))
                .count()
        });
        let occupied = in_end.saturating_add(past_end) as u64;
        occupied.saturating_mul(self.unit).max(self.held_bytes)
    }

    /// The run cell `index` belongs to, by its head and span; `None` for a cell of no run.
    fn run(&self, index: usize) -> Option<Range<usize>> {
        let head = match self.cells.get(index)? {
            Cell::Free | Cell::Held { .. } => return None,
            Cell::Head(_) => index,
            Cell::Tail { head } => *head,
        };

        Some(head..head + self.run_at(head).span)
    }

    /// The class of `size`-byte slots holding pages of `bytes`, if the arena has held a run of
    /// it.
    fn class_of(&self, size: u64, bytes: u64) -> Option<&Class> {
        self.classes
            .iter()
            .find(|class| class.size == size && class.bytes == bytes)
    }

    /// The room of `size`-byte slots holding `bytes`, each count at most `enough`: the pages
    /// [`Self::slot`] places now ([`Self::placeable`]), and those it places once the moves a
    /// compaction chooses, and those in flight, ended. A size of one-cell runs gains a run's
    /// slots for every cell the closed runs hold and for every run of another size a compaction
    /// can empty ([`Class::compactable`]), which [`Self::compact`] empties in the same terms. A
    /// size of wider runs is given no compaction: its `after_moves` is its `now`.
    fn room(&self, size: u64, bytes: u64, enough: u64) -> Fit {
        let now = self.placeable(size, bytes, enough);
        if now >= enough || span_of(size, self.unit) != 1 {
            return Fit {
                now,
                after_moves: now,
            };
        }

        let slots = self.unit / size;
        let others: u64 = self
            .classes
            .iter()
            .filter(|class| (class.size, class.bytes) != (size, bytes))
            .map(Class::compactable)
            .sum();
        let cells = others.saturating_add(self.closing as u64);
        Fit {
            now,
            after_moves: now.saturating_add(cells.saturating_mul(slots)).min(enough),
        }
    }

    /// The room of `size`-byte slots holding `bytes` beside the places the sizes answered before
    /// it in the same call counted (`promised`), which it extends by its own: its vacant slots
    /// first, then runs over free cells, then (for a size of one-cell runs) the cells of closed
    /// runs and the runs of other sizes a compaction can empty, each emptied run taking a run's
    /// worth of its size's vacant slots. Never more than [`Self::room`] answers for the size
    /// alone. Also returns the cells a compaction must empty for the size, beyond closed runs.
    fn room_beside(
        &self,
        size: u64,
        bytes: u64,
        enough: u64,
        promised: &mut Promised,
    ) -> (Fit, u64) {
        let alone = self.room(size, bytes, enough);
        let span = span_of(size, self.unit).max(1) as u64;
        let slots = (span * self.unit / size).max(1);

        let vacant = self
            .class_of(size, bytes)
            .map_or(0, |class| class.vacant)
            .saturating_sub(promised.vacant(size, bytes));
        let from_vacant = vacant.min(enough).min(alone.now);
        let free = (self.unused as u64).saturating_sub(promised.free);
        let runs = (enough - from_vacant).div_ceil(slots).min(free / span);
        let now = from_vacant
            .saturating_add(runs.saturating_mul(slots))
            .min(alone.now);
        promised.take_vacant(size, bytes, from_vacant);
        promised.free = promised.free.saturating_add(runs * span);
        if span != 1 || now >= enough {
            return (
                Fit {
                    now,
                    after_moves: now,
                },
                0,
            );
        }

        // Cells a compaction makes: those of closed runs, then runs of other one-cell sizes that
        // hold no fixed page, whose live pages the vacant slots of their size no answer counted
        // yet take.
        let mut lacking = (enough - now).div_ceil(slots);
        let closing = (self.closing as u64)
            .saturating_sub(promised.closing)
            .min(lacking);
        promised.closing += closing;
        lacking -= closing;
        let mut compacted = 0;
        for class in &self.classes {
            if lacking == 0 {
                break;
            }
            if (class.size, class.bytes) == (size, bytes) || class.span != 1 {
                continue;
            }
            let run = u64::from(class.slots.max(1));
            let left = class
                .vacant
                .saturating_sub(promised.vacant(class.size, class.bytes));
            let movable = class
                .movable
                .saturating_sub(promised.emptied(class.size, class.bytes));
            let cells = (left / run).min(movable).min(lacking);
            promised.take_vacant(class.size, class.bytes, cells * run);
            promised.take_emptied(class.size, class.bytes, cells);
            compacted += cells;
            lacking -= cells;
        }
        let after_moves = now
            .saturating_add((closing + compacted).saturating_mul(slots))
            .min(alone.after_moves);

        (Fit { now, after_moves }, compacted)
    }

    /// The pages of `size`-byte slots holding `bytes` that [`Self::slot`] would place now, at
    /// most `enough`: the vacant slots of the size's open runs, and a run's slots for every
    /// window of its span that the free cells side by side hold apart from one another. One walk
    /// of the free bitset, a word at a time where a word is all free or all taken, which stops
    /// once `enough` is counted.
    fn placeable(&self, size: u64, bytes: u64, enough: u64) -> u64 {
        let mut room = self.class_of(size, bytes).map_or(0, |class| class.vacant);
        let span = span_of(size, self.unit);
        if room >= enough || span == 0 || span >= self.short {
            return room.min(enough);
        }
        let slots = span as u64 * self.unit / size;

        // `carried`: the free cells side by side that end where the walk is; each run of them
        // holds `carried / span` windows that do not overlap.
        let mut carried = 0usize;
        for &word in &self.free {
            match word {
                u64::MAX => carried += 64,
                0 => {
                    room += (carried / span) as u64 * slots;
                    carried = 0;
                }
                _ => {
                    for bit in 0..64 {
                        if word >> bit & 1 == 1 {
                            carried += 1;
                        } else {
                            room += (carried / span) as u64 * slots;
                            carried = 0;
                        }
                    }
                }
            }
            if room >= enough {
                return enough;
            }
        }
        room += (carried / span) as u64 * slots;

        room.min(enough)
    }

    /// Makes a run of `size`-byte slots holding pages of `bytes` over the free cells
    /// `head..head + span`.
    fn make(&mut self, head: usize, size: u64, bytes: u64, span: usize) {
        let class = self
            .classes
            .iter()
            .position(|class| class.size == size && class.bytes == bytes);
        let class = match class {
            Some(class) => class,
            None => {
                self.classes.push(Class {
                    size,
                    bytes,
                    span,
                    slots: (span as u64 * self.unit / size) as u32,
                    open: Open::new(self.cells.len()),
                    vacant: 0,
                    movable: 0,
                    live_pages: 0,
                });
                self.classes.len() - 1
            }
        };
        let run = Run::new(size, bytes, span, class, self.unit);
        if self.cell_inside(head, span) {
            self.classes[class].vacant += u64::from(run.slots);
            self.classes[class].movable += 1;
        }
        self.cells[head] = Cell::Head(run);
        self.set_free(head, false);
        for index in head + 1..head + span {
            self.cells[index] = Cell::Tail { head };
            self.set_free(index, false);
        }
    }

    /// Frees the cells of the run at `head`, whose slots hold no page and which no move closes.
    fn unmake(&mut self, head: usize) {
        let run = self.run_at(head);
        debug_assert_eq!(
            run.closing, 0,
            "a closed run holds the sources of its moves"
        );
        let (span, class, live, bytes, vacant, movable) = (
            run.span,
            run.class,
            run.live,
            run.bytes,
            run.slots - run.live,
            run.fixed == 0,
        );
        if live > 0 {
            self.held_bytes = self
                .held_bytes
                .saturating_sub(u64::from(live).saturating_mul(bytes));
            self.classes[class].live_pages = self.classes[class]
                .live_pages
                .saturating_sub(u64::from(live));
        }
        if self.counted(head) {
            self.classes[class].vacant -= u64::from(vacant);
            if movable {
                self.classes[class].movable -= 1;
            }
        }
        for index in head..head + span {
            self.cells[index] = Cell::Free;
            self.set_free(index, true);
        }
    }

    /// Marks slot `slot` of the run at `head` as holding a page, or as vacant, and keeps its
    /// class's open runs with a vacant slot and its vacant slots current: a closed run's slots
    /// are none of them.
    fn mark(&mut self, head: usize, slot: u32, taken: bool) {
        let counted = self.counted(head);
        let Cell::Head(run) = &mut self.cells[head] else {
            unreachable!("a run starts at its head");
        };
        let bytes = run.bytes;
        let class_idx = run.class;
        run.set(slot, taken);
        let live = run.live;
        let slots = run.slots;
        if taken {
            self.held_bytes = self.held_bytes.saturating_add(bytes);
            self.classes[class_idx].live_pages =
                self.classes[class_idx].live_pages.saturating_add(1);
        } else {
            self.held_bytes = self.held_bytes.saturating_sub(bytes);
            self.classes[class_idx].live_pages =
                self.classes[class_idx].live_pages.saturating_sub(1);
        }
        if !counted {
            return;
        }

        let class = &mut self.classes[class_idx];
        class.open.set(head, live, slots);
        if taken {
            class.vacant -= 1;
        } else {
            class.vacant += 1;
        }
    }

    /// The lowest first cell of `span` free cells side by side outside `skip`.
    ///
    /// A search that finds no window walks the whole bitset, `cells / 64` words, which is the
    /// arena's work and not a page's: when the free cells lie apart (single cells left between
    /// runs as pages of many sizes come and go), every page of a size whose runs span more cells
    /// than any window would walk it again, and a call of thousands of such pages would spend
    /// the arena's walk on each of them. The search records the span it failed for
    /// ([`Mirror::short`]), so a call walks the bitset once for each span it finds no room for,
    /// until a cell is freed.
    fn first_free(&mut self, span: usize, skip: &Range<usize>) -> Option<usize> {
        // No window of `span` free cells anywhere: none outside `skip` either.
        if span == 0 || span >= self.short {
            return None;
        }

        // The free cells outside `skip` bound every run of them, which settles a full arena at
        // once.
        let skipped: usize = (skip.start / 64..skip.end.div_ceil(64).min(self.free.len()))
            .map(|word| (self.free[word] & bits_in(word, skip)).count_ones() as usize)
            .sum();
        if self.unused - skipped < span {
            return None;
        }

        // `carried`: the free cells side by side that end where the word starts.
        let mut carried = 0;
        for (index, &word) in self.free.iter().enumerate() {
            let word = word & !bits_in(index, skip);
            if word == u64::MAX {
                carried += 64;
                if carried >= span {
                    return Some(index * 64 + 64 - carried);
                }
                continue;
            }
            if carried + word.trailing_ones() as usize >= span {
                return Some(index * 64 - carried);
            }
            if span <= 64 {
                let starts = starts_of(word, span);
                if starts != 0 {
                    return Some(index * 64 + starts.trailing_zeros() as usize);
                }
            }
            carried = word.leading_ones() as usize;
        }

        // The walk saw every free cell: with nothing skipped, no window of `span` or more
        // exists until a cell is freed.
        if skip.is_empty() {
            self.short = span;
        }
        None
    }

    /// A `size`-byte slot for a page of `bytes` in a run that lies outside `skip`: the fullest run
    /// of the slot and page sizes with a vacant slot, else a new run at the lowest free cells.
    fn slot(
        &mut self,
        size: u64,
        bytes: u64,
        skip: &Range<usize>,
        mut trial: Option<&mut Trial<'_>>,
    ) -> Option<u64> {
        let span = span_of(size, self.unit);

        let fullest = self
            .class_of(size, bytes)
            .and_then(|class| class.open.fullest(span, skip, self.end));
        let head = match fullest {
            Some(head) => head,
            None => {
                let head = self.first_free(span, skip)?;
                self.make(head, size, bytes, span);
                if let Some(trial) = trial.as_deref_mut() {
                    trial.changes.push(Change::Made(head));
                }
                head
            }
        };

        let slot = self.run_at(head).vacant()?;
        self.mark(head, slot, true);
        if let Some(trial) = trial {
            trial.changes.push(Change::Took(head, slot));
            trial.windows.adjust(head, size, true);
        }

        Some(head as u64 * self.unit + u64::from(slot) * size)
    }

    /// Records a page the base held before the allocator named the arena: in the run of pages of
    /// its size that holds the cell it starts in, when it lies at a vacant slot of it, or in a new
    /// run of slots of `aligned_size(bytes, align)` matching a declared `(bytes, align)` in `pages`
    /// (or of `page.bytes` when `pages` declares no entry for `page.bytes`); held over every cell
    /// it overlaps otherwise.
    fn adopt(&mut self, page: Page, pages: &[(u64, u64)]) {
        let index = (page.offset / self.unit) as usize;
        if page.bytes == 0 {
            return;
        }
        if self.pinned.get(&page.offset) == Some(&page.bytes) {
            return;
        }
        // A page past the arena's end (a bound the base waits to shrink to) is recorded in cells
        // past it, so that the cells it keeps stay out of use when the arena grows back.
        let last = page.end().div_ceil(self.unit) as usize;
        if last > self.cells.len() {
            self.cover(last);
        }
        let unit = self.unit;
        // The slot of a run at `head` of `size`-byte slots, `slots` of them, the page lies at.
        let grid = |head: usize, size: u64, slots: u32| {
            let within = page.offset - head as u64 * unit;
            let slot = within / size;
            (within.is_multiple_of(size) && slot < u64::from(slots)).then_some(slot as u32)
        };

        match self.run(index) {
            Some(run) => {
                let held = self.run_at(run.start);
                let fits = held.bytes == page.bytes;
                if let Some(slot) = grid(run.start, held.size, held.slots).filter(|_| fits) {
                    if !held.taken(slot) {
                        self.mark(run.start, slot, true);
                    }
                    return;
                }
                if fits && self.rehome(run, page, pages) {
                    return;
                }
            }
            None if matches!(self.cells[index], Cell::Free) => {
                let mut declared = false;
                for &(bytes, align) in pages {
                    if bytes != page.bytes {
                        continue;
                    }
                    declared = true;
                    if !unit.is_multiple_of(align.max(1)) {
                        continue;
                    }
                    if self.adopt_new_run(index, page, aligned_size(bytes, align)) {
                        return;
                    }
                }
                if !declared && self.adopt_new_run(index, page, page.bytes) {
                    return;
                }
            }
            None => {}
        }

        self.pin(page);
    }

    /// Starts a new run of `size`-byte slots for `page` covering cell `index` when a free span of
    /// cells places `page` on its slot grid, recording the run in class `(size, page.bytes)`.
    fn adopt_new_run(&mut self, index: usize, page: Page, size: u64) -> bool {
        let unit = self.unit;
        let span = span_of(size, unit);
        let heads = (index.saturating_sub(span - 1)..=index).rev();
        let slots = u32::try_from(span as u64 * unit / size).unwrap_or(u32::MAX);
        for head in heads {
            let within = page.offset - head as u64 * unit;
            let slot = within / size;
            if !within.is_multiple_of(size) || slot >= u64::from(slots) {
                continue;
            }
            let free = head + span <= self.cells.len()
                && self.cells[head..head + span]
                    .iter()
                    .all(|cell| matches!(cell, Cell::Free));
            if free {
                self.make(head, size, page.bytes, span);
                self.mark(head, slot as u32, true);
                return true;
            }
        }
        false
    }

    /// Rebuilds the adopted run `run` under another declared slot size for `page.bytes` when an
    /// arena declares multiple alignments with distinct slot sizes for the same byte length and an
    /// earlier held page (such as one at slot 0) matched a different candidate first.
    fn rehome(&mut self, run: Range<usize>, page: Page, pages: &[(u64, u64)]) -> bool {
        let unit = self.unit;
        let current_size = self.run_at(run.start).size;
        let has_other = pages.iter().any(|&(bytes, align)| {
            bytes == page.bytes
                && unit.is_multiple_of(align.max(1))
                && aligned_size(bytes, align) != current_size
        });
        if !has_other {
            return false;
        }

        let mut offsets: Vec<u64> = self
            .run_at(run.start)
            .pages()
            .map(|slot| run.start as u64 * unit + u64::from(slot) * current_size)
            .collect();
        if offsets.contains(&page.offset) {
            return false;
        }
        offsets.push(page.offset);

        let (min_offset, max_offset) = offsets
            .iter()
            .copied()
            .fold((page.offset, page.offset), |(lo, hi), offset| {
                (lo.min(offset), hi.max(offset))
            });
        let min_cell = (min_offset / unit) as usize;
        let max_cell = (max_offset / unit) as usize;

        for &(bytes, align) in pages {
            if bytes != page.bytes || !unit.is_multiple_of(align.max(1)) {
                continue;
            }
            let size = aligned_size(bytes, align);
            if size == current_size {
                continue;
            }
            let span = span_of(size, unit);
            if max_cell - min_cell >= span {
                continue;
            }
            let slots = u32::try_from(span as u64 * unit / size).unwrap_or(u32::MAX);
            let heads = (max_cell.saturating_sub(span - 1)..=min_cell).rev();
            for head in heads {
                if head + span > self.cells.len() {
                    continue;
                }
                let available = (head..head + span).all(|cell| {
                    (cell >= run.start && cell < run.end) || matches!(self.cells[cell], Cell::Free)
                });
                if !available {
                    continue;
                }
                let mut matched = Vec::with_capacity(offsets.len());
                let all_fit = offsets.iter().all(|&offset| {
                    let within = offset - head as u64 * unit;
                    let slot = within / size;
                    if within.is_multiple_of(size) && slot < u64::from(slots) {
                        matched.push(slot as u32);
                        true
                    } else {
                        false
                    }
                });
                if all_fit {
                    let (class, old_slots) =
                        (self.run_at(run.start).class, self.run_at(run.start).slots);
                    self.classes[class].open.set(run.start, 0, old_slots);
                    self.unmake(run.start);
                    self.make(head, size, page.bytes, span);
                    for slot in matched {
                        self.mark(head, slot, true);
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Keeps every cell `page` overlaps out of use until it leaves. The pages of a run among
    /// them are held the same way, and their run is undone.
    fn pin(&mut self, page: Page) {
        let first = (page.offset / self.unit) as usize;
        let last = ((page.end() - 1) / self.unit) as usize;
        let cells = first..(last + 1).min(self.cells.len());

        for index in cells.clone() {
            let Some(run) = self.run(index) else {
                continue;
            };
            let head = run.start;
            let kept: Vec<Page> = {
                let run = self.run_at(head);
                run.pages()
                    .map(|slot| Page {
                        arena: self.arena,
                        offset: head as u64 * self.unit + u64::from(slot) * run.size,
                        bytes: run.bytes,
                    })
                    .collect()
            };
            let (class, slots) = (self.run_at(head).class, self.run_at(head).slots);
            self.classes[class].open.set(head, 0, slots);
            self.unmake(head);
            for kept in kept {
                self.pin(kept);
            }
        }

        for index in cells {
            match &mut self.cells[index] {
                Cell::Held { pages } => *pages += 1,
                cell => {
                    *cell = Cell::Held { pages: 1 };
                    self.set_free(index, false);
                }
            }
        }
        let prev = self.pinned.insert(page.offset, page.bytes);
        self.held_bytes = self
            .held_bytes
            .saturating_sub(prev.unwrap_or(0))
            .saturating_add(page.bytes);
    }

    /// The bytes of a held page left: the cells it alone kept are free again.
    fn unpin(&mut self, offset: u64, bytes: u64) {
        let first = (offset / self.unit) as usize;
        let last = ((offset + bytes - 1) / self.unit) as usize;
        for index in first..(last + 1).min(self.cells.len()) {
            let Cell::Held { pages } = &mut self.cells[index] else {
                continue;
            };
            *pages -= 1;
            if *pages == 0 {
                self.cells[index] = Cell::Free;
                self.set_free(index, true);
            }
        }
    }

    /// The base states `page` fixed, or movable again ([`Allocator::fix`]): a page this mirror
    /// holds in a slot of its run, by the bytes the run holds pages with. A page no run holds
    /// (one held over cells no run takes, or one the instance never learned) is none a
    /// migration moves, and changes nothing.
    fn fix(&mut self, page: &Page, fixed: bool) {
        if self.pinned.contains_key(&page.offset) {
            if fixed {
                self.fixed_pinned.insert(page.offset);
            } else {
                self.fixed_pinned.remove(&page.offset);
            }
            return;
        }
        let Some((head, slot)) = self.slot_at(page.offset) else {
            return;
        };
        let run = self.run_at(head);
        let at = head as u64 * self.unit + u64::from(slot) * run.size;
        if at != page.offset || run.bytes != page.bytes || !run.taken(slot) {
            return;
        }

        self.set_fixed(head, slot, fixed);
    }

    /// Marks the page at slot `slot` of the run at `head` fixed, or movable again, and keeps the
    /// class's runs a compaction may empty current: a counted run leaves them with its first
    /// fixed page and joins them again when its last one left.
    fn set_fixed(&mut self, head: usize, slot: u32, fixed: bool) {
        let counted = self.counted(head);
        let Cell::Head(run) = &mut self.cells[head] else {
            unreachable!("a run starts at its head");
        };
        let was_movable = run.fixed == 0;
        if !run.set_fixed(slot, fixed) || !counted {
            return;
        }

        let movable = run.fixed == 0;
        let class = &mut self.classes[run.class];
        match (was_movable, movable) {
            (true, false) => class.movable -= 1,
            (false, true) => class.movable += 1,
            _ => {}
        }
    }

    /// A page the base gave up: its slot is vacant, and a run whose last page left is free. A
    /// move in flight ends with either of its pages: its source when the base carried it out,
    /// its destination when it did not.
    fn release(&mut self, page: &Page) {
        self.end_move(page.offset);
        if let Some(bytes) = self.pinned.remove(&page.offset) {
            self.fixed_pinned.remove(&page.offset);
            self.held_bytes = self.held_bytes.saturating_sub(bytes);
            self.unpin(page.offset, bytes);
            self.trim();
            return;
        }

        // A page of no run is none this allocator placed or adopted, and holds nothing of it.
        let Some(run) = self.run((page.offset / self.unit) as usize) else {
            return;
        };
        let head = run.start;
        let size = self.run_at(head).size;
        let slot = ((page.offset - head as u64 * self.unit) / size) as u32;
        if !self.run_at(head).taken(slot) {
            return;
        }

        // A page given up is fixed no longer: the slot it leaves may take a page that moves.
        self.set_fixed(head, slot, false);
        self.mark(head, slot, false);
        if self.run_at(head).live == 0 {
            self.unmake(head);
        }
        // A run past the end that emptied leaves the cells.
        self.trim();
    }

    /// Returns `(highest_end, largest_live_page_bytes)` across every live page held in this arena
    /// in O(trailing-empty-words + |classes|), scanning the 64-bit `self.free` bitmap backwards so
    /// 64 contiguous free trailing cells are skipped in a single instruction.
    fn reach(&self) -> (u64, u64) {
        let mut max_end = self
            .pinned
            .iter()
            .map(|(&offset, &bytes)| offset.saturating_add(bytes))
            .max()
            .unwrap_or(0);
        let cell_len = self.cells.len();
        if cell_len > 0 {
            let last_word = (cell_len - 1) / 64;
            'scan: for word_idx in (0..=last_word).rev() {
                let word_base = word_idx * 64;
                // A bit set in `self.free[word_idx]` guarantees `Cell::Free`, so only cleared bits
                // can hold a live `Cell::Head` or `Cell::Tail`.
                let mut mask = !self.free[word_idx];
                if word_idx == last_word {
                    let rem = cell_len - word_base;
                    if rem < 64 {
                        mask &= (1u64 << rem) - 1;
                    }
                }
                while mask != 0 {
                    let bit = 63 - mask.leading_zeros() as usize;
                    mask &= !(1u64 << bit);
                    let index = word_base + bit;
                    if let Some(run_range) = self.run(index) {
                        let run = self.run_at(run_range.start);
                        if let Some(slot) = run.last_slot() {
                            let end = (run_range.start as u64 * self.unit)
                                .saturating_add(u64::from(slot).saturating_mul(run.size))
                                .saturating_add(run.bytes);
                            max_end = max_end.max(end);
                            break 'scan;
                        }
                    }
                }
            }
        }
        let mut max_size = self
            .classes
            .iter()
            .filter(|class| class.live_pages > 0)
            .map(|class| class.bytes)
            .max()
            .unwrap_or(0);
        if let Some(pinned_max) = self.pinned.values().copied().max() {
            max_size = max_size.max(pinned_max);
        }
        (max_end, max_size)
    }

    /// Visits held pages in this arena whose end lies strictly past `bound`, inspecting only
    /// non-free cells from `bound / unit` upwards (skipping 64 free cells per `self.free` word)
    /// plus `pinned`, and short-circuiting as soon as `visit` returns `true`.
    fn any_page_past(&self, bound: u64, mut visit: impl FnMut(Page, bool) -> bool) -> bool {
        if bound == u64::MAX {
            return false;
        }
        let start_cell = (bound / self.unit) as usize;
        let mut seen_head: Option<usize> = None;
        if start_cell < self.cells.len()
            && let Cell::Tail { head } = self.cells[start_cell]
        {
            seen_head = Some(head);
            let run = self.run_at(head);
            for slot in run.pages() {
                let offset = (head as u64 * self.unit)
                    .saturating_add(u64::from(slot).saturating_mul(run.size));
                let page = Page {
                    arena: self.arena,
                    offset,
                    bytes: run.bytes,
                };
                if page.end() > bound && visit(page, run.is_fixed(slot)) {
                    return true;
                }
            }
        }
        let cell_len = self.cells.len();
        if start_cell < cell_len {
            let first_word = start_cell / 64;
            let last_word = (cell_len - 1) / 64;
            for word_idx in first_word..=last_word {
                let word_base = word_idx * 64;
                let mut mask = !self.free[word_idx];
                if word_idx == first_word {
                    mask &= u64::MAX << (start_cell - word_base);
                }
                if word_idx == last_word {
                    let rem = cell_len - word_base;
                    if rem < 64 {
                        mask &= (1u64 << rem) - 1;
                    }
                }
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let index = word_base + bit;
                    if let Cell::Head(run) = &self.cells[index] {
                        if seen_head == Some(index) {
                            continue;
                        }
                        for slot in run.pages() {
                            let offset = (index as u64 * self.unit)
                                .saturating_add(u64::from(slot).saturating_mul(run.size));
                            let page = Page {
                                arena: self.arena,
                                offset,
                                bytes: run.bytes,
                            };
                            if page.end() > bound && visit(page, run.is_fixed(slot)) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        for (&offset, &bytes) in &self.pinned {
            let page = Page {
                arena: self.arena,
                offset,
                bytes,
            };
            if page.end() > bound && visit(page, self.fixed_pinned.contains(&offset)) {
                return true;
            }
        }
        false
    }

    /// Counts unfixed pages in `(bound, mapped]` grouped by page byte size, stopping each size
    /// once its cap in `caps` (when provided) is reached.
    fn tail_pages_past(
        &self,
        bound: u64,
        mapped: u64,
        caps: Option<&BTreeMap<u64, u64>>,
    ) -> BTreeMap<u64, u64> {
        let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
        if bound >= mapped {
            return counts;
        }
        let target_capped: usize = match caps {
            Some(caps) => {
                let active = caps.values().filter(|&&cap| cap > 0).count();
                if active == 0 {
                    return counts;
                }
                active
            }
            None => 0,
        };
        let mut satisfied = 0usize;
        self.any_page_past(bound, |page, fixed| {
            if fixed || page.end() > mapped {
                return false;
            }
            if let Some(caps) = caps {
                let Some(&cap) = caps.get(&page.bytes) else {
                    return false;
                };
                if cap == 0 {
                    return false;
                }
                let entry = counts.entry(page.bytes).or_default();
                if *entry < cap {
                    *entry += 1;
                    if *entry == cap {
                        satisfied += 1;
                        if satisfied == target_capped {
                            return true;
                        }
                    }
                }
            } else {
                *counts.entry(page.bytes).or_default() += 1;
            }
            false
        });
        counts
    }

    /// Whether at least one unfixed page lies in `(bound, mapped]`.
    fn has_unfixed_tail(&self, bound: u64, mapped: u64) -> bool {
        if bound >= mapped {
            return false;
        }
        self.any_page_past(bound, |page, fixed| !fixed && page.end() <= mapped)
    }

    /// Counts the held pages past `bound` as `(all, fixed, outside)`: every page, the fixed pages
    /// of runs, and the pages held outside every run, which no migration of this allocator
    /// moves.
    fn census_past(&self, bound: u64) -> (u64, u64, u64) {
        let (mut all, mut fixed, mut outside) = (0, 0, 0);
        self.any_page_past(bound, |page, is_fixed| {
            all += 1;
            if self.pinned.contains_key(&page.offset) {
                outside += 1;
            } else if is_fixed {
                fixed += 1;
            }
            false
        });
        (all, fixed, outside)
    }

    /// Counts all held pages with `page.end() > bound`.
    fn count_pages_past(&self, bound: u64) -> usize {
        let mut count = 0usize;
        self.any_page_past(bound, |_, _| {
            count += 1;
            false
        });
        count
    }

    /// Whether `page` is currently held in this mirror (in a run or in `pinned`).
    fn holds_page(&self, page: Page) -> bool {
        if self.pinned.get(&page.offset) == Some(&page.bytes) {
            return true;
        }
        let Some((head, slot)) = self.slot_at(page.offset) else {
            return false;
        };
        let run = self.run_at(head);
        let at = head as u64 * self.unit + u64::from(slot) * run.size;
        at == page.offset && run.bytes == page.bytes && run.taken(slot)
    }

    /// Atomically lifts hole fences, lowers the bound to `new_bytes`, adopts each movable page
    /// wholly inside a relocating window `(src_start, src_end, shift)` at `offset - shift`, and
    /// records all resulting alias moves as in flight.
    ///
    /// Uses [`Self::adopt`] for every destination rather than assuming whole-cell translation,
    /// because reserved leading units may place segment boundaries off the slab cell grid.
    fn relocate(
        &mut self,
        new_bytes: u64,
        windows: &[(u64, u64, u64)],
        declared_pages: &[(u64, u64)],
    ) -> Vec<Move> {
        self.set_fenced(&[]);
        self.resize(new_bytes);
        if windows.is_empty() {
            return Vec::new();
        }
        let shift_of = |page: Page| -> Option<u64> {
            let end = page.end();
            windows.iter().find_map(|&(win_start, win_end, shift)| {
                (page.offset >= win_start && end <= win_end && page.offset >= shift)
                    .then_some(shift)
            })
        };

        let mut pairs: Vec<(Page, Page)> = Vec::new();
        for head in 0..self.cells.len() {
            if let Cell::Head(run) = &self.cells[head] {
                for slot in run.pages() {
                    if run.is_fixed(slot) || run.is_moving(slot) {
                        continue;
                    }
                    let src = Page {
                        arena: self.arena,
                        offset: head as u64 * self.unit + u64::from(slot) * run.size,
                        bytes: run.bytes,
                    };
                    if let Some(shift) = shift_of(src) {
                        pairs.push((
                            src,
                            Page {
                                offset: src.offset - shift,
                                ..src
                            },
                        ));
                    }
                }
            }
        }
        for (&offset, &bytes) in &self.pinned {
            if self.fixed_pinned.contains(&offset) || self.pinned_moves.contains_key(&offset) {
                continue;
            }
            let src = Page {
                arena: self.arena,
                offset,
                bytes,
            };
            if let Some(shift) = shift_of(src) {
                pairs.push((
                    src,
                    Page {
                        offset: src.offset - shift,
                        ..src
                    },
                ));
            }
        }
        pairs.sort_unstable_by_key(|(src, _)| src.offset);

        let mut moves = Vec::with_capacity(pairs.len());
        for (src, dst) in pairs {
            self.adopt(dst, declared_pages);
            moves.push(Move {
                page: src,
                to: Location::Page(dst),
            });
        }
        self.close(&moves);
        moves
    }

    /// Re-adopts `dst` and re-marks `(src -> dst)` in flight after the buffer pool refused or
    /// dropped a relocation move, provided `src` is still held.
    fn requeue_relocation(&mut self, src: Page, dst: Page, declared_pages: &[(u64, u64)]) -> bool {
        if !self.holds_page(src) {
            return false;
        }
        self.adopt(dst, declared_pages);
        let mv = Move {
            page: src,
            to: Location::Page(dst),
        };
        self.close(std::slice::from_ref(&mv));
        true
    }

    /// Collects all held pages with `page.end() > bound`.
    fn pages_past(&self, bound: u64) -> Vec<Page> {
        let mut out = Vec::new();
        self.any_page_past(bound, |page, _| {
            out.push(page);
            false
        });
        out
    }
}

impl ArenaState for Mirror {
    fn init(
        arena: u32,
        bytes: u64,
        pages: &[(u64, u64)],
        granularity: u64,
        held: impl IntoIterator<Item = Page>,
    ) -> Self {
        let has_descriptor = granularity > 0 || pages.iter().any(|&(b, _)| b > 0);
        let unit = cell_of(pages, granularity, bytes);
        let unit_settled = has_descriptor || bytes > 0;
        Self::new(arena, bytes, unit, unit_settled, pages, held)
    }

    fn sync(&mut self, bytes: u64, pages: &[(u64, u64)], granularity: u64) {
        let has_descriptor = granularity > 0 || pages.iter().any(|&(b, _)| b > 0);
        if !self.unit_settled && (has_descriptor || bytes > 0) {
            self.unit = cell_of(pages, granularity, bytes);
            self.unit_settled = true;
            if !self.fenced_bytes.is_empty() {
                let saved = std::mem::take(&mut self.fenced_bytes);
                self.fenced_cells.clear();
                self.set_fenced(&saved);
            }
        }
        let target_end = usize::try_from(bytes / self.unit).unwrap_or(usize::MAX);
        if self.limit_bytes != bytes || self.end != target_end {
            self.resize(bytes);
        }
    }

    fn set_fenced(&mut self, fenced: &[(u64, u64)]) {
        Mirror::set_fenced(self, fenced);
    }
}

/// The cell allocator over every storage arena of the host.
#[derive(Debug)]
pub struct Slabs {
    interval: u32,
    /// Per-step copy budget in bytes for background compaction and tail evacuation (`u64::MAX`
    /// when unbounded).
    copy_budget: u64,
    /// Shared per-arena state table with lazy `held` adoption (WASM) or direct arena management
    /// (native Rust).
    arenas: ArenaTable<Mirror>,
    /// The sizes whose room at the last `room` fell short of what a compaction makes, by arena,
    /// slot size and page bytes, with the cells to empty for each beyond those emptying: the
    /// next `migrate` with nothing unplaced empties them ([`Mirror::compact_bounded`]).
    short: Vec<(u32, u64, u64, usize)>,
}

impl Slabs {
    /// An allocator keeping a recurrent state's copy every `interval` positions, with unbounded
    /// per-step compaction/evacuation until [`Self::set_copy_budget`] is set.
    pub fn new(interval: u32) -> Self {
        Self::with_copy_budget(interval, u64::MAX)
    }

    /// An allocator keeping a recurrent state's copy every `interval` positions and bounding
    /// background compaction/tail evacuation to `copy_budget` bytes per call (`0` = unbounded).
    pub fn with_copy_budget(interval: u32, copy_budget: u64) -> Self {
        Self {
            interval: interval.max(1),
            copy_budget: if copy_budget == 0 {
                u64::MAX
            } else {
                copy_budget
            },
            arenas: ArenaTable::new(),
            short: Vec::new(),
        }
    }

    /// Native in-process constructor seeded directly with the host's arena descriptors (zero
    /// WebAssembly host-import calls).
    pub fn new_native(interval: u32, copy_budget: u64, arenas: Vec<Arena>) -> Self {
        let mut slabs = Self::with_copy_budget(interval, copy_budget);
        slabs.arenas.set_arenas(arenas);
        slabs
    }

    /// Updates the recurrent-state checkpoint interval (`>= 1`).
    pub fn set_checkpoint_interval(&mut self, interval: u32) {
        self.interval = interval.max(1);
    }

    /// Updates the per-step background compaction/evacuation copy budget in bytes (`0` = unbounded).
    pub fn set_copy_budget(&mut self, copy_budget: u64) {
        self.copy_budget = if copy_budget == 0 {
            u64::MAX
        } else {
            copy_budget
        };
    }

    /// Updates `arena`'s effective placement byte ceiling directly (native mode).
    pub fn set_arena_quota(&mut self, arena: u32, bytes: u64) {
        self.arenas.update_arena_bytes(arena, bytes);
    }

    /// Updates `arena`'s byte-range hole fences directly (native mode).
    pub fn set_arena_fenced(&mut self, arena: u32, fenced: Vec<(u64, u64)>) {
        self.arenas
            .update_arena_fenced(arena, normalize_fenced(&fenced));
    }

    /// Atomically lifts hole fences on `arena`, lowers its bound to `new_bytes`, adopts every
    /// movable page wholly inside `windows` (`(src_start, src_end, shift)`) at its alias
    /// destination `offset - shift`, and returns every resulting relocation move.
    pub fn relocate_native(
        &mut self,
        arena: u32,
        new_bytes: u64,
        windows: &[(u64, u64, u64)],
    ) -> Vec<Move> {
        self.short.retain(|(a, ..)| *a != arena);
        self.arenas.update_arena_fenced(arena, Vec::new());
        self.arenas.update_arena_bytes(arena, new_bytes);
        let declared: Vec<(u64, u64)> = self.arenas.pages_of(arena).to_vec();
        self.arenas
            .get_native_mut(arena)
            .relocate(new_bytes, windows, &declared)
    }

    /// Re-adopts `dst` and re-records `(src -> dst)` in flight after the buffer pool rejected or
    /// dropped a relocation move, if `src` is still held in `src.arena`.
    pub fn requeue_relocation_native(&mut self, src: Page, dst: Page) -> bool {
        let declared: Vec<(u64, u64)> = self.arenas.pages_of(src.arena).to_vec();
        self.arenas
            .get_native_mut(src.arena)
            .requeue_relocation(src, dst, &declared)
    }

    /// Whether `page` is currently held in `page.arena`'s mirror.
    pub fn holds_page(&self, page: Page) -> bool {
        self.arenas
            .get(page.arena)
            .is_some_and(|mirror| mirror.holds_page(page))
    }

    /// Replaces `arena`'s authoritative mirror from a pool `held` snapshot directly (native mode).
    pub fn adopt_held(&mut self, arena: u32, held: impl IntoIterator<Item = Page>) {
        self.short.retain(|(a, ..)| *a != arena);
        self.arenas.replace_held(arena, held);
    }

    /// Adopts a single moved destination page into `page.arena`'s mirror (native mode, e.g.
    /// cross-ledger `kv_rw -> kv_ro` publish moves).
    pub fn adopt_page(&mut self, page: Page) {
        let declared: Vec<(u64, u64)> = self.arenas.pages_of(page.arena).to_vec();
        self.arenas
            .get_native_mut(page.arena)
            .adopt(page, &declared);
    }

    /// Total live page bytes currently held in `arena` (O(1) authoritative readout).
    pub fn held_bytes(&self, arena: u32) -> u64 {
        self.arenas.get(arena).map_or(0, |mirror| mirror.held_bytes)
    }

    /// Physical slab bytes occupied by carved runs and pinned pages in `arena` (at least
    /// [`Self::held_bytes`]).
    pub fn occupied_bytes(&self, arena: u32) -> u64 {
        self.arenas.get(arena).map_or(0, Mirror::occupied_bytes)
    }

    /// Whether any arena in this allocator currently holds at least one live page.
    pub fn has_any_held(&self) -> bool {
        self.arenas
            .arenas()
            .iter()
            .any(|arena| self.held_bytes(arena.index) > 0)
    }

    /// Authoritative `(highest_end, largest_live_page_bytes)` of `arena`.
    pub fn reach(&self, arena: u32) -> (u64, u64) {
        self.arenas.get(arena).map_or((0, 0), Mirror::reach)
    }

    /// Counts unfixed pages in `arena` with `bound < page.end() <= mapped`, grouped by page size.
    pub fn tail_pages_past(
        &self,
        arena: u32,
        bound: u64,
        mapped: u64,
        caps: Option<&BTreeMap<u64, u64>>,
    ) -> BTreeMap<u64, u64> {
        self.arenas.get(arena).map_or_else(BTreeMap::new, |mirror| {
            mirror.tail_pages_past(bound, mapped, caps)
        })
    }

    /// Whether `arena` holds at least one unfixed page in `(bound, mapped]`.
    pub fn has_unfixed_tail(&self, arena: u32, bound: u64, mapped: u64) -> bool {
        self.arenas
            .get(arena)
            .is_some_and(|mirror| mirror.has_unfixed_tail(bound, mapped))
    }

    /// The held pages of `arena` past `bound` as `(all, fixed, outside)`: every page, the fixed
    /// pages of runs, and the pages held outside every run.
    pub fn census_past(&self, arena: u32, bound: u64) -> (u64, u64, u64) {
        self.arenas
            .get(arena)
            .map_or((0, 0, 0), |mirror| mirror.census_past(bound))
    }

    /// Whether at least one held page in `arena` extending strictly past `bound` satisfies `pred`.
    pub fn any_page_past(
        &self,
        arena: u32,
        bound: u64,
        mut pred: impl FnMut(Page) -> bool,
    ) -> bool {
        self.arenas
            .get(arena)
            .is_some_and(|mirror| mirror.any_page_past(bound, |page, _| pred(page)))
    }

    /// Counts all held pages in `arena` extending strictly past `bound`.
    pub fn count_pages_past(&self, arena: u32, bound: u64) -> usize {
        self.arenas
            .get(arena)
            .map_or(0, |mirror| mirror.count_pages_past(bound))
    }

    /// Collects all held pages in `arena` extending strictly past `bound`.
    pub fn pages_past(&self, arena: u32, bound: u64) -> Vec<Page> {
        self.arenas
            .get(arena)
            .map_or_else(Vec::new, |mirror| mirror.pages_past(bound))
    }

    /// Native in-process `allocate` without WebAssembly host-object crossings.
    pub fn allocate_native(
        &mut self,
        demands: &[Demand],
        pending: impl Fn(RequestId) -> u32,
    ) -> Vec<Option<u64>> {
        demands
            .iter()
            .map(|demand| {
                if demand.optional && !self.keeps_with(demand, &pending) {
                    return None;
                }
                let size = aligned_size(demand.bytes, demand.align);
                if size == 0 {
                    return None;
                }
                let mirror = self.arenas.get_native_mut(demand.arena);
                if !mirror.unit.is_multiple_of(demand.align.max(1)) {
                    return None;
                }
                mirror.slot(size, demand.bytes, &(0..0), None)
            })
            .collect()
    }

    /// Native in-process `deallocate` directly into cell/run bitsets (O(1) per page).
    pub fn deallocate_native(&mut self, pages: &[Page]) {
        for page in pages {
            if self.arenas.get(page.arena).is_some() {
                self.arenas.get_native_mut(page.arena).release(page);
            }
        }
    }

    /// Native in-process `migrate` driven by `copy_budget` (`0` = unbounded) and the caller's
    /// authoritative per-arena mapped ceilings (`mapped`; unset arenas default to `u64::MAX`).
    pub fn migrate_native(
        &mut self,
        unplaced: &[Demand],
        copy_budget: u64,
        mapped: &BTreeMap<u32, u64>,
    ) -> Vec<Move> {
        let budget = if copy_budget == 0 {
            u64::MAX
        } else {
            copy_budget
        };
        if unplaced.iter().all(|demand| demand.optional) {
            return self.compact_with_budget(budget, false, mapped);
        }
        self.migrate_unplaced(unplaced, true)
    }

    /// Native in-process `room` without WebAssembly host-object crossings.
    pub fn room_native(&mut self, sizes: &[Room]) -> Vec<Fit> {
        self.room_impl(sizes, true)
    }

    /// Pure read-only native slot-level room query without mutating `self.short` or crossing the
    /// WebAssembly host boundary, so admission/relief queries observe the exact same slab capacity
    /// model as [`Self::room_native`] — both before first allocation (uninitialized empty arena)
    /// and after live allocations or fragmentation.
    pub fn room_readonly_native(&self, sizes: &[Room]) -> Vec<Fit> {
        let mut promised: Vec<(u32, Promised)> = Vec::new();
        let mut fits = Vec::with_capacity(sizes.len());
        for asked in sizes {
            let size = aligned_size(asked.bytes, asked.align);
            if size == 0 {
                fits.push(Fit {
                    now: asked.enough,
                    after_moves: asked.enough,
                });
                continue;
            }
            let at = match promised.iter().position(|(arena, _)| *arena == asked.arena) {
                Some(at) => at,
                None => {
                    promised.push((asked.arena, Promised::default()));
                    promised.len() - 1
                }
            };
            if let Some(mirror) = self.arenas.get(asked.arena) {
                if !mirror.unit.is_multiple_of(asked.align.max(1)) {
                    fits.push(Fit::default());
                    continue;
                }
                let (fit, _) =
                    mirror.room_beside(size, asked.bytes, asked.enough, &mut promised[at].1);
                fits.push(fit);
            } else {
                // Mirror has not yet been lazily materialized because zero pages have been placed
                // or adopted in this arena; compute the exact empty-arena capacity from the
                // descriptor so admission and relief never treat an empty arena as full.
                let Some(known) = self
                    .arenas
                    .arenas()
                    .iter()
                    .find(|known| known.index == asked.arena)
                else {
                    fits.push(Fit::default());
                    continue;
                };
                let unit = cell_of(known.pages.as_slice(), known.granularity, known.bytes);
                if !unit.is_multiple_of(asked.align.max(1)) {
                    fits.push(Fit::default());
                    continue;
                }
                let span = span_of(size, unit);
                if span == 0 {
                    fits.push(Fit::default());
                    continue;
                }
                let span_u64 = span as u64;
                let total_cells = known.bytes / unit;
                let fenced_cells = fenced_cell_ranges(&known.fenced, unit);
                let avail_runs = if fenced_cells.is_empty() {
                    total_cells.saturating_sub(promised[at].1.free) / span_u64
                } else {
                    let windows = unfenced_windows(total_cells, span_u64, &fenced_cells);
                    windows.saturating_sub(promised[at].1.free / span_u64)
                };
                let slots = (span_u64.saturating_mul(unit) / size).max(1);
                let runs = asked.enough.div_ceil(slots).min(avail_runs);
                let now = runs.saturating_mul(slots).min(asked.enough);
                promised[at].1.free = promised[at]
                    .1
                    .free
                    .saturating_add(runs.saturating_mul(span_u64));
                fits.push(Fit {
                    now,
                    after_moves: now,
                });
            }
        }
        fits
    }

    /// Native in-process `fix` without WebAssembly host-object crossings.
    pub fn fix_native(&mut self, pages: &[Page], fixed: bool) {
        for page in pages {
            if self.arenas.get(page.arena).is_some() {
                self.arenas.get_native_mut(page.arena).fix(page, fixed);
            }
        }
    }

    /// Native in-process `vacancy` readout.
    pub fn vacancy_native(&self, sizes: &[(u32, u64, u64)]) -> Vec<Vacancy> {
        self.vacancy(sizes)
    }

    /// Whether every slot of a page at alignment `align` in `arena` starts at a multiple of it:
    /// a run starts at a cell, so the alignment must divide the cell's bytes. A page of any other
    /// alignment takes no slot.
    fn aligned(&mut self, arena: u32, align: u64, native: bool) -> bool {
        let mirror = if native {
            self.arenas.get_native_mut(arena)
        } else {
            self.arenas.get_mut(arena)
        };
        mirror.unit.is_multiple_of(align.max(1))
    }

    /// Starts a call that names the arenas `named` (by its demands or pages): reads the arenas'
    /// bytes now, and brings the mirror of each arena named up to them.
    fn begin(&mut self, named: impl IntoIterator<Item = u32>) {
        self.arenas.begin(named);
    }

    /// The mirror of `arena`, lazily initialized and synchronized via [`ArenaTable`].
    fn mirror(&mut self, arena: u32) -> &mut Mirror {
        self.arenas.get_mut(arena)
    }

    fn mirror_mode(&mut self, arena: u32, native: bool) -> &mut Mirror {
        if native {
            self.arenas.get_native_mut(arena)
        } else {
            self.arenas.get_mut(arena)
        }
    }

    /// Whether an optional page is kept: a copy of bytes held elsewhere always, a recurrent
    /// state's copy at a multiple of the interval and at the request's last position.
    fn keeps_with(&self, demand: &Demand, pending: &impl Fn(RequestId) -> u32) -> bool {
        demand.copy_of.is_some()
            || demand.position.is_multiple_of(self.interval)
            || pending(demand.request.id()) == 0
    }

    fn keeps(&self, demand: &Demand) -> bool {
        demand.copy_of.is_some()
            || demand.position.is_multiple_of(self.interval)
            || demand.request.pending() == 0
    }

    fn migrate_unplaced(&mut self, unplaced: &[Demand], native: bool) -> Vec<Move> {
        let mut sizes: BTreeMap<(u32, u64), u64> = BTreeMap::new();
        for demand in unplaced.iter().filter(|demand| !demand.optional) {
            let size = aligned_size(demand.bytes, demand.align);
            if size > 0 && self.aligned(demand.arena, demand.align, native) {
                *sizes.entry((demand.arena, size)).or_default() += 1;
            }
        }

        let mut moves = Vec::new();
        let mut emptied: BTreeMap<u32, Vec<Range<usize>>> = BTreeMap::new();
        let mut ranking: Option<(u32, Windows)> = None;
        for ((arena, size), pages) in sizes {
            let mirror = self.mirror_mode(arena, native);
            let span = span_of(size, mirror.unit);
            let runs = pages.div_ceil(span as u64 * mirror.unit / size);
            let taken = emptied.entry(arena).or_default();
            if span == 1 && mirror.stuck() {
                return moves;
            }
            let current = matches!(&ranking, Some((ranked, windows)) if *ranked == arena && windows.span == span);
            if !current {
                ranking = Some((arena, Windows::new(mirror, span, taken)));
            }
            let Some((_, windows)) = ranking.as_mut() else {
                unreachable!("the ranking was just made");
            };
            for _ in 0..runs {
                let Some((window, moved)) = mirror.empty_window(windows) else {
                    return moves;
                };
                mirror.close(&moved);
                windows.take(&window);
                taken.push(window);
                moves.extend(moved);
            }
        }

        moves
    }

    fn room_impl(&mut self, sizes: &[Room], native: bool) -> Vec<Fit> {
        self.short.clear();

        let mut promised: Vec<(u32, Promised)> = Vec::new();
        let mut fits = Vec::with_capacity(sizes.len());
        for asked in sizes {
            let size = aligned_size(asked.bytes, asked.align);
            if size == 0 {
                fits.push(Fit {
                    now: asked.enough,
                    after_moves: asked.enough,
                });
                continue;
            }
            if !self.aligned(asked.arena, asked.align, native) {
                fits.push(Fit {
                    now: 0,
                    after_moves: 0,
                });
                continue;
            }
            let at = match promised.iter().position(|(arena, _)| *arena == asked.arena) {
                Some(at) => at,
                None => {
                    promised.push((asked.arena, Promised::default()));
                    promised.len() - 1
                }
            };
            let mirror = self.mirror_mode(asked.arena, native);
            let (fit, cells) =
                mirror.room_beside(size, asked.bytes, asked.enough, &mut promised[at].1);

            if fit.now < asked.enough && cells > 0 {
                let cells = usize::try_from(cells).unwrap_or(usize::MAX);
                self.short.push((asked.arena, size, asked.bytes, cells));
            }
            fits.push(fit);
        }

        fits
    }
}

// Reload reconstruction invariant: `Slabs` holds no durable state beyond what the host
// `BufferPool` already records. After a module reload or switchover, `ArenaTable<Mirror>` lazily
// adopts every held page via `allocator::held` on first arena reference, `fix()` restores pinned
// pages before migration, and `short` is recomputed on the next `room()` call.
impl hlse::Checkpointable for Slabs {}

impl Allocator for Slabs {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        self.begin(demands.iter().map(|demand| demand.arena));
        demands
            .iter()
            .map(|demand| {
                if demand.optional && !self.keeps(demand) {
                    return None;
                }

                // A page of no bytes is no page, and a page whose alignment does not divide the
                // arena's cells has no slot that starts aligned: neither takes a slot of any run.
                let size = aligned_size(demand.bytes, demand.align);
                if size == 0 || !self.aligned(demand.arena, demand.align, false) {
                    return None;
                }
                self.mirror(demand.arena)
                    .slot(size, demand.bytes, &(0..0), None)
            })
            .collect()
    }

    fn deallocate(&mut self, pages: &[Page]) {
        self.begin(pages.iter().map(|page| page.arena));
        for page in pages {
            self.mirror(page.arena).release(page);
        }
    }

    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
        self.begin(unplaced.iter().map(|demand| demand.arena));
        if unplaced.iter().all(|demand| demand.optional) {
            let budget = self.copy_budget;
            let no_mapped = BTreeMap::new();
            return self.compact_with_budget(budget, true, &no_mapped);
        }
        self.migrate_unplaced(unplaced, false)
    }

    fn room(&mut self, sizes: &[Room]) -> Vec<Fit> {
        self.begin(sizes.iter().map(|size| size.arena));
        self.room_impl(sizes, false)
    }

    fn fix(&mut self, pages: &[Page], fixed: bool) {
        self.begin(pages.iter().map(|page| page.arena));
        for page in pages {
            self.mirror(page.arena).fix(page, fixed);
        }
    }

    fn vacancy(&self, sizes: &[(u32, u64, u64)]) -> Vec<Vacancy> {
        sizes
            .iter()
            .map(|&(arena, bytes, align)| {
                // The mirror as the last call that named the arena left it: this call names
                // none, so it neither makes nor resizes one.
                let Some(mirror) = self.arenas.get(arena) else {
                    return Vacancy::default();
                };
                let size = aligned_size(bytes, align);
                let (span, slots) = if size == 0 {
                    (0, 0)
                } else {
                    let slots = mirror.class_of(size, bytes).map_or(0, |class| class.vacant);
                    (span_of(size, mirror.unit) as u64, slots)
                };
                Vacancy {
                    cells: mirror.unused as u64,
                    closing: mirror.closing as u64,
                    span,
                    slots,
                }
            })
            .collect()
    }

    /// An empty arena of the described bytes is cut into cells as [`Mirror`] cuts it
    /// ([`cell_of`] of its declared pages and granularity), and a run of each size takes the
    /// cells [`span_of`] states and holds the slots that fit them: the pages of a size fill
    /// `enough.div_ceil(slots)` runs, and the arena holds them when the runs of all its sizes
    /// take no more cells than it has. A size whose alignment does not divide the cell, or which
    /// takes no run, is held nowhere, as `allocate` places it nowhere.
    fn holds(&self, arenas: &[Arena], pages: &[Room]) -> bool {
        // Per arena described: the cell, the cells it has, and the cells the runs asked take.
        let mut taken: Vec<(u32, u64, u64, u64)> = Vec::new();
        for asked in pages {
            let size = aligned_size(asked.bytes, asked.align);
            if size == 0 || asked.enough == 0 {
                continue;
            }
            let at = match taken.iter().position(|&(arena, ..)| arena == asked.arena) {
                Some(at) => at,
                None => {
                    let Some(arena) = arenas.iter().find(|arena| arena.index == asked.arena) else {
                        return false;
                    };
                    let unit = cell_of(arena.pages.as_slice(), arena.granularity, arena.bytes);
                    if unit == 0 {
                        return false;
                    }
                    taken.push((asked.arena, unit, arena.bytes / unit, 0));
                    taken.len() - 1
                }
            };
            let unit = taken[at].1;
            if !unit.is_multiple_of(asked.align.max(1)) {
                return false;
            }
            let span = span_of(size, unit) as u64;
            if span == 0 {
                return false;
            }
            let slots = (span.saturating_mul(unit) / size).max(1);
            let cells = asked.enough.div_ceil(slots).saturating_mul(span);
            taken[at].3 = taken[at].3.saturating_add(cells);
        }
        taken.iter().all(|&(_, _, cells, used)| used <= cells)
    }
}

impl Slabs {
    /// Minimum byte capacity an arena with layout `arena` needs to place every page count in
    /// `pages` simultaneously under [`Slabs`]'s exact cell and run geometry (same `cell_of` and
    /// `span_of` rules as [`Allocator::holds`]). Distinct entries with the same aligned slot size
    /// share slab runs rather than double-counting partial cells.
    pub fn minimum_bytes(&self, arena: &Arena, pages: &[Room]) -> Option<u64> {
        let unit = cell_of(arena.pages.as_slice(), arena.granularity, arena.bytes);
        if unit == 0 {
            return None;
        }
        let mut by_slot: BTreeMap<u64, u64> = BTreeMap::new();
        for asked in pages {
            let size = aligned_size(asked.bytes, asked.align);
            if size == 0 || asked.enough == 0 {
                continue;
            }
            if !unit.is_multiple_of(asked.align.max(1)) {
                return None;
            }
            *by_slot.entry(size).or_insert(0) = by_slot
                .get(&size)
                .copied()
                .unwrap_or(0)
                .saturating_add(asked.enough);
        }
        let mut total_cells: u64 = 0;
        for (size, enough) in by_slot {
            let span = span_of(size, unit) as u64;
            if span == 0 {
                return None;
            }
            let slots = (span.saturating_mul(unit) / size).max(1);
            let cells = enough.div_ceil(slots).saturating_mul(span);
            total_cells = total_cells.saturating_add(cells);
        }
        Some(total_cells.saturating_mul(unit))
    }

    /// Background compaction and tail evacuation driven strictly by `copy_budget` bytes (`u64::MAX`
    /// for unbounded) and the caller's authoritative per-arena `mapped` ceiling table, with zero
    /// hardcoded cell or page caps.
    fn compact_with_budget(
        &mut self,
        copy_budget: u64,
        sync_wasm: bool,
        mapped_limits: &BTreeMap<u32, u64>,
    ) -> Vec<Move> {
        if sync_wasm {
            self.arenas.sync_all();
        }

        let mut moves = Vec::new();
        let mut rem_bytes = copy_budget;
        for (arena, size, bytes, cells) in std::mem::take(&mut self.short) {
            if rem_bytes == 0 {
                break;
            }
            let mirror = self.mirror_mode(arena, !sync_wasm);
            let (moved, bytes_used, _) = mirror.compact_bounded(size, bytes, cells, rem_bytes);
            rem_bytes = rem_bytes.saturating_sub(bytes_used);
            moves.extend(moved);
        }

        for mirror in self.arenas.iter_mut() {
            if rem_bytes == 0 {
                break;
            }
            let mapped = mapped_limits
                .get(&mirror.arena)
                .copied()
                .unwrap_or(u64::MAX);
            let (moved, bytes_used) = mirror.evacuate_tail(rem_bytes, mapped);
            rem_bytes = rem_bytes.saturating_sub(bytes_used);
            moves.extend(moved);
        }

        moves
    }
}
