//! Slab compaction, window evacuation, trial rollback, and in-flight move tracking for [`Mirror`].

use std::cmp::Reverse;
use std::ops::Range;

use hlse::allocator::{Location, Move, Page};

use super::Mirror;
use super::index::{Cell, Change, Trial, Windows, bits_in, span_of};

impl Mirror {
    /// Undoes what a trial changed, last change first.
    pub(super) fn undo(&mut self, trial: Trial<'_>) {
        for change in trial.changes.into_iter().rev() {
            match change {
                Change::Took(head, slot) => {
                    let size = self.run_at(head).size;
                    self.mark(head, slot, false);
                    trial.windows.adjust(head, size, false);
                }
                Change::Made(head) => self.unmake(head),
            }
        }
    }

    /// The pages of the runs inside `window`, as the base holds them, each with the bytes of its
    /// slot; `None` when a run crosses its edge, or a held page keeps a cell of it, so the window
    /// cannot be emptied by moving whole pages out, or a run of it is closed, whose pages move
    /// already, or holds a fixed page, which the base refuses to move.
    pub(super) fn pages_in(&self, window: &Range<usize>) -> Option<Vec<(Page, u64)>> {
        let mut pages = Vec::new();
        for index in window.clone() {
            if self.is_fenced_cell(index) || matches!(self.cells[index], Cell::Held { .. }) {
                return None;
            }
            let Some(run) = self.run(index) else {
                continue;
            };
            if run.start < window.start || run.end > window.end {
                return None;
            }
            if let Cell::Head(run) = &self.cells[index] {
                if run.closing > 0 || run.arriving > 0 || run.fixed > 0 {
                    return None;
                }
                pages.extend(run.pages().map(|slot| {
                    let page = Page {
                        arena: self.arena,
                        offset: index as u64 * self.unit + u64::from(slot) * run.size,
                        bytes: run.bytes,
                    };
                    (page, run.size)
                }));
            }
        }

        Some(pages)
    }

    /// Whether the pages of `window` all find a slot of their size outside it, when that can be
    /// told without a trial: `None` when a run crosses the window's edge, a held page keeps a
    /// cell of it, or a run of it is closed or holds a fixed page (the window cannot be emptied,
    /// as [`Self::pages_in`] states); `Some(None)` when only a trial tells (new runs of more than
    /// one span that the free cells outside could each hold apart but not together).
    ///
    /// A page takes a vacant slot of an open run of its size outside the window, else makes a
    /// run of its size in the lowest free cells outside it, which then serves the pages of its
    /// size after it. So each size needs one new run for every run's slots of its pages beyond
    /// its vacant slots outside the window, whatever their order. New runs of one span take the
    /// free windows of that span outside the window lowest first, `gap / span` of each gap of free
    /// cells side by side, so the trial fails exactly when they exceed those windows. New runs of
    /// several spans fail whenever their cells exceed the free cells outside, or one span's runs
    /// exceed its windows; otherwise their order decides, and the trial judges them.
    ///
    /// The judgement walks the window's cells and, for runs wider than a cell, the free bitset
    /// once per span: a migration judges its windows within its items' fuel, where a trial would
    /// search the bitset once per page.
    pub(super) fn fits(&self, window: &Range<usize>) -> Option<Option<bool>> {
        // Each class inside the window: its pages, its vacant slots there, a run's slots and its
        // span, sized dynamically from the arena's actual class count.
        let mut inside: Vec<(usize, u64, u64, u32, usize)> = Vec::with_capacity(self.classes.len());
        let mut unused = 0;
        for index in window.clone() {
            if self.is_fenced_cell(index) {
                return None;
            }
            match &self.cells[index] {
                Cell::Free => unused += 1,
                Cell::Held { .. } => return None,
                Cell::Tail { head } => {
                    if *head < window.start {
                        return None;
                    }
                }
                Cell::Head(run) => {
                    if index + run.span > window.end
                        || run.closing > 0
                        || run.arriving > 0
                        || run.fixed > 0
                    {
                        return None;
                    }
                    let vacant = u64::from(run.slots - run.live);
                    match inside.iter_mut().find(|(class, ..)| *class == run.class) {
                        Some((_, pages, slots, ..)) => {
                            *pages += u64::from(run.live);
                            *slots += vacant;
                        }
                        None => {
                            inside.push((
                                run.class,
                                u64::from(run.live),
                                vacant,
                                run.slots,
                                run.span,
                            ));
                        }
                    }
                }
            }
        }

        // The new runs each span needs, by span, and the cells they take.
        let mut needed: Vec<(usize, u64)> = Vec::with_capacity(inside.len());
        let mut cells: u64 = 0;
        for &(class, pages, vacant, slots, span) in &inside {
            let outside = self.classes[class].vacant - vacant;
            let runs = pages.saturating_sub(outside).div_ceil(u64::from(slots));
            if runs == 0 {
                continue;
            }
            cells = cells.saturating_add(runs.saturating_mul(span as u64));
            match needed.iter_mut().find(|(known, _)| *known == span) {
                Some((_, count)) => *count += runs,
                None => needed.push((span, runs)),
            }
        }
        if cells > (self.unused - unused) as u64 {
            return Some(Some(false));
        }
        for &(span, runs) in &needed {
            if span > 1 && self.free_windows(span, window, runs) < runs {
                return Some(Some(false));
            }
        }

        Some((needed.len() <= 1).then_some(true))
    }

    /// The windows of `span` free cells side by side outside `skip` that do not overlap, `gap /
    /// span` of each run of free cells, counted up to `enough`: the new runs of `span` cells that
    /// [`Self::first_free`] makes there one after another. One walk of the free bitset, a word at
    /// a time where a word is all free or all taken.
    pub(super) fn free_windows(&self, span: usize, skip: &Range<usize>, enough: u64) -> u64 {
        if span == 0 || span >= self.short {
            return 0;
        }

        // `carried`: the free cells side by side that end where the walk is.
        let mut windows: u64 = 0;
        let mut carried = 0usize;
        for (index, &word) in self.free.iter().enumerate() {
            let word = word & !bits_in(index, skip);
            match word {
                u64::MAX => carried += 64,
                0 => {
                    windows += (carried / span) as u64;
                    carried = 0;
                }
                _ => {
                    for bit in 0..64 {
                        if word >> bit & 1 == 1 {
                            carried += 1;
                        } else {
                            windows += (carried / span) as u64;
                            carried = 0;
                        }
                    }
                }
            }
            if windows >= enough {
                return windows;
            }
        }

        windows + (carried / span) as u64
    }

    /// Whether no window of one cell can be emptied, which a walk of the windows would judge
    /// every window to learn. Such a window that is no run's is skipped, and one that holds a
    /// one-cell run fits exactly when a free cell, or a run's worth of slots of its size, is
    /// vacant outside it ([`Self::fits`]): with no free cell and no one-cell size whose vacant
    /// slots fill a run, none fits.
    pub(super) fn stuck(&self) -> bool {
        self.unused == 0
            && self
                .classes
                .iter()
                .all(|class| class.span != 1 || class.vacant < u64::from(class.slots))
    }

    /// Empties the window of `windows` that holds the fewest live bytes, by moving its pages to
    /// free slots of their sizes outside it; `None` when no window can be emptied.
    pub(super) fn empty_window(
        &mut self,
        windows: &mut Windows,
    ) -> Option<(Range<usize>, Vec<Move>)> {
        let span = windows.span;
        if span == 1 && self.stuck() {
            return None;
        }

        // The windows whose trial failed, which stay candidates of the next window emptied.
        let mut failed = Vec::new();
        let emptied = loop {
            let Some(ranked) = windows.next() else {
                break None;
            };
            let window = ranked.1..ranked.1 + span;
            let fits = match self.fits(&window) {
                None | Some(Some(false)) => continue,
                Some(fits) => fits,
            };
            let Some(pages) = self.pages_in(&window) else {
                continue;
            };

            // Every page to a slot outside the window; a window whose pages do not all find
            // one leaves the mirror as it was.
            let mut trial = Trial {
                changes: Vec::new(),
                windows: &mut *windows,
            };
            let mut moves: Vec<Move> = Vec::with_capacity(pages.len());
            for (page, size) in &pages {
                let Some(offset) = self.slot(*size, page.bytes, &window, Some(&mut trial)) else {
                    break;
                };
                moves.push(Move {
                    page: *page,
                    to: Location::Page(Page { offset, ..*page }),
                });
            }
            if moves.len() == pages.len() {
                break Some((window, moves));
            }
            debug_assert!(
                fits.is_none(),
                "a window judged to fit has its trial succeed"
            );
            self.undo(trial);
            failed.push(Reverse(ranked));
        };
        windows.ranked.extend(failed);

        emptied
    }

    /// Starts emptying, for pages of `size`-byte slots holding `bytes`, at most `cells` one-cell
    /// runs of other sizes that hold no fixed page, the runs of the fewest live pages first,
    /// bounded by `max_bytes` of total copied data (`u64::MAX` for unbounded). Always allows at
    /// least one run of forward progress when `cells > 0` and `max_bytes > 0` so a single cell
    /// larger than `max_bytes` never deadlocks. Returns `(moves, bytes_moved, runs_closed)`.
    pub(super) fn compact_bounded(
        &mut self,
        size: u64,
        bytes: u64,
        cells: usize,
        max_bytes: u64,
    ) -> (Vec<Move>, u64, usize) {
        if cells == 0 || max_bytes == 0 {
            return (Vec::new(), 0, 0);
        }
        let mut candidates: Vec<(u32, usize)> = self.cells[..self.end.min(self.cells.len())]
            .iter()
            .enumerate()
            .filter_map(|(head, cell)| match cell {
                Cell::Head(run)
                    if run.span == 1
                        && run.closing == 0
                        && run.arriving == 0
                        && run.fixed == 0
                        && run.live > 0
                        && (run.size, run.bytes) != (size, bytes) =>
                {
                    Some((run.live, head))
                }
                _ => None,
            })
            .collect();
        candidates.sort_unstable();

        let mut moves = Vec::new();
        let mut closed = 0;
        let mut moved_bytes = 0u64;
        for (_, head) in candidates {
            if closed == cells || moved_bytes >= max_bytes {
                break;
            }
            // The run's live pages find vacant slots outside it exactly when its class's vacant
            // slots, its own among them, fill a run: the earlier runs closed took theirs out.
            let (class, slots, live, page_bytes) = {
                let run = self.run_at(head);
                (run.class, run.slots, run.live as usize, run.bytes)
            };
            if self.classes[class].vacant < u64::from(slots) {
                continue;
            }
            let run_bytes = (live as u64).saturating_mul(page_bytes);
            if moved_bytes.saturating_add(run_bytes) > max_bytes && !moves.is_empty() {
                continue;
            }
            let window = head..head + 1;
            let Some(pages) = self.pages_in(&window) else {
                continue;
            };

            let mut chosen = Vec::with_capacity(pages.len());
            for (page, size) in pages {
                let Some(offset) = self.slot(size, page.bytes, &window, None) else {
                    break;
                };
                chosen.push(Move {
                    page,
                    to: Location::Page(Page { offset, ..page }),
                });
            }
            self.close(&chosen);
            moved_bytes = moved_bytes.saturating_add(
                chosen
                    .iter()
                    .fold(0u64, |acc, mv| acc.saturating_add(mv.page.bytes)),
            );
            moves.extend(chosen);
            closed += 1;
        }

        (moves, moved_bytes, closed)
    }

    /// Evacuates movable pages in `(self.limit_bytes, mapped]` (a lowered arena bound within the
    /// physically mapped ceiling) into free or open slots strictly below `self.end`, highest cells
    /// first so the arena's reach shrinks monotonically toward `self.limit_bytes`, bounded solely
    /// by `max_bytes` (`u64::MAX` for unbounded).
    ///
    /// Unlike whole-cell steady-state compaction, a tail run past `end` with a partial wave of
    /// moves already in flight (`run.closing > 0`) continues streaming its remaining un-moving,
    /// unfixed slots whenever new room appears below `end`. When a tail class has `avail == 0`
    /// below `end`, compacts partially-vacant runs of other one-cell classes below `end` to create
    /// whole free cells so cross-class fragmentation cannot deadlock tail shrinking.
    pub(super) fn evacuate_tail(&mut self, max_bytes: u64, mapped: u64) -> (Vec<Move>, u64) {
        if max_bytes == 0 || self.limit_bytes >= mapped {
            return (Vec::new(), 0);
        }
        let mapped_cells = if mapped == u64::MAX {
            self.cells.len()
        } else {
            usize::try_from(mapped.div_ceil(self.unit))
                .unwrap_or(usize::MAX)
                .min(self.cells.len())
        };
        if mapped_cells <= self.end {
            return (Vec::new(), 0);
        }
        let mut heads: Vec<usize> = Vec::new();
        for index in (self.end..mapped_cells).rev() {
            let Some(run) = self.run(index) else {
                continue;
            };
            let head = run.start;
            if heads.last() != Some(&head) {
                heads.push(head);
            }
        }

        let mut moves = Vec::new();
        let mut moved_bytes = 0u64;
        // One-cell tail classes blocked by zero room below `end`: `(size, bytes, needed_cells)`.
        let mut blocked: Vec<(u64, u64, usize)> = Vec::new();
        for head in heads {
            if moved_bytes >= max_bytes {
                break;
            }
            let (span, size, bytes, slots, pages) = {
                let run = self.run_at(head);
                if run.arriving > 0 || run.live == 0 {
                    continue;
                }
                let pages: Vec<Page> = run
                    .pages()
                    .filter(|&slot| !run.is_fixed(slot) && !run.is_moving(slot))
                    .map(|slot| Page {
                        arena: self.arena,
                        offset: head as u64 * self.unit + u64::from(slot) * run.size,
                        bytes: run.bytes,
                    })
                    .filter(|page| page.end() > self.limit_bytes && page.end() <= mapped)
                    .collect();
                (run.span, run.size, run.bytes, run.slots.max(1), pages)
            };
            if pages.is_empty() {
                continue;
            }
            let rem_bytes = max_bytes.saturating_sub(moved_bytes);
            let max_by_bytes = rem_bytes.checked_div(bytes).map_or(pages.len(), |n| {
                usize::try_from(n)
                    .unwrap_or(usize::MAX)
                    .max(usize::from(moves.is_empty()))
            });
            let take_cap = pages.len().min(max_by_bytes);
            if take_cap == 0 {
                continue;
            }
            let avail = self.placeable(size, bytes, take_cap as u64) as usize;
            if avail == 0 {
                if span == 1 {
                    let needed = pages.len().div_ceil(slots as usize);
                    match blocked
                        .iter_mut()
                        .find(|(s, b, _)| *s == size && *b == bytes)
                    {
                        Some((_, _, count)) => {
                            *count = count.saturating_add(needed);
                        }
                        None => blocked.push((size, bytes, needed)),
                    }
                }
                continue;
            }
            let window = head..head + span;
            // Move highest-offset tail pages first so each step monotonically reduces `reach`.
            let mut chosen = Vec::with_capacity(avail.min(pages.len()));
            for page in pages.into_iter().rev().take(avail) {
                let Some(offset) = self.slot(size, page.bytes, &window, None) else {
                    break;
                };
                chosen.push(Move {
                    page,
                    to: Location::Page(Page { offset, ..page }),
                });
            }
            if !chosen.is_empty() {
                let batch_bytes = chosen
                    .iter()
                    .fold(0u64, |acc, mv| acc.saturating_add(mv.page.bytes));
                self.close(&chosen);
                moved_bytes = moved_bytes.saturating_add(batch_bytes);
                moves.extend(chosen);
            }
        }

        // Cross-class deadlock breaker: when any highest-offset one-cell tail class could not
        // place even a single page below `end`, compact partially-vacant runs of other one-cell
        // classes below `end` within remaining `max_bytes` to create whole free cells.
        for (size, bytes, needed_cells) in blocked {
            if moved_bytes >= max_bytes {
                break;
            }
            if span_of(size, self.unit) != 1 {
                continue;
            }
            let rem_bytes = max_bytes.saturating_sub(moved_bytes);
            let (compacted, batch_bytes, _) =
                self.compact_bounded(size, bytes, needed_cells, rem_bytes);
            if !compacted.is_empty() {
                moved_bytes = moved_bytes.saturating_add(batch_bytes);
                moves.extend(compacted);
            }
        }

        (moves, moved_bytes)
    }

    /// Records `moves`, which a migration chose, as in flight: the run of each source is closed
    /// ([`Run::closing`]) until the base gave up one end of each of them ([`Self::release`]), and
    /// the run of each destination counts it arriving ([`Run::arriving`]). Pinned endpoints (off
    /// the slab cell grid) are tracked symmetrically in [`Self::pinned_moves`].
    pub(super) fn close(&mut self, moves: &[Move]) {
        for chosen in moves {
            let Location::Page(to) = chosen.to else {
                continue;
            };
            if let Some((head, slot)) = self.slot_at(chosen.page.offset) {
                if self.run_at(head).closing == 0 {
                    // The run's vacant slots leave its class's, and it leaves the open runs. Only
                    // a run inside `[0, self.end)` and outside any hole fence counts toward
                    // `self.closing`; tail-evacuation runs past `self.end` free cells outside the
                    // quota and must not inflate `room()`.
                    let inside = self.cell_inside(head, self.run_at(head).span);
                    if self.counted(head) {
                        self.count(head, false);
                    }
                    if inside {
                        self.closing += self.run_at(head).span;
                    }
                    if let Cell::Head(run) = &mut self.cells[head] {
                        run.closing_counted = inside;
                    }
                }
                if let Cell::Head(run) = &mut self.cells[head] {
                    run.closing += 1;
                    run.moves.push((slot, to.offset));
                }
            } else if self.pinned.contains_key(&chosen.page.offset) {
                self.pinned_moves
                    .insert(chosen.page.offset, (to.offset, true));
            } else {
                continue;
            }

            if let Some((head, slot)) = self.slot_at(to.offset) {
                if let Cell::Head(run) = &mut self.cells[head] {
                    run.arriving += 1;
                    run.moves.push((slot, chosen.page.offset));
                }
            } else if self.pinned.contains_key(&to.offset) {
                self.pinned_moves
                    .insert(to.offset, (chosen.page.offset, false));
            }
        }
    }

    /// The first cell of the run that holds the byte at `offset`, and the slot of it there.
    pub(super) fn slot_at(&self, offset: u64) -> Option<(usize, u32)> {
        let head = self.run((offset / self.unit) as usize)?.start;
        let slot = (offset - head as u64 * self.unit) / self.run_at(head).size;

        Some((head, slot as u32))
    }

    /// The base gave up the page at `offset`, an end of a move in flight when its run's moves
    /// (or [`Self::pinned_moves`]) name it: the move ends at both ends. The base gives up the
    /// source of a move it carried out and the destination of one it did not, so a closed run's
    /// page is a source and an arriving run's a destination.
    pub(super) fn end_move(&mut self, offset: u64) {
        if let Some((other, source)) = self.pinned_moves.remove(&offset) {
            if self.pinned_moves.remove(&other).is_some() {
                return;
            }
            if let Some((far, slot)) = self.slot_at(other) {
                let ended = {
                    let Cell::Head(run) = &mut self.cells[far] else {
                        unreachable!("a run starts at its head");
                    };
                    if run.end(slot).is_some() {
                        if source {
                            run.arriving -= 1;
                        }
                        true
                    } else {
                        false
                    }
                };
                if ended && !source {
                    self.ended(far);
                }
            }
            return;
        }
        let Some((head, slot)) = self.slot_at(offset) else {
            return;
        };
        let Cell::Head(run) = &mut self.cells[head] else {
            unreachable!("a run starts at its head");
        };
        let source = run.closing > 0;
        if run.closing == 0 && run.arriving == 0 {
            return;
        }
        let Some(other) = run.end(slot) else {
            return;
        };
        if !source {
            run.arriving -= 1;
        }

        let ended = if self.pinned_moves.remove(&other).is_some() {
            None
        } else {
            self.slot_at(other).and_then(|(far, slot)| {
                let Cell::Head(run) = &mut self.cells[far] else {
                    unreachable!("a run starts at its head");
                };
                run.end(slot)?;
                if source {
                    run.arriving -= 1;
                }
                Some(far)
            })
        };
        // The source's run counts the move closing until now.
        match (source, ended) {
            (true, _) => self.ended(head),
            (false, Some(far)) => self.ended(far),
            (false, None) => {}
        }
    }

    /// Whether the run at `head` counts among its class's open runs: no move of it is in flight,
    /// it lies before the end, and it overlaps no hole fence.
    pub(super) fn counted(&self, head: usize) -> bool {
        let run = self.run_at(head);
        run.closing == 0 && self.cell_inside(head, run.span)
    }

    /// Enters the run at `head` among its class's open runs, its vacant slots its class's and,
    /// when it holds no fixed page, among the runs a compaction may empty; or takes it out of
    /// them.
    pub(super) fn count(&mut self, head: usize, counted: bool) {
        let run = self.run_at(head);
        let (class, vacant, live, slots) = (run.class, run.slots - run.live, run.live, run.slots);
        let movable = u64::from(run.fixed == 0);
        let class = &mut self.classes[class];
        if counted {
            class.vacant += u64::from(vacant);
            class.movable += movable;
            class.open.set(head, live, slots);
        } else {
            class.vacant -= u64::from(vacant);
            class.movable -= movable;
            class.open.set(head, 0, slots);
        }
    }

    /// One move out of the run at `head` ended: the run opens again once none is in flight, its
    /// vacant slots its class's again.
    pub(super) fn ended(&mut self, head: usize) {
        let Cell::Head(run) = &mut self.cells[head] else {
            unreachable!("a run starts at its head");
        };
        run.closing -= 1;
        if run.closing == 0 {
            if run.closing_counted {
                self.closing -= run.span;
                run.closing_counted = false;
            }
            if self.counted(head) {
                self.count(head, true);
            }
        }
    }
}
