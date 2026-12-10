//! Internal slab index structures: runs, cells, open-run max trees, window heap, and trial logs.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

use crate::arena::aligned_size;

use super::Mirror;

/// The units of `unit` bytes of the run of `size`-byte slots: the fewest, from those `size`
/// needs, whose bytes it divides to within 1/64, using overflow-safe `u128` arithmetic and
/// capping candidate total byte widths at `u64::MAX`.
pub(super) fn span_of(size: u64, unit: u64) -> usize {
    let size = u128::from(size.max(1));
    let unit = u128::from(unit.max(1));
    let least = size.div_ceil(unit);

    let chosen = (0u128..64)
        .filter_map(|delta| {
            let span = least.checked_add(delta)?;
            let bytes = span.checked_mul(unit)?;
            (bytes <= u128::from(u64::MAX)).then_some((span, bytes))
        })
        .find(|&(_, bytes)| (bytes % size) * 64 <= bytes)
        .map_or(least, |(span, _)| span);

    usize::try_from(chosen).unwrap_or(usize::MAX)
}

/// Greatest common divisor in `u128`, used to combine non-power-of-two page alignments without
/// risking overflow in `cell_of`.
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

/// The bytes of a cell of an arena whose page sizes are `pages` (`(bytes, align)` each) and whose
/// host-reported backing allocation granularity is `granularity`: the fewest slab quanta, from
/// those of the largest slot's run, whose bytes every slot (`aligned_size(bytes, align)`) divides
/// to within 1/64; one slab when the base states no page.
///
/// When `pages` has non-zero entries, the base slab quantum is bounded above by the largest
/// declared aligned slot size (`granularity` when `0 < granularity <= largest`, otherwise
/// `largest`) and rounded up so every declared page alignment divides each cell boundary. This
/// prevents a coarse physical VMM export/shrink granularity (e.g. 256 MiB) from inflating logical
/// slab cells to hundreds of MiB or GiB and starving coexistence or sub-granularity quotas. When
/// `pages` states no non-zero page, falls back to `granularity` when non-zero, or
/// `arena_bytes.max(1)` otherwise.
///
/// All arithmetic runs in `u128` bounded by `u64::MAX` (never wrapping to `0` or overflowing
/// 32-bit `usize` on `wasm32`) and tests at most 64 candidate multiples of the largest slot's run
/// (strictly `O(1)` in `granularity` and page size, keeping WASM fuel bounded).
pub(super) fn cell_of(pages: &[(u64, u64)], granularity: u64, arena_bytes: u64) -> u64 {
    let mut largest: Option<u64> = None;
    let mut max_align: u128 = 1;
    let mut lcm_align: Option<u128> = Some(1);
    for &(bytes, align) in pages {
        if bytes == 0 {
            continue;
        }
        let slot = aligned_size(bytes, align);
        largest = Some(largest.map_or(slot, |cur| cur.max(slot)));

        let align = u128::from(align.max(1));
        max_align = max_align.max(align);
        lcm_align = lcm_align
            .and_then(|acc| (acc / gcd_u128(acc, align)).checked_mul(align))
            .filter(|&value| value <= u128::from(u64::MAX));
    }

    let Some(largest) = largest else {
        return if granularity > 0 {
            granularity
        } else {
            arena_bytes.max(1)
        };
    };

    // Bound the logical slab quantum by `largest` so a coarse physical VMM handle granularity
    // never inflates logical cells above page scale, while keeping every cell boundary aligned
    // to every declared page alignment.
    let align_unit = lcm_align.unwrap_or(max_align);
    let raw_slab = u128::from(if granularity > 0 && granularity <= largest {
        granularity
    } else {
        largest
    });
    let slab = raw_slab
        .div_ceil(align_unit)
        .checked_mul(align_unit)
        .filter(|&bytes| bytes <= u128::from(u64::MAX))
        .unwrap_or(raw_slab);

    let largest = u128::from(largest);
    let min_span = largest.div_ceil(slab);

    // Find the smallest `u64`-fitting slab span for `largest` within 1/64 waste (at most 64 steps).
    let least_span = (0u128..64)
        .filter_map(|delta| {
            let span = min_span.checked_add(delta)?;
            let bytes = span.checked_mul(slab)?;
            (bytes <= u128::from(u64::MAX)).then_some((span, bytes))
        })
        .find(|&(_, bytes)| (bytes % largest) * 64 <= bytes)
        .map_or(min_span, |(span, _)| span);

    let Some(base_bytes) = least_span
        .checked_mul(slab)
        .filter(|&bytes| bytes <= u128::from(u64::MAX))
    else {
        return slab as u64;
    };

    // Every multiple `k * base_bytes` preserves `largest`'s <= 1/64 waste bound, and `k = 64`
    // guarantees `bytes >= 64 * largest >= 64 * size` for every declared page size, so at most 64
    // candidates are ever inspected regardless of `granularity`.
    let fits = |bytes: u128| {
        pages
            .iter()
            .filter(|&&(page_bytes, _)| page_bytes > 0)
            .all(|&(page_bytes, align)| {
                let size = u128::from(aligned_size(page_bytes, align).max(1));
                (bytes % size) * 64 <= bytes
            })
    };

    let chosen = (1u128..=64)
        .filter_map(|mult| {
            let bytes = base_bytes.checked_mul(mult)?;
            (bytes <= u128::from(u64::MAX)).then_some(bytes)
        })
        .find(|&bytes| fits(bytes))
        .unwrap_or(base_bytes);

    chosen as u64
}

/// One run of cells side by side holding slots of one size, as its first cell records it.
#[derive(Clone, Debug)]
pub(super) struct Run {
    /// The bytes of a slot.
    pub(super) size: u64,
    /// The bytes of each page its slots hold: at most `size`, which rounds them up to the pages'
    /// alignment. The base holds a page by these bytes, and refuses a move that names others.
    pub(super) bytes: u64,
    /// The mirror's class of the size ([`Mirror::classes`]).
    pub(super) class: usize,
    /// The cells of the run.
    pub(super) span: usize,
    /// The slots the run's bytes hold.
    pub(super) slots: u32,
    /// Bit `slot % 64` of word `slot / 64` is set while the slot holds a page.
    pub(super) used: Vec<u64>,
    /// The slots that hold a page.
    pub(super) live: u32,
    /// The moves of its pages a migration chose whose source the base has not yet given up:
    /// while any is in flight the run is closed, and no page takes its vacant slots, which its
    /// class does not count ([`Class::vacant`]), so its cells are free once the last one ends.
    pub(super) closing: u32,
    /// Whether this closed run's span is currently counted in [`Mirror::closing`] (only true for
    /// closing runs strictly within `0..mirror.end`, never for tail-evacuation runs past `end`).
    pub(super) closing_counted: bool,
    /// The moves in flight whose destination is one of its slots: while any is, the run is no
    /// migration's to empty, so a page never moves again before its last move ended.
    pub(super) arriving: u32,
    /// Bit `slot % 64` of word `slot / 64` is set while the slot holds a page the base states
    /// fixed ([`Allocator::fix`]): a page that holds it never moves, so neither do the run's
    /// other pages to empty its cells.
    pub(super) fixed_slots: Vec<u64>,
    /// The slots of `fixed_slots` set: while any is, the run is no window's or compaction's to
    /// empty, and its class does not count it among the runs a compaction may empty
    /// ([`Class::movable`]).
    pub(super) fixed: u32,
    /// The moves in flight out of the run (while it is closed) or into it (while moves arrive),
    /// by the slot here and the first byte of the move's other end: a closed run takes no move's
    /// destination and an arriving run is no window's to empty, so one run holds one kind. The
    /// base gives up the source of a move it carried out and the destination of one it did not,
    /// which ends the move at both runs ([`Mirror::release`]).
    pub(super) moves: Vec<(u32, u64)>,
}

impl Run {
    pub(super) fn new(size: u64, bytes: u64, span: usize, class: usize, unit: u64) -> Self {
        // A run of more slots than a `u32` counts leaves the rest of its bytes unused.
        let slots = u32::try_from(span as u64 * unit / size).unwrap_or(u32::MAX);

        Self {
            size,
            bytes,
            class,
            span,
            slots,
            used: vec![0; (slots as usize).div_ceil(64)],
            live: 0,
            fixed_slots: vec![0; (slots as usize).div_ceil(64)],
            fixed: 0,
            closing: 0,
            closing_counted: false,
            arriving: 0,
            moves: Vec::new(),
        }
    }

    /// Ends the move in flight whose end here is `slot`: the first byte of its other end.
    pub(super) fn end(&mut self, slot: u32) -> Option<u64> {
        let at = self.moves.iter().position(|&(held, _)| held == slot)?;

        Some(self.moves.swap_remove(at).1)
    }

    /// Whether `slot` already has a move in flight recorded on this run.
    pub(super) fn is_moving(&self, slot: u32) -> bool {
        self.moves.iter().any(|&(held, _)| held == slot)
    }

    pub(super) fn taken(&self, slot: u32) -> bool {
        self.used[(slot / 64) as usize] >> (slot % 64) & 1 == 1
    }

    /// Marks `slot` as holding a page, or as vacant.
    pub(super) fn set(&mut self, slot: u32, taken: bool) {
        let word = &mut self.used[(slot / 64) as usize];
        let bit = 1u64 << (slot % 64);
        if taken {
            *word |= bit;
            self.live += 1;
        } else {
            *word &= !bit;
            self.live -= 1;
        }
    }

    pub(super) fn is_fixed(&self, slot: u32) -> bool {
        self.fixed_slots[(slot / 64) as usize] >> (slot % 64) & 1 == 1
    }

    /// Marks the page at `slot` as fixed, or as movable again; returns whether that changed it.
    pub(super) fn set_fixed(&mut self, slot: u32, fixed: bool) -> bool {
        if self.is_fixed(slot) == fixed {
            return false;
        }
        let word = &mut self.fixed_slots[(slot / 64) as usize];
        let bit = 1u64 << (slot % 64);
        if fixed {
            *word |= bit;
            self.fixed += 1;
        } else {
            *word &= !bit;
            self.fixed -= 1;
        }
        true
    }

    /// The lowest slot that holds no page.
    pub(super) fn vacant(&self) -> Option<u32> {
        let (index, word) = self
            .used
            .iter()
            .enumerate()
            .find(|(_, word)| **word != u64::MAX)?;
        let slot = index as u32 * 64 + (!word).trailing_zeros();

        (slot < self.slots).then_some(slot)
    }

    /// The highest slot that holds a page, or `None` when the run is empty.
    pub(super) fn last_slot(&self) -> Option<u32> {
        let (index, &word) = self
            .used
            .iter()
            .enumerate()
            .rev()
            .find(|(_, word)| **word != 0)?;
        Some(index as u32 * 64 + (63 - word.leading_zeros()))
    }

    /// The slots that hold a page, lowest first.
    pub(super) fn pages(&self) -> impl Iterator<Item = u32> + '_ {
        self.used.iter().enumerate().flat_map(|(index, &word)| {
            let mut word = word;
            std::iter::from_fn(move || {
                if word == 0 {
                    return None;
                }
                let bit = word.trailing_zeros();
                word &= word - 1;
                Some(index as u32 * 64 + bit)
            })
        })
    }
}

#[derive(Clone, Debug)]
pub(super) enum Cell {
    Free,
    /// The first cell of a run.
    Head(Run),
    /// A later cell of the run that starts at cell `head`.
    Tail {
        head: usize,
    },
    /// A cell that `pages` pages the base held before the allocator named the arena overlap,
    /// pages no run holds: it takes no page until they all left.
    Held {
        pages: u32,
    },
}

/// The bits of word `word` of a cell bitset that lie in `range`.
pub(super) fn bits_in(word: usize, range: &Range<usize>) -> u64 {
    let (first, end) = (word * 64, word * 64 + 64);
    let (from, to) = (range.start.max(first), range.end.min(end));
    if from >= to {
        return 0;
    }

    let width = to - from;
    let ones = if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    ones << (from - first)
}

/// Bit `i` set where bits `i..i + span` of `word` are all set, within the word (`span <= 64`).
pub(super) fn starts_of(word: u64, span: usize) -> u64 {
    let mut starts = word;
    let mut covered = 1;
    while covered < span {
        let step = covered.min(span - covered);
        starts &= starts >> step;
        covered += step;
    }

    starts
}

/// What a migration's trial of a window changed in a mirror, in order.
#[derive(Clone, Copy, Debug)]
pub(super) enum Change {
    /// A run was made at this head from free cells.
    Made(usize),
    /// The slot of the run at this head took a page.
    Took(usize, u32),
}

/// The windows of `span` cells side by side a migration may empty in one arena, ranked by the
/// live bytes of the runs whose first cell lies inside each, then by the window's first cell:
/// the order a migration tries them in. A migration takes them from the ranking in that order,
/// so it judges only the windows ranked before the one it empties.
///
/// A window is filed in the ranking under its live bytes when it was last filed. A slot a trial
/// takes only raises a window's live bytes, and a trial undone lowers them back, so a window's
/// live bytes are never below the sum it is filed under: a window taken from the ranking filed
/// lower is filed again under its live bytes, and every window judged is then the one of the
/// fewest live bytes among those not yet judged.
///
/// A migration frees nothing, so a window it judged unable to be emptied without a trial
/// (a run crosses its edge, a held page keeps a cell, or its pages cannot all find a slot
/// outside it, [`Mirror::fits`]) stays so until the migration ends, and leaves the ranking for
/// good; a window whose trial failed is filed again for the next window the migration empties.
#[derive(Debug)]
pub(super) struct Windows {
    pub(super) span: usize,
    /// The live bytes of the window that starts at each cell; `None` for a window that overlaps
    /// one already taken in this migration.
    pub(super) sums: Vec<Option<u64>>,
    /// The windows by the sum each is filed under, then by first cell, the least first.
    pub(super) ranked: BinaryHeap<Reverse<(u64, usize)>>,
}

impl Windows {
    /// The windows of `mirror` of `span` cells that overlap none of `taken`.
    pub(super) fn new(mirror: &Mirror, span: usize, taken: &[Range<usize>]) -> Self {
        // A window past the arena's end frees no cell a page may take.
        let count = mirror.end.min(mirror.cells.len());
        let mut windows = Self {
            span,
            sums: Vec::new(),
            ranked: BinaryHeap::new(),
        };
        let Some(last) = count.checked_sub(span) else {
            return windows;
        };

        // The live bytes counted at each run's first cell, summed over each window by a sliding
        // sum.
        let live: Vec<u64> = (0..count).map(|index| mirror.live(index)).collect();
        let mut sum: u64 = live[..span].iter().sum();
        let mut ranked = Vec::with_capacity(last + 1);
        for first in 0..=last {
            if first > 0 {
                sum = sum - live[first - 1] + live[first + span - 1];
            }
            let apart = taken
                .iter()
                .all(|window| first + span <= window.start || first >= window.end);
            windows.sums.push(apart.then_some(sum));
            if apart {
                ranked.push(Reverse((sum, first)));
            }
        }
        // A heap made of them at once, without sorting them.
        windows.ranked = BinaryHeap::from(ranked);

        windows
    }

    /// The run whose first cell is `head` holds `bytes` more live bytes, or fewer; the windows
    /// that hold it stay filed where they are.
    pub(super) fn adjust(&mut self, head: usize, bytes: u64, grew: bool) {
        let firsts = head.saturating_sub(self.span - 1)..(head + 1).min(self.sums.len());
        for first in firsts {
            if let Some(sum) = &mut self.sums[first] {
                *sum = if grew { *sum + bytes } else { *sum - bytes };
            }
        }
    }

    /// The window of the fewest live bytes not yet judged, by its filed sum and first cell, or
    /// none; windows taken leave the ranking as they come.
    pub(super) fn next(&mut self) -> Option<(u64, usize)> {
        loop {
            let Reverse((filed, first)) = self.ranked.pop()?;
            match self.sums[first] {
                None => continue,
                Some(sum) if sum != filed => self.ranked.push(Reverse((sum, first))),
                Some(_) => return Some((filed, first)),
            }
        }
    }

    /// `window` is taken: no window that overlaps it is tried again.
    pub(super) fn take(&mut self, window: &Range<usize>) {
        let firsts = window.start.saturating_sub(self.span - 1)..window.end.min(self.sums.len());
        for first in firsts {
            self.sums[first] = None;
        }
    }
}

/// A migration's trial of a window: the changes it made, and the ranking its taken slots keep
/// current.
pub(super) struct Trial<'a> {
    pub(super) changes: Vec<Change>,
    pub(super) windows: &'a mut Windows,
}

/// The runs of one size that have a vacant slot, as a tree of maxima over the arena's cells:
/// leaf `head` holds `live << 32 | head` while the run whose first cell is `head` has `live`
/// live slots and a vacant one, and 0 otherwise, and every node the larger of its two children.
/// The largest key is the fullest run, ties to the highest first cell; the fullest run outside
/// a range of cells is the larger of two range maxima; and a run's change rewrites one path.
#[derive(Debug)]
pub(super) struct Open {
    /// The leaves: the arena's cells rounded up to a power of two.
    pub(super) leaves: usize,
    /// Node 1 is the root, node `i`'s children are `2i` and `2i + 1`, leaf `head` is node
    /// `leaves + head`.
    pub(super) nodes: Vec<u64>,
}

impl Open {
    pub(super) fn new(cells: usize) -> Self {
        let leaves = cells.next_power_of_two();

        Self {
            leaves,
            nodes: vec![0; 2 * leaves],
        }
    }

    /// The tree over at least `cells` cells, its runs' keys as they are: an arena that grew.
    pub(super) fn grown(&self, cells: usize) -> Self {
        let leaves = cells.next_power_of_two().max(self.leaves);
        let mut nodes = vec![0; 2 * leaves];
        nodes[leaves..leaves + self.leaves].copy_from_slice(&self.nodes[self.leaves..]);
        for node in (1..leaves).rev() {
            nodes[node] = nodes[2 * node].max(nodes[2 * node + 1]);
        }
        Self { leaves, nodes }
    }

    /// The run at `head` has `live` live slots of `slots`: open while some are live and some
    /// vacant.
    pub(super) fn set(&mut self, head: usize, live: u32, slots: u32) {
        let key = if live > 0 && live < slots {
            u64::from(live) << 32 | head as u64
        } else {
            0
        };

        // A node whose maximum stays leaves every node above it as it was.
        let mut node = self.leaves + head;
        self.nodes[node] = key;
        while node > 1 {
            node /= 2;
            let max = self.nodes[2 * node].max(self.nodes[2 * node + 1]);
            if self.nodes[node] == max {
                break;
            }
            self.nodes[node] = max;
        }
    }

    /// The largest key of the leaves `range`.
    pub(super) fn max_in(&self, range: Range<usize>) -> u64 {
        let (mut low, mut high) = (self.leaves + range.start, self.leaves + range.end);
        let mut max = 0;
        while low < high {
            if low % 2 == 1 {
                max = max.max(self.nodes[low]);
                low += 1;
            }
            if high % 2 == 1 {
                high -= 1;
                max = max.max(self.nodes[high]);
            }
            low /= 2;
            high /= 2;
        }

        max
    }

    /// The first cell of the fullest run whose `span` cells lie outside `skip` and before slab
    /// `end`, the arena's end.
    pub(super) fn fullest(&self, span: usize, skip: &Range<usize>, end: usize) -> Option<usize> {
        let head = |key: u64| (key > 0).then_some((key & u64::from(u32::MAX)) as usize);

        // The heads of the runs that end by `end`.
        let limit = (end + 1).saturating_sub(span).min(self.leaves);

        // The fullest run of all, unless it overlaps `skip` or reaches past the end.
        let root = self.nodes[1];
        let outside = |head: usize| head < limit && (head + span <= skip.start || head >= skip.end);
        if head(root).is_none_or(outside) {
            return head(root);
        }

        let below = (skip.start + 1).saturating_sub(span).min(limit);
        let above = skip.end.min(limit);
        head(self.max_in(0..below).max(self.max_in(above..limit)))
    }
}

/// The runs of one slot size and page size in an arena.
#[derive(Debug)]
pub(super) struct Class {
    pub(super) size: u64,
    /// The bytes of each page its runs hold ([`Run::bytes`]).
    pub(super) bytes: u64,
    /// The cells and slots of a run of the size.
    pub(super) span: usize,
    pub(super) slots: u32,
    /// The open runs with a vacant slot.
    pub(super) open: Open,
    /// The vacant slots of all the open runs ([`Mirror::counted`]).
    pub(super) vacant: u64,
    /// The runs among those counted ([`Mirror::counted`]) that hold no fixed page
    /// ([`Run::fixed`]): the most a compaction may empty, whatever the vacant slots.
    pub(super) movable: u64,
    /// Total live pages currently held across all runs of this class (including runs past `end`),
    /// so querying the largest live page byte size in an arena is O(|classes|).
    pub(super) live_pages: u64,
}

impl Class {
    /// The one-cell runs of the class a compaction can empty: each run emptied gives its live
    /// pages to vacant slots of other runs and takes its own vacant slots out of the class's, so
    /// it costs the class a run's slots whatever its live pages, and the class gives as many
    /// runs as its vacant slots fill, of the runs that hold no fixed page. A fixed page's run
    /// keeps its vacant slots among the class's: a moved page may take them.
    pub(super) fn compactable(&self) -> u64 {
        if self.span != 1 {
            return 0;
        }

        (self.vacant / u64::from(self.slots.max(1))).min(self.movable)
    }
}

/// The places of one arena that the sizes a `room` call already answered counted: the call's
/// answers hold together, so a place counted for one size is not counted again for another.
/// Pages of every size take whole cells, and a vacant slot a compaction fills with a moved page
/// is not also a slot for a new page of its size.
#[derive(Default)]
pub(super) struct Promised {
    /// Free cells counted as runs of a size.
    pub(super) free: u64,
    /// Cells of closed runs counted as runs of a size.
    pub(super) closing: u64,
    /// Vacant slots counted, by slot size and page bytes: taken by new pages of the size, or by
    /// the live pages a compaction counted for another size moves in.
    pub(super) vacant: Vec<((u64, u64), u64)>,
    /// Runs a compaction counted for a size as emptied, by the slot size and page bytes of the
    /// class they belong to: no other size counts them again ([`Class::movable`]).
    pub(super) emptied: Vec<((u64, u64), u64)>,
}

impl Promised {
    pub(super) fn vacant(&self, size: u64, bytes: u64) -> u64 {
        self.vacant
            .iter()
            .find(|(class, _)| *class == (size, bytes))
            .map_or(0, |&(_, slots)| slots)
    }

    pub(super) fn take_vacant(&mut self, size: u64, bytes: u64, slots: u64) {
        Self::take(&mut self.vacant, size, bytes, slots);
    }

    pub(super) fn emptied(&self, size: u64, bytes: u64) -> u64 {
        self.emptied
            .iter()
            .find(|(class, _)| *class == (size, bytes))
            .map_or(0, |&(_, runs)| runs)
    }

    pub(super) fn take_emptied(&mut self, size: u64, bytes: u64, runs: u64) {
        Self::take(&mut self.emptied, size, bytes, runs);
    }

    /// Adds `count` to the entry of class `(size, bytes)` in `counts`.
    pub(super) fn take(counts: &mut Vec<((u64, u64), u64)>, size: u64, bytes: u64, count: u64) {
        match counts.iter_mut().find(|(class, _)| *class == (size, bytes)) {
            Some((_, taken)) => *taken = taken.saturating_add(count),
            None => counts.push(((size, bytes), count)),
        }
    }
}
