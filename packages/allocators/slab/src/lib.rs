//! Slabs: an allocator that cuts each arena into cells of whole 2 MiB slabs and gives each run of
//! cells pages of one size (Bonwick's slab allocator, 1994).
//!
//! An arena's cell is the fewest slabs side by side, from those its largest page's slot needs,
//! whose bytes every page slot of the arena ([`Arena::pages`]) divides to within 1/64. A run of
//! every size the arena states is one cell, so no size wastes more than 1/64 of its run, and a
//! cell the pages of any size left is a place for a run of every size: room for one size never
//! waits on runs of another size whose spans cross its window. A size the base did not state
//! takes the fewest cells it divides to within 1/64. An arena whose pages the base does not state
//! has cells of one slab. The bytes past the arena's last whole cell take no page.
//!
//! A page takes a slot of a run that holds pages of its size, the fullest open run first, so
//! partly used runs fill before free cells are taken. A slot is the page's bytes rounded up to its
//! alignment and a run starts at a cell, so every slot starts at a multiple of an alignment that
//! divides the arena's cell bytes: every power of two up to a slab, as the engine states its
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
//! nothing unplaced empties cells for them, at most [`COMPACTION_CELLS`] a call. A run being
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
//! ([`allocator::held`]): a page that lies where a run of its size would hold it joins that run,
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
//! ([`allocator::GRANULARITY`], one per slab, so at least one per cell). The base gives that fuel
//! to the first call that names an arena at its bytes, so each call brings the index of every
//! arena it names up to date before anything else, whether or not it then places there. Through
//! the built-in packages' module a call that rebuilds them over 16,385 cells of three page sizes
//! takes about 7.1 million instructions, some 430 a cell, far within a granule's share of a
//! call's fuel.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;

use hlse::allocator::{self, Allocator, Arena, Demand, Fit, Location, Move, Page, Room, Vacancy};

/// Bytes of a slab: the driver's allocation granularity on Hopper and Blackwell, so a slab is
/// also the quantum the arena grows and shrinks by when the device's quota changes, and the
/// granule a call is given fuel for the arena's indexes by. A cell is a whole number of slabs.
pub const SLAB: u64 = allocator::GRANULARITY;

/// The most cells one `migrate` with nothing unplaced starts emptying for the sizes whose room
/// fell short ([`Slabs::short`]): the copies of two cells of a Qwen3.6 TP4 arena (62 MiB each)
/// take some 40 µs of a GB200's HBM bandwidth beside a step, and a cell emptied a step outpaces
/// the room one step's admissions take of a size.
pub const COMPACTION_CELLS: usize = 2;

/// The most page sizes a window holds that [`Mirror::fits`] judges from its contents; a window
/// of more is judged by a trial.
const FITS_SIZES: usize = 8;

/// The units of `unit` bytes of the run of `size`-byte slots: the fewest, from those `size`
/// needs, whose bytes it divides to within 1/64.
fn span_of(size: u64, unit: u64) -> usize {
    let least = size.div_ceil(unit) as usize;

    (least..least + 64)
        .find(|&span| (span as u64 * unit) % size * 64 <= span as u64 * unit)
        .unwrap_or(least)
}

/// The bytes of a cell of an arena whose page sizes are `pages` (`(bytes, align)` each): the
/// fewest slabs, from those of the largest slot's run ([`span_of`]), whose bytes every slot
/// (`size_of(bytes, align)`) divides to within 1/64; one slab when the base states no page.
/// Every slot of at most 1/64 of a cell fits any cell, so only the slots larger than that decide,
/// and a cell of 64 times the largest slot's run fits them all.
fn cell_of(pages: &[(u64, u64)]) -> u64 {
    let Some(largest) = pages
        .iter()
        .filter(|&&(bytes, _)| bytes > 0)
        .map(|&(bytes, align)| size_of(bytes, align))
        .max()
    else {
        return SLAB;
    };
    let least = span_of(largest, SLAB);

    let fits = |span: usize| {
        let bytes = span as u64 * SLAB;
        pages
            .iter()
            .filter(|&&(page_bytes, _)| page_bytes > 0)
            .all(|&(page_bytes, align)| {
                let size = size_of(page_bytes, align);
                bytes % size * 64 <= bytes
            })
    };
    let span = (least..=least * 64)
        .find(|&span| fits(span))
        .unwrap_or(least);

    span as u64 * SLAB
}

/// The bytes a page of `bytes` takes at alignment `align`: whole multiples of it, so the slots of
/// a run that starts at a multiple of the alignment all start at one ([`Slabs::aligned`]).
fn size_of(bytes: u64, align: u64) -> u64 {
    let align = align.max(1);

    bytes.div_ceil(align) * align
}

/// One run of cells side by side holding slots of one size, as its first cell records it.
#[derive(Clone, Debug)]
struct Run {
    /// The bytes of a slot.
    size: u64,
    /// The bytes of each page its slots hold: at most `size`, which rounds them up to the pages'
    /// alignment. The base holds a page by these bytes, and refuses a move that names others.
    bytes: u64,
    /// The mirror's class of the size ([`Mirror::classes`]).
    class: usize,
    /// The cells of the run.
    span: usize,
    /// The slots the run's bytes hold.
    slots: u32,
    /// Bit `slot % 64` of word `slot / 64` is set while the slot holds a page.
    used: Vec<u64>,
    /// The slots that hold a page.
    live: u32,
    /// The moves of its pages a migration chose whose source the base has not yet given up:
    /// while any is in flight the run is closed, and no page takes its vacant slots, which its
    /// class does not count ([`Class::vacant`]), so its cells are free once the last one ends.
    closing: u32,
    /// Whether this closed run's span is currently counted in [`Mirror::closing`] (only true for
    /// closing runs strictly within `0..mirror.end`, never for tail-evacuation runs past `end`).
    closing_counted: bool,
    /// The moves in flight whose destination is one of its slots: while any is, the run is no
    /// migration's to empty, so a page never moves again before its last move ended.
    arriving: u32,
    /// Bit `slot % 64` of word `slot / 64` is set while the slot holds a page the base states
    /// fixed ([`Allocator::fix`]): a page that holds it never moves, so neither do the run's
    /// other pages to empty its cells.
    fixed_slots: Vec<u64>,
    /// The slots of `fixed_slots` set: while any is, the run is no window's or compaction's to
    /// empty, and its class does not count it among the runs a compaction may empty
    /// ([`Class::movable`]).
    fixed: u32,
    /// The moves in flight out of the run (while it is closed) or into it (while moves arrive),
    /// by the slot here and the first byte of the move's other end: a closed run takes no move's
    /// destination and an arriving run is no window's to empty, so one run holds one kind. The
    /// base gives up the source of a move it carried out and the destination of one it did not,
    /// which ends the move at both runs ([`Mirror::release`]).
    moves: Vec<(u32, u64)>,
}

impl Run {
    fn new(size: u64, bytes: u64, span: usize, class: usize, unit: u64) -> Self {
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
    fn end(&mut self, slot: u32) -> Option<u64> {
        let at = self.moves.iter().position(|&(held, _)| held == slot)?;

        Some(self.moves.swap_remove(at).1)
    }

    fn taken(&self, slot: u32) -> bool {
        self.used[(slot / 64) as usize] >> (slot % 64) & 1 == 1
    }

    /// Marks `slot` as holding a page, or as vacant.
    fn set(&mut self, slot: u32, taken: bool) {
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

    fn is_fixed(&self, slot: u32) -> bool {
        self.fixed_slots[(slot / 64) as usize] >> (slot % 64) & 1 == 1
    }

    /// Marks the page at `slot` as fixed, or as movable again; returns whether that changed it.
    fn set_fixed(&mut self, slot: u32, fixed: bool) -> bool {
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
    fn vacant(&self) -> Option<u32> {
        let (index, word) = self
            .used
            .iter()
            .enumerate()
            .find(|(_, word)| **word != u64::MAX)?;
        let slot = index as u32 * 64 + (!word).trailing_zeros();

        (slot < self.slots).then_some(slot)
    }

    /// The slots that hold a page, lowest first.
    fn pages(&self) -> impl Iterator<Item = u32> + '_ {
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
enum Cell {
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
fn bits_in(word: usize, range: &Range<usize>) -> u64 {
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
fn starts_of(word: u64, span: usize) -> u64 {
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
enum Change {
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
struct Windows {
    span: usize,
    /// The live bytes of the window that starts at each cell; `None` for a window that overlaps
    /// one already taken in this migration.
    sums: Vec<Option<u64>>,
    /// The windows by the sum each is filed under, then by first cell, the least first.
    ranked: BinaryHeap<Reverse<(u64, usize)>>,
}

impl Windows {
    /// The windows of `mirror` of `span` cells that overlap none of `taken`.
    fn new(mirror: &Mirror, span: usize, taken: &[Range<usize>]) -> Self {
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
    fn adjust(&mut self, head: usize, bytes: u64, grew: bool) {
        let firsts = head.saturating_sub(self.span - 1)..(head + 1).min(self.sums.len());
        for first in firsts {
            if let Some(sum) = &mut self.sums[first] {
                *sum = if grew { *sum + bytes } else { *sum - bytes };
            }
        }
    }

    /// The window of the fewest live bytes not yet judged, by its filed sum and first cell, or
    /// none; windows taken leave the ranking as they come.
    fn next(&mut self) -> Option<(u64, usize)> {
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
    fn take(&mut self, window: &Range<usize>) {
        let firsts = window.start.saturating_sub(self.span - 1)..window.end.min(self.sums.len());
        for first in firsts {
            self.sums[first] = None;
        }
    }
}

/// A migration's trial of a window: the changes it made, and the ranking its taken slots keep
/// current.
struct Trial<'a> {
    changes: Vec<Change>,
    windows: &'a mut Windows,
}

/// The runs of one size that have a vacant slot, as a tree of maxima over the arena's cells:
/// leaf `head` holds `live << 32 | head` while the run whose first cell is `head` has `live`
/// live slots and a vacant one, and 0 otherwise, and every node the larger of its two children.
/// The largest key is the fullest run, ties to the highest first cell; the fullest run outside
/// a range of cells is the larger of two range maxima; and a run's change rewrites one path.
#[derive(Debug)]
struct Open {
    /// The leaves: the arena's cells rounded up to a power of two.
    leaves: usize,
    /// Node 1 is the root, node `i`'s children are `2i` and `2i + 1`, leaf `head` is node
    /// `leaves + head`.
    nodes: Vec<u64>,
}

impl Open {
    fn new(cells: usize) -> Self {
        let leaves = cells.next_power_of_two();

        Self {
            leaves,
            nodes: vec![0; 2 * leaves],
        }
    }

    /// The tree over at least `cells` cells, its runs' keys as they are: an arena that grew.
    fn grown(&self, cells: usize) -> Self {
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
    fn set(&mut self, head: usize, live: u32, slots: u32) {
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
    fn max_in(&self, range: Range<usize>) -> u64 {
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
    fn fullest(&self, span: usize, skip: &Range<usize>, end: usize) -> Option<usize> {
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
struct Class {
    size: u64,
    /// The bytes of each page its runs hold ([`Run::bytes`]).
    bytes: u64,
    /// The cells and slots of a run of the size.
    span: usize,
    slots: u32,
    /// The open runs with a vacant slot.
    open: Open,
    /// The vacant slots of all the open runs ([`Mirror::counted`]).
    vacant: u64,
    /// The runs among those counted ([`Mirror::counted`]) that hold no fixed page
    /// ([`Run::fixed`]): the most a compaction may empty, whatever the vacant slots.
    movable: u64,
}

impl Class {
    /// The one-cell runs of the class a compaction can empty: each run emptied gives its live
    /// pages to vacant slots of other runs and takes its own vacant slots out of the class's, so
    /// it costs the class a run's slots whatever its live pages, and the class gives as many
    /// runs as its vacant slots fill, of the runs that hold no fixed page. A fixed page's run
    /// keeps its vacant slots among the class's: a moved page may take them.
    fn compactable(&self) -> u64 {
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
struct Promised {
    /// Free cells counted as runs of a size.
    free: u64,
    /// Cells of closed runs counted as runs of a size.
    closing: u64,
    /// Vacant slots counted, by slot size and page bytes: taken by new pages of the size, or by
    /// the live pages a compaction counted for another size moves in.
    vacant: Vec<((u64, u64), u64)>,
    /// Runs a compaction counted for a size as emptied, by the slot size and page bytes of the
    /// class they belong to: no other size counts them again ([`Class::movable`]).
    emptied: Vec<((u64, u64), u64)>,
}

impl Promised {
    fn vacant(&self, size: u64, bytes: u64) -> u64 {
        self.vacant
            .iter()
            .find(|(class, _)| *class == (size, bytes))
            .map_or(0, |&(_, slots)| slots)
    }

    fn take_vacant(&mut self, size: u64, bytes: u64, slots: u64) {
        Self::take(&mut self.vacant, size, bytes, slots);
    }

    fn emptied(&self, size: u64, bytes: u64) -> u64 {
        self.emptied
            .iter()
            .find(|(class, _)| *class == (size, bytes))
            .map_or(0, |&(_, runs)| runs)
    }

    fn take_emptied(&mut self, size: u64, bytes: u64, runs: u64) {
        Self::take(&mut self.emptied, size, bytes, runs);
    }

    /// Adds `count` to the entry of class `(size, bytes)` in `counts`.
    fn take(counts: &mut Vec<((u64, u64), u64)>, size: u64, bytes: u64, count: u64) {
        match counts.iter_mut().find(|(class, _)| *class == (size, bytes)) {
            Some((_, taken)) => *taken = taken.saturating_add(count),
            None => counts.push(((size, bytes), count)),
        }
    }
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
    /// The bytes of a cell ([`cell_of`]), fixed when the arena is first named.
    unit: u64,
    /// The cells of the closed runs ([`Run::closing`]), free once their moves ended.
    closing: usize,
}

impl Mirror {
    /// An arena of `bytes` bytes in which the base holds `held`, which come by offset
    /// ([`allocator::held`]) and are recorded as they come.
    /// Its cells are `unit` bytes ([`cell_of`]), and `pages` lists the `(bytes, align)` pairs the
    /// base declared for the arena ([`Arena::pages`]) so held pages rebuild runs at their exact
    /// aligned slot sizes.
    fn new(
        arena: u32,
        bytes: u64,
        unit: u64,
        pages: &[(u64, u64)],
        held: impl IntoIterator<Item = Page>,
    ) -> Self {
        let count = (bytes / unit) as usize;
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
            unit,
            closing: 0,
        };
        for page in held {
            mirror.adopt(page, pages);
        }

        mirror
    }

    /// The arena now holds `bytes`: a grown arena's new cells join it free, and a shrunk one
    /// gives back its free cells past the new end. A shrink below pages the base still holds
    /// (a bound) keeps the runs and held pages past the end, which take no new page and are given
    /// up as their last page leaves ([`Self::trim`]).
    fn resize(&mut self, bytes: u64) {
        let count = (bytes / self.unit) as usize;
        let before = self.end;
        self.end = count;
        self.limit_bytes = bytes;
        if count > self.cells.len() {
            self.cover(count);
        }

        // The free cells between the two ends join the free ones before the end, or leave them;
        // and a run the end now cuts, or no longer cuts, leaves its class's open runs, or joins
        // them.
        for index in before.min(count)..before.max(count).min(self.cells.len()) {
            if matches!(self.cells[index], Cell::Free) {
                self.set_free(index, index < count);
            }
        }
        for head in 0..self.cells.len() {
            let Some((span, closing, closing_counted)) = (match &self.cells[head] {
                Cell::Head(run) => Some((run.span, run.closing, run.closing_counted)),
                _ => None,
            }) else {
                continue;
            };
            let (inside, was) = (head + span <= count, head + span <= before);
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

    /// Marks cell `index` free or not; a cell past the end is never free, so no run starts there.
    fn set_free(&mut self, index: usize, free: bool) {
        let free = free && index < self.end;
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
                });
                self.classes.len() - 1
            }
        };
        let run = Run::new(size, bytes, span, class, self.unit);
        if head + span <= self.end {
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
        let (span, class, vacant, movable) =
            (run.span, run.class, run.slots - run.live, run.fixed == 0);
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
        run.set(slot, taken);
        if !counted {
            return;
        }

        let class = &mut self.classes[run.class];
        class.open.set(head, run.live, run.slots);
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

    /// Undoes what a trial changed, last change first.
    fn undo(&mut self, trial: Trial<'_>) {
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
    fn pages_in(&self, window: &Range<usize>) -> Option<Vec<(Page, u64)>> {
        let mut pages = Vec::new();
        for index in window.clone() {
            if matches!(self.cells[index], Cell::Held { .. }) {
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
    /// as [`Self::pages_in`] states); `Some(None)` when only a trial tells (pages of more than
    /// [`FITS_SIZES`] sizes, or new runs of more than one span that the free cells outside could
    /// each hold apart but not together).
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
    fn fits(&self, window: &Range<usize>) -> Option<Option<bool>> {
        // Each class inside the window: its pages, its vacant slots there, a run's slots and its
        // span. A window of more classes is left to its trial.
        let mut inside = [(0usize, 0u64, 0u64, 0u32, 0usize); FITS_SIZES];
        let mut sizes = 0;
        let mut unused = 0;
        for index in window.clone() {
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
                    match inside[..sizes]
                        .iter_mut()
                        .find(|(class, ..)| *class == run.class)
                    {
                        Some((_, pages, slots, ..)) => {
                            *pages += u64::from(run.live);
                            *slots += vacant;
                        }
                        None if sizes < FITS_SIZES => {
                            inside[sizes] =
                                (run.class, u64::from(run.live), vacant, run.slots, run.span);
                            sizes += 1;
                        }
                        None => return Some(None),
                    }
                }
            }
        }

        // The new runs each span needs, by span, and the cells they take.
        let mut needed: [(usize, u64); FITS_SIZES] = [(0, 0); FITS_SIZES];
        let mut spans = 0;
        let mut cells: u64 = 0;
        for &(class, pages, vacant, slots, span) in &inside[..sizes] {
            let outside = self.classes[class].vacant - vacant;
            let runs = pages.saturating_sub(outside).div_ceil(u64::from(slots));
            if runs == 0 {
                continue;
            }
            cells = cells.saturating_add(runs.saturating_mul(span as u64));
            match needed[..spans].iter_mut().find(|(known, _)| *known == span) {
                Some((_, count)) => *count += runs,
                None => {
                    needed[spans] = (span, runs);
                    spans += 1;
                }
            }
        }
        if cells > (self.unused - unused) as u64 {
            return Some(Some(false));
        }
        for &(span, runs) in &needed[..spans] {
            if span > 1 && self.free_windows(span, window, runs) < runs {
                return Some(Some(false));
            }
        }

        Some((spans <= 1).then_some(true))
    }

    /// The windows of `span` free cells side by side outside `skip` that do not overlap, `gap /
    /// span` of each run of free cells, counted up to `enough`: the new runs of `span` cells that
    /// [`Self::first_free`] makes there one after another. One walk of the free bitset, a word at
    /// a time where a word is all free or all taken.
    fn free_windows(&self, span: usize, skip: &Range<usize>, enough: u64) -> u64 {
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
    fn stuck(&self) -> bool {
        self.unused == 0
            && self
                .classes
                .iter()
                .all(|class| class.span != 1 || class.vacant < u64::from(class.slots))
    }

    /// Empties the window of `windows` that holds the fewest live bytes, by moving its pages to
    /// free slots of their sizes outside it; `None` when no window can be emptied.
    fn empty_window(&mut self, windows: &mut Windows) -> Option<(Range<usize>, Vec<Move>)> {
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
    /// runs of other sizes that hold no fixed page, the runs of the fewest live pages first:
    /// each run whose class's vacant slots outside it hold its live pages
    /// ([`Class::compactable`]) gives every page to such a slot and is closed until the moves
    /// ended ([`Self::close`]). Returns the moves and the runs closed. One pass over the cells
    /// before the end, which every `migrate` is given fuel for.
    fn compact(&mut self, size: u64, bytes: u64, cells: usize) -> (Vec<Move>, usize) {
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
        for (_, head) in candidates {
            if closed == cells {
                break;
            }
            // The run's live pages find vacant slots outside it exactly when its class's vacant
            // slots, its own among them, fill a run: the earlier runs closed took theirs out.
            let (class, slots) = (self.run_at(head).class, self.run_at(head).slots);
            if self.classes[class].vacant < u64::from(slots) {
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
            moves.extend(chosen);
            closed += 1;
        }

        (moves, closed)
    }

    /// Evacuates movable pages extending strictly past `self.limit_bytes` (a lowered arena bound)
    /// into free or open slots strictly below `self.end`, highest cells first so the arena's
    /// reach shrinks monotonically toward `self.limit_bytes`, up to `budget` runs per call.
    fn evacuate_tail(&mut self, budget: usize) -> (Vec<Move>, usize) {
        if budget == 0 || self.cells.len() <= self.end {
            return (Vec::new(), 0);
        }
        let mut heads: Vec<usize> = Vec::new();
        for index in (self.end..self.cells.len()).rev() {
            let Some(run) = self.run(index) else {
                continue;
            };
            let head = run.start;
            if heads.last() != Some(&head) {
                heads.push(head);
            }
        }

        let mut moves = Vec::new();
        let mut closed = 0usize;
        for head in heads {
            if closed >= budget {
                break;
            }
            let (span, size, bytes, pages) = {
                let run = self.run_at(head);
                if run.closing > 0 || run.arriving > 0 || run.live == 0 {
                    continue;
                }
                let pages: Vec<Page> = run
                    .pages()
                    .filter(|&slot| !run.is_fixed(slot))
                    .map(|slot| Page {
                        arena: self.arena,
                        offset: head as u64 * self.unit + u64::from(slot) * run.size,
                        bytes: run.bytes,
                    })
                    .filter(|page| page.end() > self.limit_bytes)
                    .collect();
                (run.span, run.size, run.bytes, pages)
            };
            if pages.is_empty() {
                continue;
            }
            let avail = self.placeable(size, bytes, pages.len() as u64) as usize;
            if avail == 0 {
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
                self.close(&chosen);
                moves.extend(chosen);
                closed += span;
            }
        }

        (moves, closed)
    }

    /// Records `moves`, which a migration chose, as in flight: the run of each source is closed
    /// ([`Run::closing`]) until the base gave up one end of each of them ([`Self::release`]), and
    /// the run of each destination counts it arriving ([`Run::arriving`]).
    fn close(&mut self, moves: &[Move]) {
        for chosen in moves {
            let Location::Page(to) = chosen.to else {
                continue;
            };
            let Some((head, slot)) = self.slot_at(chosen.page.offset) else {
                continue;
            };
            if self.run_at(head).closing == 0 {
                // The run's vacant slots leave its class's, and it leaves the open runs. Only a
                // run inside `0..self.end` counts toward `self.closing`; tail-evacuation runs
                // past `self.end` free cells outside the quota and must not inflate `room()`.
                let inside = head + self.run_at(head).span <= self.end;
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

            let Some((head, slot)) = self.slot_at(to.offset) else {
                continue;
            };
            if let Cell::Head(run) = &mut self.cells[head] {
                run.arriving += 1;
                run.moves.push((slot, chosen.page.offset));
            }
        }
    }

    /// The first cell of the run that holds the byte at `offset`, and the slot of it there.
    fn slot_at(&self, offset: u64) -> Option<(usize, u32)> {
        let head = self.run((offset / self.unit) as usize)?.start;
        let slot = (offset - head as u64 * self.unit) / self.run_at(head).size;

        Some((head, slot as u32))
    }

    /// The base gave up the page at `offset`, an end of a move in flight when its run's moves
    /// name its slot: the move ends at both runs. The base gives up the source of a move it
    /// carried out and the destination of one it did not, so a closed run's page is a source
    /// and an arriving run's a destination.
    fn end_move(&mut self, offset: u64) {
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

        let ended = self.slot_at(other).and_then(|(far, slot)| {
            let Cell::Head(run) = &mut self.cells[far] else {
                unreachable!("a run starts at its head");
            };
            run.end(slot)?;
            if source {
                run.arriving -= 1;
            }
            Some(far)
        });
        // The source's run counts the move closing until now.
        match (source, ended) {
            (true, _) => self.ended(head),
            (false, Some(far)) => self.ended(far),
            (false, None) => {}
        }
    }

    /// Whether the run at `head` counts among its class's open runs: no move of it is in flight
    /// and it lies before the end, where its vacant slots take pages.
    fn counted(&self, head: usize) -> bool {
        let run = self.run_at(head);
        run.closing == 0 && head + run.span <= self.end
    }

    /// Enters the run at `head` among its class's open runs, its vacant slots its class's and,
    /// when it holds no fixed page, among the runs a compaction may empty; or takes it out of
    /// them.
    fn count(&mut self, head: usize, counted: bool) {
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
    fn ended(&mut self, head: usize) {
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

    /// Records a page the base held before the allocator named the arena: in the run of pages of
    /// its size that holds the cell it starts in, when it lies at a vacant slot of it, or in a new
    /// run of slots of `size_of(bytes, align)` matching a declared `(bytes, align)` in `pages`
    /// (or of `page.bytes` when `pages` declares no entry for `page.bytes`); held over every cell
    /// it overlaps otherwise.
    fn adopt(&mut self, page: Page, pages: &[(u64, u64)]) {
        let index = (page.offset / self.unit) as usize;
        if page.bytes == 0 {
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
                if let Some(slot) = grid(run.start, held.size, held.slots).filter(|_| fits)
                    && !held.taken(slot)
                {
                    self.mark(run.start, slot, true);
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
                    if self.adopt_new_run(index, page, size_of(bytes, align)) {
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
                && size_of(bytes, align) != current_size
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
            let size = size_of(bytes, align);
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
        self.pinned.insert(page.offset, page.bytes);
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
        if let Some(bytes) = self.pinned.remove(&page.offset) {
            self.unpin(page.offset, bytes);
            self.trim();
            return;
        }
        self.end_move(page.offset);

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
}

/// The cell allocator over every arena of the host.
#[derive(Debug)]
pub struct Slabs {
    interval: u32,
    /// The mirror of each arena named so far: a host has a few, which a search of this list
    /// finds sooner than a map would.
    mirrors: Vec<Mirror>,
    /// The arenas of the host as the base stated them when the call being answered began: read
    /// once a call, since a call names an arena for every page of its demands, and a crossing of
    /// the module boundary for each would spend the call's fuel on reading one fact again.
    arenas: Vec<Arena>,
    /// The sizes whose room at the last `room` fell short of what a compaction makes, by arena,
    /// slot size and page bytes, with the cells to empty for each beyond those emptying: the
    /// next `migrate` with nothing unplaced empties them ([`Mirror::compact`]).
    short: Vec<(u32, u64, u64, usize)>,
}

impl Slabs {
    /// An allocator keeping a recurrent state's copy every `interval` positions.
    pub fn new(interval: u32) -> Self {
        Self {
            interval: interval.max(1),
            mirrors: Vec::new(),
            arenas: Vec::new(),
            short: Vec::new(),
        }
    }

    /// Whether every slot of a page at alignment `align` in `arena` starts at a multiple of it:
    /// a run starts at a cell, so the alignment must divide the cell's bytes. A page of any other
    /// alignment takes no slot.
    fn aligned(&mut self, arena: u32, align: u64) -> bool {
        self.mirror(arena).unit.is_multiple_of(align.max(1))
    }

    /// Starts a call that names the arenas `named` (by its demands or pages): reads the arenas'
    /// bytes now, and brings the mirror of each arena named up to them. The base gives the call
    /// that first names an arena at its bytes fuel for that arena's index, and no later call, so
    /// the index is made or resized here even when the call then places nothing there (an
    /// optional page not kept, a migration that ends before it reaches the arena).
    fn begin(&mut self, named: impl IntoIterator<Item = u32>) {
        self.arenas = allocator::arenas();

        // A call names a few arenas, each for many of its demands or pages.
        let mut synced: Vec<u32> = Vec::new();
        for arena in named {
            if !synced.contains(&arena) {
                synced.push(arena);
                self.mirror(arena);
            }
        }
    }

    /// The mirror of `arena`, made from the arena's bytes and the pages the base holds there
    /// the first time it is named, and sized to the arena's bytes as the call began every time:
    /// an arena grows as its device's quota gives it room (a target's after an epoch switch, a
    /// wake) and shrinks to make room, and the cells it gained are placed in from then on.
    /// Its cells are fixed then, by the arena's declared pages ([`cell_of`]).
    fn mirror(&mut self, arena: u32) -> &mut Mirror {
        let known = self.arenas.iter().find(|known| known.index == arena);
        let bytes = known.map_or(0, |known| known.bytes);
        let index = match self.mirrors.iter().position(|mirror| mirror.arena == arena) {
            Some(index) => {
                let mirror = &mut self.mirrors[index];
                if mirror.limit_bytes != bytes || mirror.end != (bytes / mirror.unit) as usize {
                    mirror.resize(bytes);
                }
                index
            }
            None => {
                let pages = known.map_or(&[][..], |known| known.pages.as_slice());
                let unit = cell_of(pages);
                self.mirrors.push(Mirror::new(
                    arena,
                    bytes,
                    unit,
                    pages,
                    allocator::held(arena),
                ));
                self.mirrors.len() - 1
            }
        };

        &mut self.mirrors[index]
    }

    /// Whether an optional page is kept: a copy of bytes held elsewhere always, a recurrent
    /// state's copy at a multiple of the interval and at the request's last position.
    fn keeps(&self, demand: &Demand) -> bool {
        demand.copy_of.is_some()
            || demand.position.is_multiple_of(self.interval)
            || demand.request.pending() == 0
    }
}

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
                let size = size_of(demand.bytes, demand.align);
                if size == 0 || !self.aligned(demand.arena, demand.align) {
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
            return self.compact();
        }

        // One new run for every `slots` pages of a size that found none, in each arena; a page
        // that takes no slot at its alignment is given no cells.
        let mut sizes: BTreeMap<(u32, u64), u64> = BTreeMap::new();
        for demand in unplaced.iter().filter(|demand| !demand.optional) {
            let size = size_of(demand.bytes, demand.align);
            if size > 0 && self.aligned(demand.arena, demand.align) {
                *sizes.entry((demand.arena, size)).or_default() += 1;
            }
        }

        // The windows emptied in each arena, which no later size of the same arena empties again;
        // and the ranking of the last size's windows, kept current, which is the ranking of the
        // next size of the same arena whose runs span as many cells.
        let mut moves = Vec::new();
        let mut emptied: BTreeMap<u32, Vec<Range<usize>>> = BTreeMap::new();
        let mut ranking: Option<(u32, Windows)> = None;
        for ((arena, size), pages) in sizes {
            let mirror = self.mirror(arena);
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

    fn room(&mut self, sizes: &[Room]) -> Vec<Fit> {
        self.begin(sizes.iter().map(|size| size.arena));
        self.short.clear();

        // The answers hold together: each size is counted beside the places the sizes asked
        // before it in the same arena counted, so the base may take every answer at once.
        let mut promised: Vec<(u32, Promised)> = Vec::new();
        let mut fits = Vec::with_capacity(sizes.len());
        for asked in sizes {
            let size = size_of(asked.bytes, asked.align);
            if size == 0 {
                fits.push(Fit {
                    now: asked.enough,
                    after_moves: asked.enough,
                });
                continue;
            }
            // A size whose alignment does not divide the arena's cells takes no slot.
            if !self.aligned(asked.arena, asked.align) {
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
            let mirror = self.mirror(asked.arena);
            let (fit, cells) =
                mirror.room_beside(size, asked.bytes, asked.enough, &mut promised[at].1);

            // The cells a compaction empties for the size, beyond the closed runs it counted.
            if fit.now < asked.enough && cells > 0 {
                let cells = usize::try_from(cells).unwrap_or(usize::MAX);
                self.short.push((asked.arena, size, asked.bytes, cells));
            }
            fits.push(fit);
        }

        fits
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
                let Some(mirror) = self.mirrors.iter().find(|mirror| mirror.arena == arena) else {
                    return Vacancy::default();
                };
                let size = size_of(bytes, align);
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
}

impl Slabs {
    /// The moves of a `migrate` with nothing unplaced: the cells the sizes short at the last
    /// `room` lack ([`Self::short`]), at most [`COMPACTION_CELLS`] of them, emptied in the order
    /// the sizes were asked. Each size is short once: the next `room` states what still lacks.
    fn compact(&mut self) -> Vec<Move> {
        // Sync every host-stated arena so a lowered bound (`Message::Bound`) updates
        // `mirror.end` and `mirror.limit_bytes` even on an empty periodic `migrate(&[])`.
        let arenas: Vec<u32> = self.arenas.iter().map(|arena| arena.index).collect();
        for arena in arenas {
            self.mirror(arena);
        }

        let mut moves = Vec::new();
        let mut budget = COMPACTION_CELLS;
        for (arena, size, bytes, cells) in std::mem::take(&mut self.short) {
            if budget == 0 {
                break;
            }
            let (moved, closed) = self.mirror(arena).compact(size, bytes, cells.min(budget));
            budget = budget.saturating_sub(closed);
            moves.extend(moved);
        }

        // Evacuate live movable pages past any lowered arena bound (`limit_bytes`) into free or
        // open slots strictly below `end`, so non-preempting bounds shrink in milliseconds rather
        // than waiting for long-running requests to finish.
        let mut tail_budget = budget.max(COMPACTION_CELLS);
        for mirror in &mut self.mirrors {
            if tail_budget == 0 {
                break;
            }
            let (moved, closed) = mirror.evacuate_tail(tail_budget);
            tail_budget = tail_budget.saturating_sub(closed);
            moves.extend(moved);
        }

        moves
    }
}

/// Registers the allocator, keeping a recurrent state's copy every `interval` positions.
pub fn register(interval: u32) {
    hlse::register::policy::allocator(Slabs::new(interval));
}

#[cfg(test)]
mod tests;
