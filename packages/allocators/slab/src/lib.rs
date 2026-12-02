//! Slabs: an allocator that cuts the arena into slabs of 2 MiB and gives each run of slabs pages
//! of one size (Bonwick's slab allocator, 1994).
//!
//! A page takes a slot of a run that holds pages of its size, the fullest such run first, so
//! partly used runs fill before free slabs are taken. A slot is the page's bytes rounded up to its
//! alignment, and a run's pages all have the same bytes, so a page the allocator moves is named by
//! the bytes the base holds it with, which the base requires of a move; a run whose last page leaves is free again
//! for pages of any size. A run is the fewest slabs side by side whose bytes the size divides to
//! within 1/64 (one slab for 128 KiB and for 2 MiB, three for 3 MiB), so no size wastes more.
//! When pages find no room, the windows of slabs side by side that hold the fewest live bytes
//! give their pages to free slots of their sizes elsewhere, which leaves a free window.
//!
//! Each arena of the host (a GPU's, the host's) has slabs of its own. An optional page that
//! copies bytes held elsewhere (a host copy of a device page, a prefetch) is always kept; one a
//! step computes (a recurrent state's copy) is kept every `interval` positions and at the
//! position a request ends at, as SGLang's `--mamba-track-interval` keeps them. The allocator
//! moves nothing on its own.
//!
//! An arena's bytes may end before pages the base holds past them: the base lowered its quota
//! and waits for those pages to leave (a bound). The slabs past the end take no new page, and a
//! run there takes none in its vacant slots; each is given up once its last page left.
//!
//! The first time it names an arena, the allocator reads the pages the base already holds there
//! ([`allocator::held`]): a page that lies where a run of its size would hold it joins that run,
//! and any other page keeps every slab it overlaps out of use until it leaves. It records each
//! page as the base delivers it, so learning an arena another epoch filled costs each batch of
//! pages the base delivers its own share of the call's budget, never the whole arena's at once.
//!
//! # Work per call
//!
//! The choices are those of a scan of every slab for every page, made from indexes instead, so a
//! call's work grows with the pages it names and not with the arena's slabs, within the fuel a
//! schedule's call is given for the largest admissions of a full arena (the call that first names
//! an arena also records the pages the base holds there, within the budget each batch of them
//! re-arms):
//!
//! - for each size, a tree of maxima over the slabs whose root is the fullest run with a vacant
//!   slot, ties to the highest first slab (the run the scan keeps last), and the vacant slots of
//!   all its runs;
//! - a bitset of the free slabs and their count, searched a word at a time for the lowest free
//!   window, and the fewest slabs side by side a search found no window of, so pages of a size
//!   that finds no room walk the bitset once until a slab is freed, not once each;
//! - while a migration ranks the windows it may empty, a heap of them by their live bytes, from
//!   which it takes only the windows ranked before the one it empties. A window whose runs are
//!   each one slab is judged before any page moves, by counting the vacant slots of each size and
//!   the free slabs outside it, which tells exactly whether its trial would fail; when no such
//!   window can fit, the migration knows it without judging any. Any other window's trial whose
//!   pages do not all find a slot is undone from a record of what it changed.
//!
//! The indexes cover the arena's slabs, so they are built when a call first names an arena,
//! extended when its bytes change, and rebuilt whole when the arena grows past a power of two of
//! slabs (a size's tree of maxima doubles), and a migration ranks the windows of the arena's
//! slabs: work that grows with the arena, which the base gives a call fuel for by the arena's
//! granules ([`allocator::GRANULARITY`], one per slab). The base gives that fuel to the first call
//! that names an arena at its bytes, so each call brings the index of every arena it names up to
//! date before anything else, whether or not it then places there. Through the built-in packages'
//! module a call that rebuilds them over 16,385 slabs of three page sizes takes about 7.1 million
//! instructions, some 430 a slab, far within a granule's share of a call's fuel.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;

use evoserve::allocator::{self, Allocator, Arena, Demand, Location, Move, Page, Room};

/// Bytes of a slab: the driver's allocation granularity on Hopper and Blackwell, so a slab is
/// also the quantum the arena grows and shrinks by when the device's quota changes, and the
/// granule a call is given fuel for the arena's indexes by.
pub const SLAB: u64 = allocator::GRANULARITY;

/// The slabs of the run of `size`-byte slots: the fewest, from those `size` needs, whose bytes
/// it divides to within 1/64.
fn span_of(size: u64) -> usize {
    let least = size.div_ceil(SLAB) as usize;

    (least..least + 64)
        .find(|&span| (span as u64 * SLAB) % size * 64 <= span as u64 * SLAB)
        .unwrap_or(least)
}

/// The bytes a page of `bytes` takes at alignment `align`, so every slot starts aligned.
fn size_of(bytes: u64, align: u64) -> u64 {
    let align = align.max(1);

    bytes.div_ceil(align) * align
}

/// One run of slabs side by side holding slots of one size, as its first slab records it.
#[derive(Clone, Debug)]
struct Run {
    /// The bytes of a slot.
    size: u64,
    /// The bytes of each page its slots hold: at most `size`, which rounds them up to the pages'
    /// alignment. The base holds a page by these bytes, and refuses a move that names others.
    bytes: u64,
    /// The mirror's class of the size ([`Mirror::classes`]).
    class: usize,
    /// The slabs of the run.
    span: usize,
    /// The slots the run's bytes hold.
    slots: u32,
    /// Bit `slot % 64` of word `slot / 64` is set while the slot holds a page.
    used: Vec<u64>,
    /// The slots that hold a page.
    live: u32,
}

impl Run {
    fn new(size: u64, bytes: u64, span: usize, class: usize) -> Self {
        let slots = (span as u64 * SLAB / size) as u32;

        Self {
            size,
            bytes,
            class,
            span,
            slots,
            used: vec![0; (slots as usize).div_ceil(64)],
            live: 0,
        }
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
enum Slab {
    Free,
    /// The first slab of a run.
    Head(Run),
    /// A later slab of the run that starts at slab `head`.
    Tail {
        head: usize,
    },
    /// A slab that `pages` pages the base held before the allocator named the arena overlap,
    /// pages no run holds: it takes no page until they all left.
    Held {
        pages: u32,
    },
}

/// The bits of word `word` of a slab bitset that lie in `range`.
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
    /// A run was made at this head from free slabs.
    Made(usize),
    /// The slot of the run at this head took a page.
    Took(usize, u32),
}

/// The windows of `span` slabs side by side a migration may empty in one arena, ranked by the
/// live bytes of the runs whose first slab lies inside each, then by the window's first slab:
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
/// (a run crosses its edge, a held page keeps a slab, or its pages cannot all find a slot of a
/// one-slab size) stays so until the migration ends, and leaves the ranking for good; a window
/// whose trial failed is filed again for the next window the migration empties.
#[derive(Debug)]
struct Windows {
    span: usize,
    /// The live bytes of the window that starts at each slab; `None` for a window that overlaps
    /// one already taken in this migration.
    sums: Vec<Option<u64>>,
    /// The windows by the sum each is filed under, then by first slab, the least first.
    ranked: BinaryHeap<Reverse<(u64, usize)>>,
}

impl Windows {
    /// The windows of `mirror` of `span` slabs that overlap none of `taken`.
    fn new(mirror: &Mirror, span: usize, taken: &[Range<usize>]) -> Self {
        // A window past the arena's end frees no slab a page may take.
        let count = mirror.end.min(mirror.slabs.len());
        let mut windows = Self {
            span,
            sums: Vec::new(),
            ranked: BinaryHeap::new(),
        };
        let Some(last) = count.checked_sub(span) else {
            return windows;
        };

        // The live bytes counted at each run's first slab, summed over each window by a sliding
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

    /// The run whose first slab is `head` holds `bytes` more live bytes, or fewer; the windows
    /// that hold it stay filed where they are.
    fn adjust(&mut self, head: usize, bytes: u64, grew: bool) {
        let firsts = head.saturating_sub(self.span - 1)..(head + 1).min(self.sums.len());
        for first in firsts {
            if let Some(sum) = &mut self.sums[first] {
                *sum = if grew { *sum + bytes } else { *sum - bytes };
            }
        }
    }

    /// The window of the fewest live bytes not yet judged, by its filed sum and first slab, or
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

/// The runs of one size that have a vacant slot, as a tree of maxima over the arena's slabs:
/// leaf `head` holds `live << 32 | head` while the run whose first slab is `head` has `live`
/// live slots and a vacant one, and 0 otherwise, and every node the larger of its two children.
/// The largest key is the fullest run, ties to the highest first slab; the fullest run outside
/// a range of slabs is the larger of two range maxima; and a run's change rewrites one path.
#[derive(Debug)]
struct Open {
    /// The leaves: the arena's slabs rounded up to a power of two.
    leaves: usize,
    /// Node 1 is the root, node `i`'s children are `2i` and `2i + 1`, leaf `head` is node
    /// `leaves + head`.
    nodes: Vec<u64>,
}

impl Open {
    fn new(slabs: usize) -> Self {
        let leaves = slabs.next_power_of_two();

        Self {
            leaves,
            nodes: vec![0; 2 * leaves],
        }
    }

    /// The tree over at least `slabs` slabs, its runs' keys as they are: an arena that grew.
    fn grown(&self, slabs: usize) -> Self {
        let leaves = slabs.next_power_of_two().max(self.leaves);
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

    /// The first slab of the fullest run whose `span` slabs lie outside `skip` and before slab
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
    /// The slabs and slots of a run of the size.
    span: usize,
    slots: u32,
    /// The runs with a vacant slot.
    open: Open,
    /// The vacant slots of all the runs.
    vacant: u64,
}

/// One arena as the allocator records it.
#[derive(Debug)]
struct Mirror {
    /// The arena's number, which every page this mirror records lies in.
    arena: u32,
    /// The arena's slabs, and past `end` the slabs of the runs and held pages that still lie
    /// there; the last is never a free slab past `end`.
    slabs: Vec<Slab>,
    /// The slabs the arena's bytes hold: no page is placed past them.
    end: usize,
    /// Bit `index % 64` of word `index / 64` is set while slab `index` is free and before `end`.
    free: Vec<u64>,
    /// The free slabs before `end`.
    unused: usize,
    /// The fewest slabs side by side that no window of free slabs before `end` is known to hold,
    /// or `usize::MAX` while none is known: a search that walked the whole bitset and found no
    /// window of `span` free slabs records `span` here, and every later search for `span` or
    /// more answers at once. Taking slabs only narrows the windows, so the fact stands until a
    /// slab becomes free ([`Self::set_free`]), which forgets it.
    short: usize,
    /// The runs of each slot size the arena has held, in the order the sizes came: an arena
    /// holds pages of a few sizes, which a search of this list finds sooner than a map would.
    classes: Vec<Class>,
    /// The pages the base held when the allocator named the arena that no run holds, by their
    /// first byte, with their bytes.
    pinned: BTreeMap<u64, u64>,
}

impl Mirror {
    /// An arena of `bytes` bytes in which the base holds `held`, which come by offset
    /// ([`allocator::held`]) and are recorded as they come.
    fn new(arena: u32, bytes: u64, held: impl IntoIterator<Item = Page>) -> Self {
        let count = (bytes / SLAB) as usize;
        let mut free = vec![0; count.div_ceil(64)];
        for (word, bits) in free.iter_mut().enumerate() {
            *bits = bits_in(word, &(0..count));
        }

        let mut mirror = Self {
            arena,
            slabs: vec![Slab::Free; count],
            end: count,
            free,
            unused: count,
            short: usize::MAX,
            classes: Vec::new(),
            pinned: BTreeMap::new(),
        };
        for page in held {
            mirror.adopt(page);
        }

        mirror
    }

    /// The arena now holds `bytes`: a grown arena's new slabs join it free, and a shrunk one
    /// gives back its free slabs past the new end. A shrink below pages the base still holds
    /// (a bound) keeps the runs and held pages past the end, which take no new page and are given
    /// up as their last page leaves ([`Self::trim`]).
    fn resize(&mut self, bytes: u64) {
        let count = (bytes / SLAB) as usize;
        let before = self.end;
        self.end = count;
        if count > self.slabs.len() {
            self.cover(count);
        }

        // The free slabs between the two ends join the free ones before the end, or leave them.
        for index in before.min(count)..before.max(count).min(self.slabs.len()) {
            if matches!(self.slabs[index], Slab::Free) {
                self.set_free(index, index < count);
            }
        }
        self.trim();
    }

    /// Extends the slabs to `count`, the new ones free: the arena grew, or a page the base holds
    /// past its end needs slabs to be recorded in.
    fn cover(&mut self, count: usize) {
        let before = self.slabs.len();
        self.slabs.resize(count, Slab::Free);
        self.free.resize(count.div_ceil(64), 0);
        for index in before..count {
            self.set_free(index, true);
        }

        // Each size's tree of open runs covers the new slabs, where its runs may start.
        for class in &mut self.classes {
            if class.open.leaves < count {
                class.open = class.open.grown(count);
            }
        }
    }

    /// Gives up the free slabs past the end at the top of the slabs.
    fn trim(&mut self) {
        while self.slabs.len() > self.end && matches!(self.slabs.last(), Some(Slab::Free)) {
            self.slabs.pop();
        }
        self.free.truncate(self.slabs.len().div_ceil(64));
    }

    /// Marks slab `index` free or not; a slab past the end is never free, so no run starts there.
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
            // A slab freed may join others into a window the last failed search did not find.
            self.short = usize::MAX;
        } else {
            *word &= !bit;
            self.unused -= 1;
        }
    }

    fn run_at(&self, head: usize) -> &Run {
        match &self.slabs[head] {
            Slab::Head(run) => run,
            _ => unreachable!("a run starts at its head"),
        }
    }

    /// The live bytes of slab `index`'s run, counted at its head.
    fn live(&self, index: usize) -> u64 {
        match &self.slabs[index] {
            Slab::Head(run) => run.size * u64::from(run.live),
            Slab::Free | Slab::Tail { .. } | Slab::Held { .. } => 0,
        }
    }

    /// The run slab `index` belongs to, by its head and span; `None` for a slab of no run.
    fn run(&self, index: usize) -> Option<Range<usize>> {
        let head = match self.slabs.get(index)? {
            Slab::Free | Slab::Held { .. } => return None,
            Slab::Head(_) => index,
            Slab::Tail { head } => *head,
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

    /// The pages of `size`-byte slots holding `bytes` that [`Self::slot`] would place now, at
    /// most `enough`: the vacant slots of the size's runs, and a run's slots for every window of
    /// its span that the free slabs side by side hold apart from one another. One walk of the
    /// free bitset, a word at a time where a word is all free or all taken, which stops once
    /// `enough` is counted.
    fn room(&self, size: u64, bytes: u64, enough: u64) -> u64 {
        let mut room = self.class_of(size, bytes).map_or(0, |class| class.vacant);
        let span = span_of(size);
        if room >= enough || span == 0 || span >= self.short {
            return room.min(enough);
        }
        let slots = span as u64 * SLAB / size;

        // `carried`: the free slabs side by side that end where the walk is; each run of them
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

    /// Makes a run of `size`-byte slots holding pages of `bytes` over the free slabs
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
                    slots: (span as u64 * SLAB / size) as u32,
                    open: Open::new(self.slabs.len()),
                    vacant: 0,
                });
                self.classes.len() - 1
            }
        };
        let run = Run::new(size, bytes, span, class);
        self.classes[class].vacant += u64::from(run.slots);
        self.slabs[head] = Slab::Head(run);
        self.set_free(head, false);
        for index in head + 1..head + span {
            self.slabs[index] = Slab::Tail { head };
            self.set_free(index, false);
        }
    }

    /// Frees the slabs of the run at `head`, whose slots hold no page.
    fn unmake(&mut self, head: usize) {
        let run = self.run_at(head);
        let (span, class, vacant) = (run.span, run.class, run.slots - run.live);
        self.classes[class].vacant -= u64::from(vacant);
        for index in head..head + span {
            self.slabs[index] = Slab::Free;
            self.set_free(index, true);
        }
    }

    /// Marks slot `slot` of the run at `head` as holding a page, or as vacant, and keeps its
    /// class's runs with a vacant slot and its vacant slots current.
    fn mark(&mut self, head: usize, slot: u32, taken: bool) {
        let Slab::Head(run) = &mut self.slabs[head] else {
            unreachable!("a run starts at its head");
        };
        run.set(slot, taken);

        let class = &mut self.classes[run.class];
        class.open.set(head, run.live, run.slots);
        if taken {
            class.vacant -= 1;
        } else {
            class.vacant += 1;
        }
    }

    /// The lowest first slab of `span` free slabs side by side outside `skip`.
    ///
    /// A search that finds no window walks the whole bitset, `slabs / 64` words, which is the
    /// arena's work and not a page's: when the free slabs lie apart (single slabs left between
    /// runs as pages of many sizes come and go), every page of a size whose runs span more slabs
    /// than any window would walk it again, and a call of thousands of such pages would spend
    /// the arena's walk on each of them. The search records the span it failed for
    /// ([`Mirror::short`]), so a call walks the bitset once for each span it finds no room for,
    /// until a slab is freed.
    fn first_free(&mut self, span: usize, skip: &Range<usize>) -> Option<usize> {
        // No window of `span` free slabs anywhere: none outside `skip` either.
        if span == 0 || span >= self.short {
            return None;
        }

        // The free slabs outside `skip` bound every run of them, which settles a full arena at
        // once.
        let skipped: usize = (skip.start / 64..skip.end.div_ceil(64).min(self.free.len()))
            .map(|word| (self.free[word] & bits_in(word, skip)).count_ones() as usize)
            .sum();
        if self.unused - skipped < span {
            return None;
        }

        // `carried`: the free slabs side by side that end where the word starts.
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

        // The walk saw every free slab: with nothing skipped, no window of `span` or more
        // exists until a slab is freed.
        if skip.is_empty() {
            self.short = span;
        }
        None
    }

    /// A `size`-byte slot for a page of `bytes` in a run that lies outside `skip`: the fullest run
    /// of the slot and page sizes with a vacant slot, else a new run at the lowest free slabs.
    fn slot(
        &mut self,
        size: u64,
        bytes: u64,
        skip: &Range<usize>,
        mut trial: Option<&mut Trial<'_>>,
    ) -> Option<u64> {
        let span = span_of(size);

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

        Some(head as u64 * SLAB + u64::from(slot) * size)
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
    /// slot; `None` when a run crosses its edge, or a held page keeps a slab of it, so the window
    /// cannot be emptied by moving whole pages out.
    fn pages_in(&self, window: &Range<usize>) -> Option<Vec<(Page, u64)>> {
        let mut pages = Vec::new();
        for index in window.clone() {
            if matches!(self.slabs[index], Slab::Held { .. }) {
                return None;
            }
            let Some(run) = self.run(index) else {
                continue;
            };
            if run.start < window.start || run.end > window.end {
                return None;
            }
            if let Slab::Head(run) = &self.slabs[index] {
                pages.extend(run.pages().map(|slot| {
                    let page = Page {
                        arena: self.arena,
                        offset: index as u64 * SLAB + u64::from(slot) * run.size,
                        bytes: run.bytes,
                    };
                    (page, run.size)
                }));
            }
        }

        Some(pages)
    }

    /// Whether the pages of `window` all find a slot of their size outside it, when that can be
    /// told without a trial: `None` when a run crosses the window's edge or a held page keeps a
    /// slab of it (the window cannot be emptied, as [`Self::pages_in`] states); `Some(None)` when
    /// a run inside it spans more than one slab, which only a trial tells.
    ///
    /// A page of a one-slab size takes a vacant slot of an open run of its size outside the
    /// window, else makes a run of its size in any free slab outside it, which then serves the
    /// pages of its size after it. So the pages of each size beyond its vacant slots outside the
    /// window need one free slab per run's slots, whatever their order, and the trial fails
    /// exactly when those exceed the free slabs outside the window.
    fn fits(&self, window: &Range<usize>) -> Option<Option<bool>> {
        // Each class inside the window, up to `SIZES` of them: its pages, its vacant slots there
        // and a run's slots. A window of more classes is left to its trial.
        const SIZES: usize = 8;
        let mut inside = [(0usize, 0u64, 0u64, 0u32); SIZES];
        let mut sizes = 0;
        let mut unused = 0;
        let mut single = true;
        for index in window.clone() {
            match &self.slabs[index] {
                Slab::Free => unused += 1,
                Slab::Held { .. } => return None,
                Slab::Tail { head } => {
                    if *head < window.start {
                        return None;
                    }
                }
                Slab::Head(run) => {
                    if index + run.span > window.end {
                        return None;
                    }
                    single &= run.span == 1;
                    let vacant = u64::from(run.slots - run.live);
                    match inside[..sizes]
                        .iter_mut()
                        .find(|(class, ..)| *class == run.class)
                    {
                        Some((_, pages, slots, _)) => {
                            *pages += u64::from(run.live);
                            *slots += vacant;
                        }
                        None if sizes < SIZES => {
                            inside[sizes] = (run.class, u64::from(run.live), vacant, run.slots);
                            sizes += 1;
                        }
                        None => single = false,
                    }
                }
            }
        }
        if !single {
            return Some(None);
        }

        let runs: u64 = inside[..sizes]
            .iter()
            .map(|&(class, pages, vacant, slots)| {
                let outside = self.classes[class].vacant - vacant;
                pages.saturating_sub(outside).div_ceil(u64::from(slots))
            })
            .sum();
        Some(Some(runs <= (self.unused - unused) as u64))
    }

    /// Whether no window of one slab can be emptied, which a walk of the windows would judge
    /// every window to learn. Such a window that is no run's is skipped, and one that holds a
    /// one-slab run fits exactly when a free slab, or a run's worth of slots of its size, is
    /// vacant outside it ([`Self::fits`]): with no free slab and no one-slab size whose vacant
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

    /// Records a page the base held before the allocator named the arena: in the run of pages of
    /// its size that holds the slab it starts in, when it lies at a vacant slot of it, or in a new
    /// run of slots of its bytes there; held over every slab it overlaps otherwise. The base
    /// states no alignment of a held page, so only a run another held page made, or one this
    /// allocator made, tells the slot it rounds up to.
    fn adopt(&mut self, page: Page) {
        let index = (page.offset / SLAB) as usize;
        if page.bytes == 0 {
            return;
        }
        // A page past the arena's end (a bound the base waits to shrink to) is recorded in slabs
        // past it, so that the slabs it keeps stay out of use when the arena grows back.
        let last = page.end().div_ceil(SLAB) as usize;
        if last > self.slabs.len() {
            self.cover(last);
        }
        let size = page.bytes;
        let span = span_of(size);
        // The slot of a run at `head` of `size`-byte slots, `slots` of them, the page lies at.
        let grid = |head: usize, size: u64, slots: u32| {
            let within = page.offset - head as u64 * SLAB;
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
            }
            None if matches!(self.slabs[index], Slab::Free) => {
                let heads = (index.saturating_sub(span - 1)..=index).rev();
                let slots = (span as u64 * SLAB / size) as u32;
                for head in heads {
                    let Some(slot) = grid(head, size, slots) else {
                        continue;
                    };
                    let free = head + span <= self.slabs.len()
                        && self.slabs[head..head + span]
                            .iter()
                            .all(|slab| matches!(slab, Slab::Free));
                    if free {
                        self.make(head, size, size, span);
                        self.mark(head, slot, true);
                        return;
                    }
                }
            }
            None => {}
        }

        self.pin(page);
    }

    /// Keeps every slab `page` overlaps out of use until it leaves. The pages of a run among
    /// them are held the same way, and their run is undone.
    fn pin(&mut self, page: Page) {
        let first = (page.offset / SLAB) as usize;
        let last = ((page.end() - 1) / SLAB) as usize;
        let slabs = first..(last + 1).min(self.slabs.len());

        for index in slabs.clone() {
            let Some(run) = self.run(index) else {
                continue;
            };
            let head = run.start;
            let kept: Vec<Page> = {
                let run = self.run_at(head);
                run.pages()
                    .map(|slot| Page {
                        arena: self.arena,
                        offset: head as u64 * SLAB + u64::from(slot) * run.size,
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

        for index in slabs {
            match &mut self.slabs[index] {
                Slab::Held { pages } => *pages += 1,
                slab => {
                    *slab = Slab::Held { pages: 1 };
                    self.set_free(index, false);
                }
            }
        }
        self.pinned.insert(page.offset, page.bytes);
    }

    /// The bytes of a held page left: the slabs it alone kept are free again.
    fn unpin(&mut self, offset: u64, bytes: u64) {
        let first = (offset / SLAB) as usize;
        let last = ((offset + bytes - 1) / SLAB) as usize;
        for index in first..(last + 1).min(self.slabs.len()) {
            let Slab::Held { pages } = &mut self.slabs[index] else {
                continue;
            };
            *pages -= 1;
            if *pages == 0 {
                self.slabs[index] = Slab::Free;
                self.set_free(index, true);
            }
        }
    }

    /// A page the base gave up: its slot is vacant, and a run whose last page left is free.
    fn release(&mut self, page: &Page) {
        if let Some(bytes) = self.pinned.remove(&page.offset) {
            self.unpin(page.offset, bytes);
            self.trim();
            return;
        }

        // A page of no run is none this allocator placed or adopted, and holds nothing of it.
        let Some(run) = self.run((page.offset / SLAB) as usize) else {
            return;
        };
        let head = run.start;
        let size = self.run_at(head).size;
        let slot = ((page.offset - head as u64 * SLAB) / size) as u32;
        if !self.run_at(head).taken(slot) {
            return;
        }

        self.mark(head, slot, false);
        if self.run_at(head).live == 0 {
            self.unmake(head);
        }
        // A run past the end that emptied leaves the slabs.
        self.trim();
    }
}

/// The slab allocator over every arena of the host.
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
}

impl Slabs {
    /// An allocator keeping a recurrent state's copy every `interval` positions.
    pub fn new(interval: u32) -> Self {
        Self {
            interval: interval.max(1),
            mirrors: Vec::new(),
            arenas: Vec::new(),
        }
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
    /// wake) and shrinks to make room, and the slabs it gained are placed in from then on.
    fn mirror(&mut self, arena: u32) -> &mut Mirror {
        let bytes = self
            .arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| known.bytes);
        let index = match self.mirrors.iter().position(|mirror| mirror.arena == arena) {
            Some(index) => {
                let mirror = &mut self.mirrors[index];
                if mirror.end != (bytes / SLAB) as usize {
                    mirror.resize(bytes);
                }
                index
            }
            None => {
                self.mirrors
                    .push(Mirror::new(arena, bytes, allocator::held(arena)));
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

impl Allocator for Slabs {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        self.begin(demands.iter().map(|demand| demand.arena));
        demands
            .iter()
            .map(|demand| {
                if demand.optional && !self.keeps(demand) {
                    return None;
                }

                // A page of no bytes is no page: it has no slot of any run.
                let size = size_of(demand.bytes, demand.align);
                if size == 0 {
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

        // One new run for every `slots` pages of a size that found none, in each arena.
        let mut sizes: BTreeMap<(u32, u64), u64> = BTreeMap::new();
        for demand in unplaced.iter().filter(|demand| !demand.optional) {
            let size = size_of(demand.bytes, demand.align);
            if size > 0 {
                *sizes.entry((demand.arena, size)).or_default() += 1;
            }
        }

        // The windows emptied in each arena, which no later size of the same arena empties again;
        // and the ranking of the last size's windows, kept current, which is the ranking of the
        // next size of the same arena whose runs span as many slabs.
        let mut moves = Vec::new();
        let mut emptied: BTreeMap<u32, Vec<Range<usize>>> = BTreeMap::new();
        let mut ranking: Option<(u32, Windows)> = None;
        for ((arena, size), pages) in sizes {
            let mirror = self.mirror(arena);
            let span = span_of(size);
            let runs = pages.div_ceil(span as u64 * SLAB / size);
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
                windows.take(&window);
                taken.push(window);
                moves.extend(moved);
            }
        }

        moves
    }

    fn room(&mut self, sizes: &[Room]) -> Vec<u64> {
        self.begin(sizes.iter().map(|size| size.arena));
        sizes
            .iter()
            .map(|asked| {
                let size = size_of(asked.bytes, asked.align);
                if size == 0 {
                    return asked.enough;
                }
                self.mirror(asked.arena)
                    .room(size, asked.bytes, asked.enough)
            })
            .collect()
    }
}

/// Registers the allocator, keeping a recurrent state's copy every `interval` positions.
pub fn register(interval: u32) {
    evoserve::register::allocator(Slabs::new(interval));
}

#[cfg(test)]
mod tests;
