//! Bands: an allocator with SGLang's unified memory layout. Pages of a model's first context
//! (its appended keys and values) fill the arena from its end downwards, pages of every other
//! context from its start upwards, and the free bytes between the two frontiers serve either.
//! A page takes a free range inside its band (a hole), the one farthest from the gap first,
//! before it grows its band into the gap.
//!
//! When pages find no room, the other band moves its pages nearest the gap into its own holes
//! farther out, one page at a time, until the gap holds the bytes missing. SGLang's urgent
//! compaction instead packs every live page of a band toward its end.
//!
//! Each arena has its own two bands. Like SGLang, the allocator keeps no optional page (no
//! recurrent state checkpoint, no host copy) and moves nothing while every page has room.
//!
//! The first time it names an arena, the allocator reads the pages the base already holds there
//! ([`allocator::held`]) and takes the largest free range between them as the gap: the pages
//! below it are the lower band, those above it the upper one, and the free ranges on either side
//! their holes. It records each page and free range as the base delivers them, a batch at a time,
//! and splits them at the gap once the last came, so learning an arena another epoch filled costs
//! each batch its own share of the call's budget.

use std::collections::{BTreeMap, HashMap};

use hlse::allocator::{self, Allocator, Demand, Location, Move, Page};

/// The context whose pages fill the arena from its end.
const HIGH: usize = 0;

#[derive(Debug, Default)]
struct Band {
    /// Live pages by offset, and their bytes.
    pages: BTreeMap<u64, u64>,
    /// Free ranges inside the band by offset, and their bytes.
    holes: BTreeMap<u64, u64>,
}

impl Band {
    fn add_hole(&mut self, offset: u64, bytes: u64) {
        let (mut start, mut end) = (offset, offset + bytes);
        if let Some((&before, &length)) = self.holes.range(..start).next_back()
            && before + length == start
        {
            self.holes.remove(&before);
            start = before;
        }
        if let Some(length) = self.holes.remove(&end) {
            end += length;
        }
        self.holes.insert(start, end - start);
    }

    /// Takes `bytes` from the start of the hole of `length` bytes at `offset`.
    fn take_hole(&mut self, offset: u64, length: u64, bytes: u64) {
        self.holes.remove(&offset);
        if length > bytes {
            self.holes.insert(offset + bytes, length - bytes);
        }
    }
}

/// One arena's two bands.
#[derive(Debug)]
struct Layout {
    /// The arena's number, which every page this layout records lies in.
    arena: u32,
    /// The band that grows upwards ends at `low`; the one that grows downwards starts at `high`.
    low: u64,
    high: u64,
    lower: Band,
    upper: Band,
}

impl Layout {
    /// An arena of `bytes` bytes in which the base holds `held`, which come by offset
    /// ([`allocator::held`]) and are recorded as they come.
    fn new(arena: u32, bytes: u64, held: impl IntoIterator<Item = Page>) -> Self {
        // Every page inside the arena and every free range between them, by offset, and the
        // largest free range (the lowest of equal ones), which is the gap. Pages come by offset,
        // so the free ranges are the spaces between consecutive pages, never side by side, and
        // each is a hole as it stands.
        let mut pages = BTreeMap::new();
        let mut holes = BTreeMap::new();
        let mut gap: Option<(u64, u64)> = None;
        let mut free = |start: u64, end: u64, holes: &mut BTreeMap<u64, u64>| {
            holes.insert(start, end - start);
            if gap.is_none_or(|(low, high)| end - start > high - low) {
                gap = Some((start, end));
            }
        };

        let mut end = 0;
        for page in held {
            if page.bytes == 0 || page.end() > bytes {
                continue;
            }
            if page.offset > end {
                free(end, page.offset, &mut holes);
            }
            end = end.max(page.end());
            pages.insert(page.offset, page.bytes);
        }
        if bytes > end {
            free(end, bytes, &mut holes);
        }

        // The gap is no band's hole; the pages and holes below it are the lower band's, those
        // above it the upper band's. Splitting a map visits its nodes, not its entries.
        let (low, high) = gap.unwrap_or((bytes, bytes));
        holes.remove(&low);
        let upper = Band {
            pages: pages.split_off(&high),
            holes: holes.split_off(&high),
        };
        let lower = Band { pages, holes };

        Self {
            arena,
            low,
            high,
            lower,
            upper,
        }
    }

    fn place(&mut self, context: usize, bytes: u64) -> Option<u64> {
        if context == HIGH {
            let hole = self
                .upper
                .holes
                .iter()
                .rev()
                .find(|(_, length)| **length >= bytes)
                .map(|(&offset, &length)| (offset, length));
            let offset = match hole {
                Some((offset, length)) => {
                    self.upper.take_hole(offset, length, bytes);
                    offset
                }
                None if self.high - self.low >= bytes => {
                    self.high -= bytes;
                    self.high
                }
                None => return None,
            };
            self.upper.pages.insert(offset, bytes);
            Some(offset)
        } else {
            let hole = self
                .lower
                .holes
                .iter()
                .find(|(_, length)| **length >= bytes)
                .map(|(&offset, &length)| (offset, length));
            let offset = match hole {
                Some((offset, length)) => {
                    self.lower.take_hole(offset, length, bytes);
                    offset
                }
                None if self.high - self.low >= bytes => {
                    self.low += bytes;
                    self.low - bytes
                }
                None => return None,
            };
            self.lower.pages.insert(offset, bytes);
            Some(offset)
        }
    }

    /// Moves the upper band's lowest pages into its holes above them until its lowest live page
    /// starts at least `wanted` bytes above the lower band's frontier.
    fn shrink_upper(&mut self, wanted: u64, moves: &mut Vec<Move>) {
        while let Some((&offset, &bytes)) = self.upper.pages.first_key_value() {
            if offset >= self.low + wanted {
                return;
            }
            let Some((to, length)) = self
                .upper
                .holes
                .iter()
                .rev()
                .find(|(start, length)| **start > offset && **length >= bytes)
                .map(|(&start, &length)| (start, length))
            else {
                return;
            };
            self.upper.take_hole(to, length, bytes);
            self.upper.pages.remove(&offset);
            self.upper.pages.insert(to, bytes);
            moves.push(self.relocation(offset, bytes, to));
        }
    }

    /// Moves the lower band's highest pages into its holes below them until its highest live
    /// page ends at least `wanted` bytes below the upper band's frontier.
    fn shrink_lower(&mut self, wanted: u64, moves: &mut Vec<Move>) {
        while let Some((&offset, &bytes)) = self.lower.pages.last_key_value() {
            if offset + bytes + wanted <= self.high {
                return;
            }
            let Some((to, length)) = self
                .lower
                .holes
                .iter()
                .find(|(start, length)| **start + bytes <= offset && **length >= bytes)
                .map(|(&start, &length)| (start, length))
            else {
                return;
            };
            self.lower.take_hole(to, length, bytes);
            self.lower.pages.remove(&offset);
            self.lower.pages.insert(to, bytes);
            moves.push(self.relocation(offset, bytes, to));
        }
    }

    /// The move of the page at `offset` to `to`, in this layout's arena.
    fn relocation(&self, offset: u64, bytes: u64, to: u64) -> Move {
        let page = Page {
            arena: self.arena,
            offset,
            bytes,
        };
        Move {
            page,
            to: Location::Page(Page { offset: to, ..page }),
        }
    }

    fn free(&mut self, page: &Page) {
        if page.offset < self.low {
            self.lower.pages.remove(&page.offset);
            self.lower.add_hole(page.offset, page.bytes);
            // A hole at the frontier returns to the gap.
            while let Some((&offset, &length)) = self.lower.holes.last_key_value() {
                if offset + length != self.low {
                    break;
                }
                self.lower.holes.remove(&offset);
                self.low = offset;
            }
        } else {
            self.upper.pages.remove(&page.offset);
            self.upper.add_hole(page.offset, page.bytes);
            while let Some(length) = self.upper.holes.remove(&self.high) {
                self.high += length;
            }
        }
    }

    /// The moves that open the gap for the required pages of `unplaced`, all in this arena.
    fn open(&mut self, unplaced: &[&Demand]) -> Vec<Move> {
        let wanted = |context: fn(usize) -> bool| -> u64 {
            unplaced
                .iter()
                .filter(|demand| !demand.optional && context(demand.context))
                .map(|demand| size_of(demand))
                .sum()
        };

        let mut moves = Vec::new();
        let upper = wanted(|context| context == HIGH);
        let lower = wanted(|context| context != HIGH);
        // The gap must hold both bands' missing bytes; the band that is not short gives way.
        if lower > 0 {
            self.shrink_upper(lower + upper, &mut moves);
        }
        if upper > 0 {
            self.shrink_lower(upper + lower, &mut moves);
        }

        moves
    }
}

/// A demand's bytes rounded up to its alignment.
fn size_of(demand: &Demand) -> u64 {
    let align = demand.align.max(1);
    demand.bytes.div_ceil(align) * align
}

/// SGLang's layout in every arena of the host.
#[derive(Debug, Default)]
pub struct Bands {
    layouts: HashMap<u32, Layout>,
}

impl Bands {
    pub fn new() -> Self {
        Self::default()
    }

    /// The layout of arena `arena`, made from the arena's bytes and the pages the base holds
    /// there the first time it is named; an arena the host does not state has no bytes.
    fn layout(&mut self, arena: u32) -> &mut Layout {
        self.layouts.entry(arena).or_insert_with(|| {
            let bytes = allocator::arenas()
                .into_iter()
                .find(|known| known.index == arena)
                .map_or(0, |known| known.bytes);
            Layout::new(arena, bytes, allocator::held(arena))
        })
    }
}

impl hlse::Checkpointable for Bands {}

impl Allocator for Bands {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        demands
            .iter()
            .map(|demand| {
                if demand.optional {
                    return None;
                }
                self.layout(demand.arena)
                    .place(demand.context, size_of(demand))
            })
            .collect()
    }

    fn deallocate(&mut self, pages: &[Page]) {
        for page in pages {
            self.layout(page.arena).free(page);
        }
    }

    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
        let mut arenas: BTreeMap<u32, Vec<&Demand>> = BTreeMap::new();
        for demand in unplaced {
            arenas.entry(demand.arena).or_default().push(demand);
        }

        let mut moves = Vec::new();
        for (arena, demands) in arenas {
            moves.extend(self.layout(arena).open(&demands));
        }

        moves
    }
}

/// Registers the allocator.
pub fn register() {
    hlse::register::policy::allocator(Bands::new());
}

#[cfg(test)]
mod tests;
