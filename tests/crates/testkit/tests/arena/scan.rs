//! The slab allocator's rule for arenas of one-slab cells, which scans every slab for every page:
//! the oracle whose answers the indexed `slab` package must give, call for call. A migration's
//! moves are in flight until the base gives up one end of each: a run they leave takes no page in
//! its vacant slots meanwhile, and no window holding a run they leave or reach is emptied.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use hlse::allocator::{self, Allocator, Arena, Demand, Location, Move, Page, Room};

/// Bytes of a slab: the driver's allocation granularity on Hopper and Blackwell, so a slab is
/// also the quantum the arena grows and shrinks by when the device's quota changes.
pub(crate) const SLAB: u64 = 2 << 20;

#[derive(Clone, Debug)]
enum Slab {
    Free,
    /// The first slab of a run of `span` slabs holding slots of `size` bytes; `used[k]` tells
    /// whether slot `k` holds a page. `closing` counts the moves in flight out of the run (a
    /// closed run takes no page in its vacant slots), `arriving` those into it (neither is
    /// emptied while any is in flight).
    Head {
        size: u64,
        span: usize,
        used: Vec<bool>,
        live: u32,
        closing: u32,
        arriving: u32,
    },
    /// A later slab of the run that starts at slab `head`.
    Tail {
        head: usize,
    },
}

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

pub(crate) struct Slabs {
    interval: u32,
    /// The arena whose slabs `slabs` holds now; the others wait in `arenas`.
    arena: u32,
    slabs: Vec<Slab>,
    arenas: HashMap<u32, Vec<Slab>>,
    /// The moves in flight, by arena: each source's destination, and each destination's source.
    moving: HashMap<(u32, u64), u64>,
    arriving: HashMap<(u32, u64), u64>,
}

impl Slabs {
    /// An allocator keeping a recurrent state's copy every `interval` positions.
    pub(crate) fn new(interval: u32) -> Self {
        Self {
            interval: interval.max(1),
            arena: u32::MAX,
            slabs: Vec::new(),
            arenas: HashMap::new(),
            moving: HashMap::new(),
            arriving: HashMap::new(),
        }
    }

    /// Makes `arena`'s slabs the ones the methods below work on.
    fn enter(&mut self, arena: u32) {
        if self.arena == arena {
            return;
        }
        if self.arena != u32::MAX {
            self.arenas
                .insert(self.arena, std::mem::take(&mut self.slabs));
        }
        self.slabs = self.arenas.remove(&arena).unwrap_or_else(|| {
            let bytes = allocator::arenas()
                .into_iter()
                .find(|known| known.index == arena)
                .map_or(0, |known| known.bytes);
            vec![Slab::Free; (bytes / SLAB) as usize]
        });
        self.arena = arena;
    }

    fn slabs(&mut self) -> &mut Vec<Slab> {
        &mut self.slabs
    }

    /// The live bytes of slab `index`'s run, counted at its head.
    fn live(&self, index: usize) -> u64 {
        match &self.slabs[index] {
            Slab::Head { size, live, .. } => size * u64::from(*live),
            Slab::Free | Slab::Tail { .. } => 0,
        }
    }

    /// The run slab `index` belongs to, by its head and span; `None` for a free slab.
    fn run(&self, index: usize) -> Option<Range<usize>> {
        let head = match self.slabs[index] {
            Slab::Free => return None,
            Slab::Head { .. } => index,
            Slab::Tail { head } => head,
        };
        let Slab::Head { span, .. } = self.slabs[head] else {
            unreachable!("a tail names its run's head");
        };

        Some(head..head + span)
    }

    /// A slot for a page of `size` bytes in a run that lies outside `skip`.
    fn slot(&mut self, size: u64, skip: &Range<usize>) -> Option<u64> {
        let span = span_of(size);
        let count = self.slabs().len();
        let outside = |run: &Range<usize>| run.end <= skip.start || run.start >= skip.end;

        // The fullest run of the size with a free slot, else the first free run outside `skip`.
        let fullest = (0..count)
            .filter(|&index| {
                matches!(&self.slabs[index], Slab::Head { size: held, used, live, closing, .. }
                    if *held == size && (*live as usize) < used.len() && *closing == 0)
            })
            .filter(|&index| outside(&(index..index + span)))
            .max_by_key(|&index| self.live(index));
        let head = match fullest {
            Some(head) => head,
            None => {
                let head = (0..=count.checked_sub(span)?).find(|&head| {
                    outside(&(head..head + span))
                        && self.slabs[head..head + span]
                            .iter()
                            .all(|slab| matches!(slab, Slab::Free))
                })?;
                self.slabs[head] = Slab::Head {
                    size,
                    span,
                    used: vec![false; (span as u64 * SLAB / size) as usize],
                    live: 0,
                    closing: 0,
                    arriving: 0,
                };
                for slab in &mut self.slabs[head + 1..head + span] {
                    *slab = Slab::Tail { head };
                }
                head
            }
        };

        let Slab::Head { used, live, .. } = &mut self.slabs[head] else {
            unreachable!("the run chosen starts at its head");
        };
        let slot = used.iter().position(|taken| !taken)?;
        used[slot] = true;
        *live += 1;

        Some(head as u64 * SLAB + slot as u64 * size)
    }

    /// The pages of the runs inside `window`, by offset and size; `None` when a run crosses its
    /// edge, so the window cannot be emptied by moving whole pages out, or a move out of or into
    /// a run of it is in flight.
    fn pages_in(&self, window: &Range<usize>) -> Option<Vec<Page>> {
        let mut pages = Vec::new();
        for index in window.clone() {
            let Some(run) = self.run(index) else {
                continue;
            };
            if run.start < window.start || run.end > window.end {
                return None;
            }
            if let Slab::Head {
                size,
                used,
                closing,
                arriving,
                ..
            } = &self.slabs[index]
            {
                if *closing > 0 || *arriving > 0 {
                    return None;
                }
                let arena = self.arena;
                pages.extend(used.iter().enumerate().filter(|(_, taken)| **taken).map(
                    |(slot, _)| Page {
                        arena,
                        offset: index as u64 * SLAB + slot as u64 * size,
                        bytes: *size,
                    },
                ));
            }
        }

        Some(pages)
    }

    /// Empties the window of `span` slabs that holds the fewest live bytes and lies outside
    /// `taken`, by moving its pages to free slots of their sizes elsewhere; `None` when no
    /// window can be emptied.
    fn empty_window(
        &mut self,
        span: usize,
        taken: &[Range<usize>],
    ) -> Option<(Range<usize>, Vec<Move>)> {
        let count = self.slabs().len();
        let mut windows: Vec<(u64, usize)> = (0..=count.checked_sub(span)?)
            .filter(|&first| {
                taken
                    .iter()
                    .all(|run| first + span <= run.start || first >= run.end)
            })
            .map(|first| {
                (
                    (first..first + span).map(|index| self.live(index)).sum(),
                    first,
                )
            })
            .collect();
        windows.sort_unstable();

        for (_, first) in windows {
            let window = first..first + span;
            let Some(pages) = self.pages_in(&window) else {
                continue;
            };

            // Every page to a slot outside the window; a window whose pages do not all find
            // one leaves the mirror as it was.
            let before = self.slabs.clone();
            let moves: Option<Vec<Move>> = pages
                .iter()
                .map(|page| {
                    self.slot(page.bytes, &window).map(|offset| Move {
                        page: *page,
                        to: Location::Page(Page { offset, ..*page }),
                    })
                })
                .collect();
            match moves {
                Some(moves) => return Some((window, moves)),
                None => self.slabs = before,
            }
        }

        None
    }

    /// Counts one more (`by` 1) or one fewer (`by` -1) move in flight out of the run that
    /// holds `offset` (`out`), or into it.
    fn count(&mut self, offset: u64, out: bool, by: i32) {
        let Some(run) = self.run((offset / SLAB) as usize) else {
            return;
        };
        let Slab::Head {
            closing, arriving, ..
        } = &mut self.slabs[run.start]
        else {
            unreachable!("a run starts at its head");
        };
        let count = if out { closing } else { arriving };
        *count = count.wrapping_add_signed(by);
    }

    /// Records `moves`, which a migration chose, as in flight until the base gives up one end
    /// of each.
    fn close(&mut self, moves: &[Move]) {
        for chosen in moves {
            let Location::Page(to) = chosen.to else {
                continue;
            };
            self.count(chosen.page.offset, true, 1);
            self.count(to.offset, false, 1);
            self.moving
                .insert((self.arena, chosen.page.offset), to.offset);
            self.arriving
                .insert((self.arena, to.offset), chosen.page.offset);
        }
    }

    /// The base gave up `offset`: a move in flight out of it or into it ended.
    fn end(&mut self, offset: u64) {
        let arena = self.arena;
        let (from, to) = if let Some(to) = self.moving.remove(&(arena, offset)) {
            self.arriving.remove(&(arena, to));
            (offset, to)
        } else if let Some(from) = self.arriving.remove(&(arena, offset)) {
            self.moving.remove(&(arena, from));
            (from, offset)
        } else {
            return;
        };
        self.count(from, true, -1);
        self.count(to, false, -1);
    }

    fn keeps(&self, demand: &Demand) -> bool {
        demand.copy_of.is_some()
            || demand.position.is_multiple_of(self.interval)
            || demand.request.pending() == 0
    }
}

impl hlse::Checkpointable for Slabs {}

impl Allocator for Slabs {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        demands
            .iter()
            .map(|demand| {
                if demand.optional && !self.keeps(demand) {
                    return None;
                }

                self.enter(demand.arena);
                self.slot(size_of(demand.bytes, demand.align), &(0..0))
            })
            .collect()
    }

    fn deallocate(&mut self, pages: &[Page]) {
        for page in pages {
            self.enter(page.arena);
            self.end(page.offset);
            let run = self
                .run((page.offset / SLAB) as usize)
                .expect("the base deallocates only pages it placed");
            let Slab::Head {
                size, used, live, ..
            } = &mut self.slabs[run.start]
            else {
                unreachable!("a run starts at its head");
            };
            used[((page.offset - run.start as u64 * SLAB) / *size) as usize] = false;
            *live -= 1;
            if *live == 0 {
                for slab in &mut self.slabs[run] {
                    *slab = Slab::Free;
                }
            }
        }
    }

    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
        // One new run for every `slots` pages of a size that found none, in each arena.
        let mut sizes: BTreeMap<(u32, u64), u64> = BTreeMap::new();
        for demand in unplaced.iter().filter(|demand| !demand.optional) {
            *sizes
                .entry((demand.arena, size_of(demand.bytes, demand.align)))
                .or_default() += 1;
        }

        let mut moves = Vec::new();
        let mut windows: HashMap<u32, Vec<Range<usize>>> = HashMap::new();
        for ((arena, size), pages) in sizes {
            self.enter(arena);
            let span = span_of(size);
            let runs = pages.div_ceil(span as u64 * SLAB / size);
            let taken = windows.entry(arena).or_default();
            for _ in 0..runs {
                let Some((window, emptied)) = self.empty_window(span, taken) else {
                    return moves;
                };
                self.close(&emptied);
                taken.push(window);
                moves.extend(emptied);
            }
        }

        moves
    }

    /// An empty arena of the described bytes holds whole slabs, and each size's pages fill runs
    /// of `span_of` slabs each.
    fn holds(&self, arenas: &[Arena], pages: &[Room]) -> bool {
        let mut taken: BTreeMap<u32, u64> = BTreeMap::new();
        for asked in pages.iter().filter(|asked| asked.enough > 0) {
            let size = size_of(asked.bytes, asked.align);
            let span = span_of(size) as u64;
            let runs = asked.enough.div_ceil(span * SLAB / size);
            *taken.entry(asked.arena).or_default() += runs * span;
        }
        taken.iter().all(|(&index, &slabs)| {
            arenas
                .iter()
                .find(|arena| arena.index == index)
                .is_some_and(|arena| slabs <= arena.bytes / SLAB)
        })
    }
}
