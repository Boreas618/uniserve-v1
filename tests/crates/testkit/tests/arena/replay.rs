//! The step loop of the comparison of the allocators with SGLang's unified memory, under the same
//! rules SGLang's own allocator was replayed by:
//!
//! - each step first admits waiting requests in arrival order while each one's prompt pages and
//!   its per-request pages can all be placed;
//! - then gives every running request the pages of one more block (64 output positions); a
//!   request whose pages cannot be placed preempts the request admitted last, whose pages are
//!   given up and which waits again at the head of the queue;
//! - a request that has its output gives up every page.
//!
//! Placing asks the allocator; pages it leaves without room make the base ask it which pages
//! to migrate, move what it names, and ask again once. At the end of every step the base also
//! asks it, with nothing unplaced, for the moves it wants on its own. The core's checks
//! ([`Arena`]) hold every offset and every move.

use std::collections::{HashMap, VecDeque};

use evoserve::allocator::{Allocator, Demand, Location, Move, Page};
use evoserve::request::{Request, RequestId};

use crate::arena::{Arena, Ended, Private, Retired};

/// The alignment every page is read at.
const ALIGN: u64 = 256;

/// The context of the pages a request asks for every 64 positions (its appended contexts), and
/// of those it keeps once (its overwritten contexts).
const BLOCK: usize = 0;
const REQUEST: usize = 1;

/// One request of a trace.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Arrival {
    pub(crate) arrival: u32,
    pub(crate) prompt: u32,
    pub(crate) output: u32,
}

/// The pages one model's declared contexts ask of one GPU's arena, in bytes: every 64 positions
/// of a request (one per layer and field of each appended context), and once a request.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub(crate) per_block: Vec<u64>,
    pub(crate) per_request: Vec<u64>,
}

impl Model {
    /// Qwen3.6-35B-A3B on one GPU: 10 attention layers of 2 KV heads of 256 (BF16) a block, and
    /// 30 gated delta layers of 16 key and 32 value heads a request, each a 128 × 128 F32 state
    /// matrix per value head and a BF16 convolution window of the last 3 inputs.
    pub(crate) fn qwen36() -> Self {
        let kv = 2 * 64 * 2 * 256 * 2;
        let matrix = 32 * 128 * 128 * 4;
        let window = 3 * (2 * 16 * 128 + 32 * 128) * 2;

        Self {
            per_block: vec![kv; 10],
            per_request: [vec![matrix; 30], vec![window; 30]].concat(),
        }
    }
}

/// What a replay measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Measures {
    pub(crate) steps: u64,
    pub(crate) mean_running: f64,
    pub(crate) peak_running: usize,
    pub(crate) preempted: u64,
    pub(crate) moved_bytes: u64,
    /// Offsets the core refused: an allocator's mistakes, which cost room and never a page.
    pub(crate) refused: u64,
    /// The bytes live pages hold at the step the most requests ran, over the arena's bytes.
    pub(crate) held_at_peak: f64,
}

struct Running {
    id: u64,
    prompt: u32,
    output: u32,
    generated: u32,
    pages: Vec<Private>,
}

struct Base<'a> {
    arena: Arena,
    allocator: &'a mut dyn Allocator,
    ended: Ended,
    measures: Measures,
}

impl Base<'_> {
    /// Gives up `pages` at once: no step that may read them is in flight while the loop places.
    fn release(&mut self, pages: Vec<Private>) {
        let retired: Vec<Retired> = pages
            .into_iter()
            .map(|page| self.arena.retire(page))
            .collect();
        let freed: Vec<Page> = retired
            .into_iter()
            .map(|retired| {
                self.arena
                    .free(retired, &self.ended)
                    .expect("the steps that read it ended")
            })
            .collect();
        self.allocator.deallocate(&freed);
    }

    /// Places one page of each `(context, bytes)` of `pages` for request `id` up to `position`;
    /// `None`, with nothing placed, when they do not all fit after migrating once.
    fn place(
        &mut self,
        id: u64,
        pages: &[(usize, u64)],
        position: u32,
        running: &mut [Running],
    ) -> Option<Vec<Private>> {
        let arena = self.arena.index();
        let demands = |pages: &[(usize, u64)]| -> Vec<Demand> {
            pages
                .iter()
                .map(|&(context, bytes)| Demand {
                    request: Request::new(RequestId(id), None),
                    context,
                    arena,
                    bytes,
                    align: ALIGN,
                    position,
                    optional: false,
                    copy_of: None,
                })
                .collect()
        };

        for attempt in 0..2 {
            let asked = demands(pages);
            let offsets = self.allocator.allocate(&asked);

            let mut placed = Vec::new();
            let mut unplaced = Vec::new();
            for (demand, offset) in asked.into_iter().zip(offsets) {
                match offset.map(|offset| self.arena.place(offset, demand.bytes, ALIGN)) {
                    Some(Ok(page)) => placed.push(page),
                    Some(Err(_)) => {
                        self.measures.refused += 1;
                        unplaced.push(demand);
                    }
                    None => unplaced.push(demand),
                }
            }
            if unplaced.is_empty() {
                return Some(placed);
            }

            // Nothing of a page placed in this step was read: it goes back at once.
            let undone: Vec<Page> = placed
                .into_iter()
                .map(|page| self.arena.undo(page))
                .collect();
            self.allocator.deallocate(&undone);
            if attempt == 1 {
                return None;
            }
            self.migrate(&unplaced, running);
        }

        None
    }

    /// Asks the allocator which pages to move for `unplaced` (none at a step's end), and moves
    /// them.
    fn migrate(&mut self, unplaced: &[Demand], running: &mut [Running]) {
        let moves = self.allocator.migrate(unplaced);
        if moves.is_empty() {
            return;
        }

        let mut owners: HashMap<u64, (usize, usize)> = HashMap::new();
        for (holder, request) in running.iter().enumerate() {
            for (index, page) in request.pages.iter().enumerate() {
                owners.insert(page.page().offset, (holder, index));
            }
        }

        let mut sources = Vec::new();
        for planned in moves {
            let Some((to, &(holder, index))) =
                self.target(&planned).zip(owners.get(&planned.page.offset))
            else {
                self.measures.refused += 1;
                continue;
            };
            let page = std::mem::replace(&mut running[holder].pages[index], placeholder());
            match self.arena.relocate(page, to, ALIGN) {
                Ok((moved, source)) => {
                    self.measures.moved_bytes += planned.page.bytes;
                    owners.remove(&planned.page.offset);
                    owners.insert(to, (holder, index));
                    running[holder].pages[index] = moved;
                    sources.push(source);
                }
                Err((page, _)) => {
                    self.measures.refused += 1;
                    running[holder].pages[index] = page;
                }
            }
        }

        let freed: Vec<Page> = sources
            .into_iter()
            .map(|source| {
                self.arena
                    .free(source, &self.ended)
                    .expect("the steps that read it ended")
            })
            .collect();
        self.allocator.deallocate(&freed);
    }

    /// The offset a move names in this arena; `None` for a move the replay cannot make: to a
    /// tier or another arena (the replay holds one arena and no tier), or to a place of other
    /// bytes than the page's.
    fn target(&self, planned: &Move) -> Option<u64> {
        match &planned.to {
            Location::Page(to)
                if planned.page.arena == self.arena.index()
                    && to.arena == self.arena.index()
                    && to.bytes == planned.page.bytes =>
            {
                Some(to.offset)
            }
            _ => None,
        }
    }
}

/// A page standing in for one being moved; never read.
fn placeholder() -> Private {
    let mut arena = Arena::new(ALIGN);
    arena
        .place(0, ALIGN, ALIGN)
        .expect("an empty arena holds one page")
}

/// Replays `trace` for `model` over an arena of `arena` bytes with `allocator`. The allocator's
/// base functions are the caller's to serve.
pub(crate) fn replay(
    trace: &[Arrival],
    model: &Model,
    arena: u64,
    allocator: &mut dyn Allocator,
) -> Measures {
    let mut base = Base {
        arena: Arena::new(arena),
        allocator,
        ended: {
            let mut arena = Arena::new(0);
            arena.end_step()
        },
        measures: Measures::default(),
    };

    let mut arrivals: VecDeque<(u64, Arrival)> = trace
        .iter()
        .copied()
        .enumerate()
        .map(|(id, arrival)| (id as u64, arrival))
        .collect();
    let mut waiting: VecDeque<(u64, Arrival)> = VecDeque::new();
    let mut running: Vec<Running> = Vec::new();
    let mut running_sum = 0;
    let block: Vec<(usize, u64)> = model
        .per_block
        .iter()
        .map(|&bytes| (BLOCK, bytes))
        .collect();

    while !arrivals.is_empty() || !waiting.is_empty() || !running.is_empty() {
        let step = base.measures.steps;
        while arrivals
            .front()
            .is_some_and(|(_, arrival)| u64::from(arrival.arrival) <= step)
        {
            waiting.push_back(arrivals.pop_front().expect("a front was found"));
        }

        // Admit in arrival order while the prompt's pages and the request's own fit.
        while let Some(&(id, arrival)) = waiting.front() {
            let blocks = arrival.prompt.div_ceil(64) as usize;
            let asked: Vec<(usize, u64)> = (0..blocks)
                .flat_map(|_| block.iter().copied())
                .chain(model.per_request.iter().map(|&bytes| (REQUEST, bytes)))
                .collect();
            let Some(pages) = base.place(id, &asked, arrival.prompt, &mut running) else {
                break;
            };
            waiting.pop_front();
            running.push(Running {
                id,
                prompt: arrival.prompt,
                output: arrival.output,
                generated: 0,
                pages,
            });
        }

        // One more block for every running request; a request that finds no room preempts the
        // one admitted last.
        let mut index = 0;
        while index < running.len() {
            let (id, position) = (
                running[index].id,
                running[index].prompt + running[index].generated + 64,
            );
            match base.place(id, &block, position, &mut running) {
                Some(pages) => {
                    running[index].pages.extend(pages);
                    running[index].generated += 64;
                    index += 1;
                }
                None => {
                    let victim = running.pop().expect("the request itself runs");
                    base.measures.preempted += 1;
                    waiting.push_front((
                        victim.id,
                        Arrival {
                            arrival: 0,
                            prompt: victim.prompt,
                            output: victim.output,
                        },
                    ));
                    base.release(victim.pages);
                }
            }
        }

        let (done, kept): (Vec<Running>, Vec<Running>) = running
            .into_iter()
            .partition(|request| request.generated >= request.output);
        running = kept;
        for request in done {
            base.release(request.pages);
        }

        // The moves the allocator wants on its own, with every page of the step placed.
        base.migrate(&[], &mut running);

        assert!(base.arena.disjoint(), "the core keeps held ranges apart");
        base.arena.launch();
        base.ended = base.arena.end_step();
        base.measures.steps += 1;
        running_sum += running.len();
        if running.len() > base.measures.peak_running {
            base.measures.peak_running = running.len();
            base.measures.held_at_peak = base.arena.held() as f64 / arena as f64;
        }
        assert!(
            base.measures.steps < 100_000,
            "the replay makes no progress"
        );
    }

    base.measures.mean_running =
        (running_sum as f64 / base.measures.steps as f64 * 100.0).round() / 100.0;
    base.measures
}
