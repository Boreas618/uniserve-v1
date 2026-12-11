//! CPU cost of the arena ledger's inputs on a full arena.
//!
//! Drives one [`Arenas`] the way the buffer pool drives it on a scheduler whose device arena is
//! full: `held` live pages of one size class, then the inputs whose cost the pool thread pays per
//! request (a release, a move's end, an allocation answer, and the `Advance` the pool gives every
//! ledger at the end of each such input), and one shortage episode of `moves` moves whose sources
//! are retired under stamps not yet reached, as the steps that read them are still in flight.
//!
//! Run with `cargo bench -p hlse-core --bench ledger [-- <held> <moves>]`; each line is the
//! mean and the maximum time of one input kind, in microseconds.

// The benchmark times the machine's inputs with the host's clock, which the machine itself never
// reads, and a setup step that fails is its failure report.
#![expect(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    clippy::expect_used,
    reason = "benchmark times inputs with the host clock and panics on setup failure"
)]

use std::time::{Duration, Instant};

use hlse_core::Machine;
use hlse_core::buffer_pool::arena::{Arenas, Demand, Input, Output, Page, Stamp};
use hlse_core::storage::{GroupId, Location, Medium, OwnerId};

const OWNER: (u32, u16) = (1, 0);
const GROUP: GroupId = GroupId(0);
const ARENA: u32 = 0;
/// A KV block's page of a hybrid model's attention layers: 0.6875 MiB.
const PAGE: u64 = 704 << 10;
const ALIGN: u64 = 4096;

fn demand(block: usize, bytes: u64) -> (usize, Demand) {
    (
        block,
        Demand {
            owner: OwnerId(block as u64),
            context: 0,
            position: 64,
            arena: ARENA,
            bytes,
            align: ALIGN,
            optional: false,
            copy_of: None,
        },
    )
}

/// Times of one input kind.
#[derive(Default)]
struct Times {
    samples: Vec<Duration>,
}

impl Times {
    fn time<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.samples.push(start.elapsed());
        out
    }

    fn report(&self, name: &str) {
        if self.samples.is_empty() {
            return;
        }
        let total: Duration = self.samples.iter().sum();
        let mean = total.as_secs_f64() * 1e6 / self.samples.len() as f64;
        let max = self
            .samples
            .iter()
            .max()
            .map_or(0.0, |d| d.as_secs_f64() * 1e6);
        println!(
            "{name:<34} n={:<6} mean {mean:>10.2} us   max {max:>10.2} us   total {:>9.2} ms",
            self.samples.len(),
            total.as_secs_f64() * 1e3
        );
    }
}

/// A ledger and the batch sequence of its one group.
struct Bench {
    arenas: Arenas,
    /// The last batch launched (stated to write the owner's pages).
    launched: u64,
    /// The last batch whose workers ended.
    completed: u64,
    next_block: usize,
    /// Live pages by block, in placement order.
    live: Vec<(usize, Page)>,
}

impl Bench {
    fn stamp(&self, seq: u64) -> Stamp {
        (OWNER.0, GROUP, seq)
    }

    fn drain(&mut self) -> Vec<Output> {
        let mut outputs = Vec::new();
        while let Some(output) = self.arenas.next() {
            outputs.push(output);
        }
        outputs
    }

    /// A step that needs `blocks` one-page blocks, answered at `offsets` (`None`: no room).
    /// Returns the open `Allocate` question's answer input without taking it.
    fn step(&mut self, blocks: usize) -> Vec<Output> {
        self.launched += 1;
        let demands = (0..blocks)
            .map(|i| demand(self.next_block + i, PAGE))
            .collect();
        self.next_block += blocks;
        self.arenas.take(Input::Step {
            stamp: self.stamp(self.launched),
            queue: OWNER,
            demands,
        });
        self.drain()
    }

    /// The `Advance` the pool gives every ledger at the end of an input that gives pages up
    /// (`BufferPool::return_due`): the group's word again, which raises nothing.
    fn return_due(&mut self) -> Vec<Output> {
        self.arenas.take(Input::Advance {
            client: OWNER.0,
            group: GROUP,
            completed: self.completed,
        });
        self.drain()
    }

    /// A batch ended. The ledger, idle, then asks `migrate(&[])` for the moves its allocator
    /// wants on its own; the allocator wants none.
    fn advance(&mut self, completed: u64) -> Vec<Output> {
        self.completed = completed;
        self.arenas.take(Input::Advance {
            client: OWNER.0,
            group: GROUP,
            completed,
        });
        let mut kept = Vec::new();
        for output in self.drain() {
            match output {
                Output::Migrate(q) if q.unplaced().is_empty() => {
                    self.arenas.take(q.answer_ledger(Vec::new()));
                    kept.extend(self.drain());
                }
                other => kept.push(other),
            }
        }
        kept
    }
}

fn allocate(outputs: Vec<Output>) -> Option<hlse_core::buffer_pool::arena::Allocate> {
    outputs.into_iter().find_map(|o| match o {
        Output::Allocate(q) => Some(q),
        _ => None,
    })
}

/// The arena's slots of `PAGE` bytes: every 16th is left free, so the arena has free bytes
/// spread over it but no window a larger page fits.
fn hole(slot: u64) -> bool {
    slot % 16 == 15
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let held = args.first().copied().unwrap_or(10_000);
    let moves = args.get(1).copied().unwrap_or(500);
    let commits = args.get(2).copied().unwrap_or(257);
    let slots = held as u64 * 16 / 15 + 16;
    let arenas =
        Arenas::new(OWNER, &vec![(ARENA, Medium::Device, slots * PAGE)]).expect("one arena");
    let mut b = Bench {
        arenas,
        launched: 0,
        completed: 0,
        next_block: 1,
        live: Vec::new(),
    };

    let mut t_step = Times::default();
    let mut t_answer_fill = Times::default();
    let mut t_answer_full = Times::default();
    let mut t_release = Times::default();
    let mut t_return_due = Times::default();
    let mut t_migrated = Times::default();
    let mut t_finished = Times::default();
    let mut t_return_due_move = Times::default();
    let mut t_grow_behind = Times::default();

    // Fill: steps of 16 one-page blocks, each placed in the lowest slot left.
    let mut slot: u64 = 0;
    while b.live.len() < held {
        let n = 16.min(held - b.live.len());
        let first = b.next_block;
        let question = allocate(t_step.time(|| b.step(n))).expect("an allocate question");
        let mut pages = Vec::with_capacity(n);
        while pages.len() < n {
            if !hole(slot) {
                pages.push(Page {
                    arena: ARENA,
                    offset: slot * PAGE,
                    bytes: PAGE,
                });
            }
            slot += 1;
        }
        let input = question.answer_ledger(pages.iter().map(|p| Some(p.offset)).collect());
        let times = if b.live.len() + n >= held * 9 / 10 {
            &mut t_answer_full
        } else {
            &mut t_answer_fill
        };
        times.time(|| b.arenas.take(input));
        b.drain();
        b.live
            .extend(pages.into_iter().enumerate().map(|(i, p)| (first + i, p)));
        let c = b.launched;
        b.advance(c);
    }
    assert_eq!(b.arenas.refusals(), 0, "the fill places every page");

    // Releases at full occupancy, spread over the arena: a block gives its page up (its readers
    // ended), the pool's `return_due` returns it, and the allocator places a new block there.
    for r in 0..200 {
        let at = (r * 7919) % b.live.len();
        let (block, page) = b.live.swap_remove(at);
        t_release.time(|| {
            b.arenas.take(Input::Release {
                block,
                pages: vec![page],
                after: Vec::new(),
            })
        });
        b.drain();
        t_return_due.time(|| b.return_due());
        let first = b.next_block;
        let question = allocate(b.step(1)).expect("an allocate question");
        let input = question.answer_ledger(vec![Some(page.offset)]);
        t_answer_full.time(|| b.arenas.take(input));
        b.drain();
        b.live.push((first, page));
        let c = b.launched;
        b.advance(c);
    }

    // A step behind the per-block `Commit`s of a publish: each is a pool input whose ledger work
    // is the `return_due` with nothing due; then the step's `Grow` and its allocation answer.
    {
        let (block, page) = b.live.swap_remove(b.live.len() / 3);
        b.arenas.take(Input::Release {
            block,
            pages: vec![page],
            after: Vec::new(),
        });
        b.drain();
        b.return_due();
        let first = b.next_block;
        let outputs = t_grow_behind.time(|| {
            for _ in 0..commits {
                b.return_due();
            }
            let question = allocate(b.step(1)).expect("an allocate question");
            b.arenas
                .take(question.answer_ledger(vec![Some(page.offset)]));
            b.drain()
        });
        assert!(
            outputs.iter().any(|o| matches!(o, Output::Place(_))),
            "the step is placed"
        );
        b.live.push((first, page));
        let c = b.launched;
        b.advance(c);
    }

    // The shortage episode: a step needs a page larger than any free window, the allocator finds
    // none and names `moves` moves of live pages, spread over the arena, into the free slots
    // between them. Each move ends after the batches that read its source ended, so the pool's
    // `return_due` returns the source at once.
    let big = demand(b.next_block, 16 * PAGE);
    b.next_block += 1;
    b.launched += 1;
    let s = b.stamp(b.launched);
    b.arenas.take(Input::Step {
        stamp: s,
        queue: OWNER,
        demands: vec![big],
    });
    let question = allocate(b.drain()).expect("an allocate question");
    b.arenas.take(question.answer_ledger(vec![None]));
    let migrate = b
        .drain()
        .into_iter()
        .find_map(|o| match o {
            Output::Migrate(q) => Some(q),
            _ => None,
        })
        .expect("a migrate question");
    let holes: Vec<u64> = (0..slot).filter(|&s| hole(s)).collect();
    let chosen: Vec<(Page, Location)> = (0..moves)
        .map(|i| {
            let (_, from) = b.live[i * (b.live.len() / moves)];
            let to = holes[i * (holes.len() / moves)];
            (
                from,
                Location::Page(Page {
                    arena: ARENA,
                    offset: to * PAGE,
                    bytes: PAGE,
                }),
            )
        })
        .collect();
    let input = migrate.answer_ledger(chosen);
    let outputs = t_migrated.time(|| {
        b.arenas.take(input);
        b.drain()
    });
    let started: Vec<_> = outputs
        .into_iter()
        .filter_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .collect();
    assert_eq!(started.len(), moves, "every move is accepted");
    for m in started {
        let after = vec![b.stamp(b.completed)];
        let input = m.finished_ledger(true, after);
        t_finished.time(|| b.arenas.take(input));
        b.drain();
        t_return_due_move.time(|| b.return_due());
    }
    assert_eq!(b.arenas.refusals(), 0, "the ledger refuses nothing");

    let ranges: usize = b.arenas.arenas().iter().map(|a| a.held().len()).sum();
    println!("ledger: {held} live pages, {moves} moves, {ranges} ranges at the end");
    t_step.report("Step (fill)");
    t_answer_fill.report("Answered allocate (<90% full)");
    t_answer_full.report("Answered allocate (>=90% full)");
    t_release.report("Release (one page)");
    t_return_due.report("return_due after a release");
    t_migrated.report("Migrated (all moves)");
    t_finished.report("Finished (move end)");
    t_return_due_move.report("return_due after a move end");
    t_grow_behind.report(&format!("Step behind {commits} return_dues"));
}
