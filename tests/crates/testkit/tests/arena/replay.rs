//! The step loop of the comparison of the allocators with SGLang's unified memory, under the same
//! rules SGLang's own allocator was replayed by, through the core's buffer pool:
//!
//! - each step first admits waiting requests in arrival order while each one's prompt pages and
//!   its per-request pages can all be placed;
//! - then gives every running request the pages of one more block (64 output positions); a
//!   request whose pages cannot be placed preempts the request admitted last, whose pages are
//!   given up and which waits again at the head of the queue;
//! - a request that has its output gives up every page.
//!
//! A request is an owner of the pool's one session, attached to its one group; placing its
//! pages is a `Grow` of the positions it reaches, and giving them up its `Detach`. The pool's
//! arena ledger asks the allocator: pages it leaves without room make the ledger ask it which
//! pages to migrate, move what it names and ask again once, and the end of every step asks it,
//! with nothing unplaced, for the moves it wants on its own. Every offset and every move the
//! allocator names is checked by the ledger, which refuses what breaks its invariants; this
//! loop is the backend that carries the pool's outputs out: it answers the questions from the
//! allocator, ends the moves, gives the freed places back to the allocator, and writes each
//! batch's end into the group's word. Every step runs with no batch in flight while it places,
//! as the published replay's did: a move's copy and a page's release wait for nothing.

use std::collections::VecDeque;

use hlse::allocator::{Allocator, Demand, Location, Page};
use hlse::request::{Request as View, RequestId as ViewId};
use hlse_core::buffer_pool::{BufferPool, Input, Output};
use hlse_core::machine::Machine;
use hlse_core::storage::{
    self, Class, Completion, Context, Group, GroupId, Medium, Open, OwnerId, Region, Request,
    RequestId, VERSIONS,
};

/// The alignment every page is read at.
const ALIGN: u64 = 256;

/// The largest unit the arena's region numbers its memory in: a 2 MiB mapping granule.
const GRANULE: u64 = 2 << 20;

/// The class of the overwritten context of a model that keeps state per request.
const OVERWRITTEN: u8 = 1;

/// The session, its one scheduler's queue pair and its one group.
const CLIENT: u32 = 1;
const QUEUE: (u32, u16) = (CLIENT, 0);
const GROUP: GroupId = GroupId(0);

/// The layout's regions: the arena of the group's pages, and its slot rows.
const ARENA: u8 = 0;
const SLOTS: u8 = 1;

/// The rows an owner is attached with: more than the workload ever runs at once.
const ROWS: u32 = 4096;

/// The class of stored trajectories, which the workload has none of. Classes 0 and 1 are the
/// pages a request asks for every 64 positions (its appended contexts) and those it keeps once
/// (its overwritten contexts).
const TRAJECTORY: u8 = 2;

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
    pub(crate) name: &'static str,
    pub(crate) per_block: Vec<u64>,
    pub(crate) per_request: Vec<u64>,
}

/// `count` pages of `bytes`.
fn pages(count: usize, bytes: u64) -> Vec<u64> {
    vec![bytes; count]
}

/// The keys and values of one attention layer over 64 positions: `heads` heads of `dim`, BF16.
fn kv(heads: u64, dim: u64) -> u64 {
    2 * 64 * heads * dim * 2
}

/// The pages of `layers` gated delta layers: each layer's `value_heads` matrices of 128 × 128
/// F32, and the BF16 convolution window of the last 3 inputs of its channels (`2 × key_heads ×
/// 128` keys and queries, `value_heads × 128` values).
fn gated_delta(layers: usize, key_heads: u64, value_heads: u64) -> Vec<u64> {
    let matrices = value_heads * 128 * 128 * 4;
    let window = 3 * (2 * key_heads * 128 + value_heads * 128) * 2;

    [pages(layers, matrices), pages(layers, window)].concat()
}

impl Model {
    /// Every model the comparison and the consistency check run, as its package and checkpoint
    /// declare its contexts.
    pub(crate) fn all() -> Vec<Self> {
        vec![
            Self {
                name: "Qwen3-32B",
                per_block: pages(64, kv(8, 128)),
                per_request: Vec::new(),
            },
            Self {
                name: "Qwen3.5-4B",
                per_block: pages(8, kv(4, 256)),
                per_request: gated_delta(24, 16, 32),
            },
            Self::qwen36(),
            Self {
                name: "Qwen3.6-35B-A3B-MTP",
                per_block: pages(11, kv(2, 256)),
                per_request: gated_delta(30, 16, 32),
            },
            Self {
                name: "Qwen3.8-27B",
                per_block: pages(16, kv(4, 256)),
                per_request: gated_delta(48, 16, 48),
            },
            Self {
                name: "DeepSeek-V4.1",
                per_block: [
                    pages(17, 64 * 16 * 2),
                    pages(17, 64 * 16 * 2),
                    pages(17, 64 * 1216 * 2),
                ]
                .concat(),
                per_request: Vec::new(),
            },
            Self {
                name: "MiniMax-H3",
                per_block: vec![64 * 5120 * 2, 64 * 5376 * 2],
                per_request: vec![24 * 107 * 4032 * 4, 64 * 601 * 4],
            },
        ]
    }

    /// Qwen3.6-35B-A3B on one GPU: 10 attention layers of 2 KV heads of 256 (BF16) a block, and
    /// 30 gated delta layers of 16 key and 32 value heads a request, each a 128 × 128 F32 state
    /// matrix per value head and a BF16 convolution window of the last 3 inputs.
    pub(crate) fn qwen36() -> Self {
        let kv = 2 * 64 * 2 * 256 * 2;
        let matrix = 32 * 128 * 128 * 4;
        let window = 3 * (2 * 16 * 128 + 32 * 128) * 2;

        Self {
            name: "Qwen3.6-35B-A3B",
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
    /// Offsets and moves the core refused: an allocator's mistakes, which cost room and never a
    /// page.
    pub(crate) refused: u64,
    /// The bytes live pages hold at the step the most requests ran, over the arena's bytes.
    pub(crate) held_at_peak: f64,
}

struct Running {
    owner: OwnerId,
    prompt: u32,
    output: u32,
    generated: u32,
}

/// The backend of the pool: the allocator it asks, the numbers of the queue pair's requests and
/// owners, and the group's batches.
struct Backend<'a> {
    pool: BufferPool,
    allocator: &'a mut dyn Allocator,
    /// The number of the last request and of the last owner taken on the queue pair.
    request: u64,
    owner: u64,
    /// The last batch the group's workers ended, and the bytes of its pages the pool holds.
    completed: u64,
    held: u64,
    measures: Measures,
    /// The context classes a step grows, the appended one first: the per-request state's too
    /// when the model keeps one.
    contexts: Vec<u8>,
}

/// How a `Grow` of one owner ended.
enum Grown {
    Placed,
    Short,
}

impl Backend<'_> {
    /// Takes one queue-pair request under the next number, and carries out what it leads to.
    fn submit(&mut self, request: Request) -> Vec<Completion> {
        self.request += 1;
        let id = RequestId(self.request);
        Machine::take(
            &mut self.pool,
            Input::Request {
                queue: QUEUE,
                id,
                request,
                budget: usize::MAX,
            },
        );
        self.carry_out(id)
    }

    /// The group's workers read their word again, or wrote one more ended batch into it.
    fn advance(&mut self, completed: u64) -> Vec<Completion> {
        self.completed = completed;
        Machine::take(
            &mut self.pool,
            Input::Advance {
                client: CLIENT,
                group: GROUP,
                completed,
            },
        );
        self.carry_out(RequestId(0))
    }

    /// Carries out every output the pool gives until it gives none, and returns the completions
    /// of request `id`. A question is answered by the allocator, a move ends once its copy did
    /// (no batch is in flight), freed places go back to the allocator; once nothing is left to
    /// carry out, the group's word is read again, so that the bytes moves and releases left,
    /// whose readers all ended, return.
    fn carry_out(&mut self, id: RequestId) -> Vec<Completion> {
        let mut completions = Vec::new();
        let mut inputs: VecDeque<Input> = VecDeque::new();
        // Whether the word was read again and nothing left since.
        let mut settled = false;
        loop {
            while let Some(output) = self.pool.next() {
                settled = false;
                match output {
                    Output::Completion {
                        queue,
                        id: answered,
                        completion,
                    } => {
                        assert_eq!(queue, QUEUE);
                        if answered == RequestId(0)
                            && let Completion::Undone { pages } = completion
                        {
                            let pages: Vec<Page> = pages.into_iter().map(page).collect();
                            self.allocator.deallocate(&pages);
                        } else if answered == id {
                            completions.push(completion);
                        }
                    }
                    Output::Allocate(question) => {
                        if let Some(held) = question.held() {
                            assert!(
                                held.is_empty(),
                                "the arena holds nothing before its first question"
                            );
                        }
                        let demands: Vec<Demand> =
                            question.demands().iter().map(|(_, d)| demand(d)).collect();
                        let offsets = self.allocator.allocate(&demands);
                        inputs.push_back(question.answer(offsets));
                    }
                    Output::Migrate(question) => {
                        let unplaced: Vec<Demand> =
                            question.unplaced().iter().map(|(_, d)| demand(d)).collect();
                        let moves: Vec<_> = self
                            .allocator
                            .migrate(&unplaced)
                            .into_iter()
                            .map(|planned| (place(planned.page), location(&planned.to)))
                            .collect();
                        // The bytes the allocator moves: every move it names, as the comparison
                        // counts them. The pool copies a page moved twice in one answer once.
                        self.measures.moved_bytes +=
                            moves.iter().map(|(page, _)| page.bytes).sum::<u64>();
                        inputs.push_back(question.answer(moves));
                    }
                    Output::Move(moved) => inputs.push_back(moved.finished(true, Vec::new())),
                    Output::Freed { queue, pages } => {
                        assert_eq!(queue, QUEUE);
                        let pages: Vec<Page> = pages.into_iter().map(page).collect();
                        self.allocator.deallocate(&pages);
                    }
                    Output::Fixed {
                        queue,
                        pages,
                        fixed,
                    } => {
                        assert_eq!(queue, QUEUE);
                        let pages: Vec<Page> = pages.into_iter().map(page).collect();
                        self.allocator.fix(&pages, fixed);
                    }
                    Output::Refused { count, .. } => self.measures.refused += count,
                    other => panic!("the replay carries out no {other:?}"),
                }
            }
            if let Some(input) = inputs.pop_front() {
                Machine::take(&mut self.pool, input);
                continue;
            }
            if settled {
                return completions;
            }
            // Read the word again: retired bytes whose readers ended return, and a shortage
            // waiting for them asks again.
            settled = true;
            Machine::take(
                &mut self.pool,
                Input::Advance {
                    client: CLIENT,
                    group: GROUP,
                    completed: self.completed,
                },
            );
        }
    }

    /// Places the pages of `owner` up to position `through` for the batch of the step that
    /// starts, after its contexts' pages up to the position it holds: its appended context's
    /// blocks through `through`, and its overwritten context's live page alone, the reach 0 of
    /// a step that keeps no checkpoint, as the comparison's requests keep one state each.
    fn grow(&mut self, owner: OwnerId, through: u32) -> Grown {
        let completions = self.submit(Request::Grow {
            group: GROUP,
            stamp: self.completed + 1,
            items: vec![(
                owner,
                self.contexts
                    .iter()
                    .map(|&class| match class {
                        OVERWRITTEN => (class, 0),
                        _ => (class, through),
                    })
                    .collect(),
            )],
        });
        match &completions[..] {
            [
                Completion::Place {
                    owner: placed,
                    blocks,
                    ..
                },
            ] => {
                assert_eq!(*placed, owner);
                self.held += blocks
                    .iter()
                    .flat_map(|(_, _, pages)| pages)
                    .map(|page| page.bytes)
                    .sum::<u64>();
                Grown::Placed
            }
            [Completion::Shortage { owner: short, .. }] => {
                assert_eq!(*short, Some(owner));
                Grown::Short
            }
            other => panic!("a grow completes once, placed or short: {other:?}"),
        }
    }

    /// A new owner of the group.
    fn attach(&mut self) -> OwnerId {
        self.owner += 1;
        let owner = OwnerId(self.owner);
        let completions = self.submit(Request::Attach {
            owner,
            group: GROUP,
        });
        assert!(
            matches!(completions[..], [Completion::Attached { .. }]),
            "{completions:?}"
        );
        owner
    }

    /// The owner gives up every page it holds, `bytes` of them: no batch that may read them is
    /// in flight.
    fn detach(&mut self, owner: OwnerId, bytes: u64) {
        let completions = self.submit(Request::Detach {
            owner,
            after: Vec::new(),
        });
        assert!(
            matches!(completions[..], [Completion::Done]),
            "{completions:?}"
        );
        self.held -= bytes;
    }
}

/// The allocator's demand for a demand the pool states.
fn demand(stated: &hlse_core::buffer_pool::arena::Demand) -> Demand {
    Demand {
        request: View::new(ViewId(stated.owner.0), None),
        context: stated.context as usize,
        arena: stated.arena,
        bytes: stated.bytes,
        align: stated.align,
        position: stated.position,
        optional: stated.optional,
        copy_of: stated.copy_of.map(|location| match location {
            storage::Location::Page(at) => Location::Page(page(at)),
            storage::Location::Tier(tier) => Location::Tier(tier.to_string()),
        }),
    }
}

fn page(stated: storage::Page) -> Page {
    Page {
        arena: stated.arena,
        offset: stated.offset,
        bytes: stated.bytes,
    }
}

fn place(page: Page) -> storage::Page {
    storage::Page {
        arena: page.arena,
        offset: page.offset,
        bytes: page.bytes,
    }
}

/// Where a move the allocator names goes, as the pool states it: a tier the replay registers
/// none of is named by no number the ledger knows.
fn location(to: &Location) -> storage::Location {
    match to {
        Location::Page(at) => storage::Location::Page(place(*at)),
        Location::Tier(_) => storage::Location::Tier(u32::MAX),
    }
}

/// The pool of one session over an arena of `arena` bytes: one group, whose classes are the
/// model's contexts, and the arena granted and sized as the comparison's.
fn pool(model: &Model, arena: u64) -> BufferPool {
    let mut pool = BufferPool::new((u64::MAX, u64::MAX));
    // The region's unit is the largest power of two that divides the arena, up to a granule, so
    // that the region holds exactly the arena's bytes: the comparison's arena need not be whole
    // granules.
    let unit = (1u64 << arena.trailing_zeros()).min(GRANULE);
    let units = u32::try_from(arena / unit).expect("the arena numbers its units in u32");

    let region = |name: &str, unit_bytes, reserved, limit| Region {
        name: name.to_owned(),
        tier: Medium::Device,
        space: name.to_owned(),
        unit_bytes,
        part_bytes: unit_bytes,
        reserved,
        units: 0,
        limit,
        segments: Vec::new(),
        memory: String::new(),
    };
    let class = |context, pages: &[u64]| Class {
        units: 0,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
        context,
        pages: pages.iter().map(|&bytes| (bytes, ALIGN)).collect(),
    };
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("arena", unit, 0, units),
            region("slots", 1, 1, ROWS + 1),
        ],
        classes: vec![
            class(Some(Context::Appended { positions: 64 }), &model.per_block),
            // A model that keeps nothing per request declares no overwritten context.
            if model.per_request.is_empty() {
                class(None, &[])
            } else {
                class(Some(Context::Overwritten), &model.per_request)
            },
            class(None, &[]),
        ],
        trajectory: TRAJECTORY,
        groups: vec![Group {
            id: GROUP,
            memory: "gpu".to_owned(),
            slots: SLOTS,
            regions: vec![
                vec![ARENA],
                if model.per_request.is_empty() {
                    Vec::new()
                } else {
                    vec![ARENA]
                },
                Vec::new(),
            ],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GROUP]],
    };

    Machine::take(
        &mut pool,
        Input::Admit {
            client: CLIENT,
            open,
        },
    );
    match pool.next() {
        Some(Output::Admitted(Ok(_))) => {}
        other => panic!("the session is admitted: {other:?}"),
    }

    // The admission numbers the spaces the layout states for the first time in the order it
    // states them, from the lowest number of a pool that holds none: the arena's is 0, the slot
    // rows' 1. Neither region states units of its own, so the admission grants them no quota;
    // the arena's space gets its bytes, and the slot rows' space its rows past the reserved one.
    pool.take(Input::Grant {
        space: 0,
        offset: 0,
        bytes: arena,
    });
    pool.take(Input::Grant {
        space: 1,
        offset: 1,
        bytes: u64::from(ROWS),
    });
    pool
}

/// Replays `trace` for `model` over an arena of `arena` bytes with `allocator`, through the
/// core's buffer pool. The allocator's base functions are the caller's to serve.
pub(crate) fn replay(
    trace: &[Arrival],
    model: &Model,
    arena: u64,
    allocator: &mut dyn Allocator,
) -> Measures {
    let mut base = Backend {
        pool: pool(model, arena),
        allocator,
        request: 0,
        owner: 0,
        completed: 0,
        held: 0,
        measures: Measures::default(),
        contexts: if model.per_request.is_empty() {
            vec![0]
        } else {
            vec![0, OVERWRITTEN]
        },
    };

    // The slot rows enter their region, and the arena takes its bytes.
    let rows = base.submit(Request::SetTarget {
        arena: u32::from(SLOTS),
        bytes: u64::from(ROWS),
    });
    assert_eq!(
        rows,
        [Completion::Resized {
            bytes: u64::from(ROWS)
        }]
    );
    let sized = base.submit(Request::SetTarget {
        arena: u32::from(ARENA),
        bytes: arena,
    });
    assert_eq!(sized, [Completion::Resized { bytes: arena }]);

    let block_bytes: u64 = model.per_block.iter().sum();
    let request_bytes: u64 = model.per_request.iter().sum();
    let held_by = |request: &Running| -> u64 {
        u64::from((request.prompt + request.generated).div_ceil(64)) * block_bytes + request_bytes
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

    while !arrivals.is_empty() || !waiting.is_empty() || !running.is_empty() {
        let step = base.measures.steps;
        while arrivals
            .front()
            .is_some_and(|(_, arrival)| u64::from(arrival.arrival) <= step)
        {
            waiting.push_back(arrivals.pop_front().expect("a front was found"));
        }

        // Admit in arrival order while the prompt's pages and the request's own fit.
        while let Some(&(_, arrival)) = waiting.front() {
            let owner = base.attach();
            match base.grow(owner, arrival.prompt) {
                Grown::Placed => {}
                Grown::Short => {
                    // Nothing of a short grow is held: the owner leaves holding nothing.
                    base.detach(owner, 0);
                    break;
                }
            }
            waiting.pop_front();
            running.push(Running {
                owner,
                prompt: arrival.prompt,
                output: arrival.output,
                generated: 0,
            });
        }

        // One more block for every running request; a request that finds no room preempts the
        // one admitted last.
        let mut index = 0;
        while index < running.len() {
            let (owner, through) = (
                running[index].owner,
                running[index].prompt + running[index].generated + 64,
            );
            match base.grow(owner, through) {
                Grown::Placed => {
                    running[index].generated += 64;
                    index += 1;
                }
                Grown::Short => {
                    let victim = running.pop().expect("the request itself runs");
                    base.measures.preempted += 1;
                    waiting.push_front((
                        victim.owner.0,
                        Arrival {
                            arrival: 0,
                            prompt: victim.prompt,
                            output: victim.output,
                        },
                    ));
                    base.detach(victim.owner, held_by(&victim));
                }
            }
        }

        let (done, kept): (Vec<Running>, Vec<Running>) = running
            .into_iter()
            .partition(|request| request.generated >= request.output);
        running = kept;
        for request in done {
            base.detach(request.owner, held_by(&request));
        }

        // The step's batch ends: the ledger asks the allocator for the moves it wants on its
        // own, with every page of the step placed.
        base.advance(base.completed + 1);
        assert_eq!(
            base.pool.check(),
            Ok(()),
            "the pool's records agree with its ledger"
        );

        base.measures.steps += 1;
        running_sum += running.len();
        if running.len() > base.measures.peak_running {
            base.measures.peak_running = running.len();
            base.measures.held_at_peak = base.held as f64 / arena as f64;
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
