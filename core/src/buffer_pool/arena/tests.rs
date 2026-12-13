//! The arena ledger driven the way a backend drives it: steps that ask for pages, an allocator
//! that answers, workers that carry placements and moves out, and groups whose batches end.

use std::collections::{BTreeMap, VecDeque};

use super::*;
use crate::machine::drain;

const OWNER: QueueId = (1, 0);
const GROUP: GroupId = GroupId(0);
const DEVICE: u32 = 0;
const HOST: u32 = 1;

fn stamp(seq: u64) -> Stamp {
    (OWNER.0, GROUP, seq)
}

fn demand(block: BlockId, arena: u32, bytes: u64, align: u64) -> (BlockId, Demand) {
    (
        block,
        Demand {
            owner: OwnerId(block as u64),
            context: 0,
            position: 64,
            arena,
            bytes,
            align,
            optional: false,
            copy_of: None,
        },
    )
}

fn ledger(device: u64, host: u64) -> Arenas {
    Arenas::new(
        OWNER,
        &vec![(DEVICE, Medium::Device, device), (HOST, Medium::Host, host)],
    )
    .expect("two arenas under distinct numbers")
}

/// What the arenas hold, arena by arena.
fn held(arenas: &Arenas) -> Vec<Vec<Held>> {
    arenas
        .arenas()
        .iter()
        .map(|arena| arena.held().to_vec())
        .collect()
}

/// I1 as a reader of the ledger sees it: every arena's ranges in order, apart, inside it and
/// aligned.
fn assert_apart(arenas: &Arenas) {
    for arena in arenas.arenas() {
        let mut end = 0;
        for range in arena.held() {
            assert!(range.offset >= end, "{range:?} meets the range before it");
            assert!(range.bytes > 0 && range.offset % range.align == 0);
            end = range.offset + range.bytes;
            assert!(end <= arena.bytes(), "{range:?} reaches past the arena");
        }
    }
}

/// The hold of the range at `page`, if the arenas hold one there.
fn hold_at(arenas: &Arenas, page: Page) -> Option<Hold> {
    arenas
        .arenas()
        .iter()
        .find(|arena| arena.index() == page.arena)?
        .held()
        .iter()
        .find(|range| range.offset == page.offset && range.bytes == page.bytes)
        .map(|range| range.hold)
}

/// Places `demands` as one step at the offsets given, and returns the outputs of the answer.
fn place(
    arenas: &mut Arenas,
    seq: u64,
    demands: Vec<(BlockId, Demand)>,
    offsets: Vec<Option<u64>>,
) -> Vec<Output> {
    arenas.take(Input::Step {
        stamp: stamp(seq),
        queue: OWNER,
        demands,
    });
    let Some(Output::Allocate(question)) = arenas.next() else {
        panic!("a step's demands are asked");
    };
    arenas.take(question.answer_ledger(offsets));
    drain(arenas)
}

#[test]
fn an_answer_or_a_report_the_ledger_did_not_ask_for_changes_nothing() {
    let mut arenas = ledger(1 << 20, 1 << 20);
    arenas.take(Input::Step {
        stamp: stamp(1),
        queue: OWNER,
        demands: vec![demand(1, DEVICE, 4096, 4096)],
    });
    let Some(Output::Allocate(question)) = arenas.next() else {
        panic!("a step's demands are asked");
    };
    let asked = question.id();
    arenas.take(question.answer_ledger(vec![Some(0)]));
    assert!(matches!(drain(&mut arenas)[..], [Output::Place(_)]));
    let before = held(&arenas);

    // A replayed answer to the closed question, an answer to a question never put, moves for no
    // `migrate`, and the end of a move never handed out: each is refused and changes nothing.
    let unasked = [
        Input::Answered(Answered {
            id: asked,
            offsets: vec![Some(8192)],
        }),
        Input::Answered(Answered {
            id: asked + 100,
            offsets: vec![Some(8192)],
        }),
        Input::Migrated(Migrated {
            id: asked,
            moves: vec![(
                Page {
                    arena: DEVICE,
                    offset: 0,
                    bytes: 4096,
                },
                Location::Tier(0),
            )],
        }),
        Input::Finished(Finished {
            id: 77,
            ok: true,
            after: vec![stamp(1)],
        }),
    ];
    for (count, input) in unasked.into_iter().enumerate() {
        arenas.take(input);
        let outputs = drain(&mut arenas);
        assert!(
            matches!(&outputs[..], [Output::Refused(refused)] if refused.count() == 1),
            "{outputs:?}"
        );
        assert_eq!(arenas.refusals(), count as u64 + 1);
        assert_eq!(held(&arenas), before);
        assert!(arenas.flights().is_empty());
        assert_eq!(*arenas.question(), Question::Idle);
    }
}

#[test]
fn bytes_a_page_left_wait_for_its_readers() {
    let mut arenas = ledger(1 << 20, 1 << 20);
    let page = Page {
        arena: DEVICE,
        offset: 0,
        bytes: 4096,
    };
    place(
        &mut arenas,
        1,
        vec![demand(1, DEVICE, 4096, 4096)],
        vec![Some(0)],
    );

    // The block gives its page up while the batch of step 5 may still read it; the retired page
    // is stated fixed until `Advance` frees it.
    arenas.take(Input::Release {
        block: 1,
        pages: vec![page],
        after: vec![stamp(5)],
    });
    assert_eq!(fixity(&drain(&mut arenas)), [(OWNER, vec![page], true)]);
    assert!(matches!(hold_at(&arenas, page), Some(Hold::Retired { .. })));

    // Until then its bytes are no one's to place: the offset is refused, the block undone.
    let outputs = place(
        &mut arenas,
        2,
        vec![demand(2, DEVICE, 4096, 4096)],
        vec![Some(0)],
    );
    assert!(
        outputs
            .iter()
            .any(|output| matches!(output, Output::Refused(_)))
    );
    assert!(
        !outputs
            .iter()
            .any(|output| matches!(output, Output::Place(_)))
    );
    let Some(Output::Migrate(question)) = outputs
        .into_iter()
        .find(|output| matches!(output, Output::Migrate(_)))
    else {
        panic!("a required block without room asks for moves");
    };
    arenas.take(question.answer_ledger(Vec::new()));
    let Some(Output::Allocate(again)) = arenas.next() else {
        panic!("with nothing to move, the episode asks again");
    };
    arenas.take(again.answer_ledger(vec![None]));
    assert!(matches!(drain(&mut arenas)[..], [Output::Shortage(_)]));

    // A batch before step 5 ends: still held. Step 5 ends: returned, and the allocator learns it.
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 4,
    });
    assert!(
        !drain(&mut arenas)
            .iter()
            .any(|output| matches!(output, Output::Deallocate(_)))
    );
    assert!(matches!(hold_at(&arenas, page), Some(Hold::Retired { .. })));
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 5,
    });
    let outputs = drain(&mut arenas);
    let freed: Vec<&Deallocate> = outputs
        .iter()
        .filter_map(|output| match output {
            Output::Deallocate(freed) => Some(freed),
            _ => None,
        })
        .collect();
    assert_eq!(freed.len(), 1);
    assert_eq!(freed[0].pages(), [page]);
    assert_eq!(hold_at(&arenas, page), None);
    assert_apart(&arenas);
}

#[test]
fn a_move_repoints_its_block_only_when_it_ends_well() {
    let mut arenas = ledger(1 << 20, 1 << 20);
    let device = Page {
        arena: DEVICE,
        offset: 0,
        bytes: 8192,
    };
    let host = Page {
        arena: HOST,
        offset: 16384,
        bytes: 8192,
    };
    place(
        &mut arenas,
        1,
        vec![demand(1, DEVICE, 8192, 4096)],
        vec![Some(0)],
    );
    arenas.take(Input::Step {
        stamp: stamp(3),
        queue: OWNER,
        demands: Vec::new(),
    });

    // At a step's end the allocator moves the page to the host.
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 1,
    });
    let Some(Output::Migrate(question)) = arenas.next() else {
        panic!("a step's end asks for moves");
    };
    assert!(question.unplaced().is_empty());
    arenas.take(question.answer_ledger(vec![(device, Location::Page(host))]));
    let Some(Output::Move(mv)) = arenas.next() else {
        panic!("an accepted move leaves as a move");
    };
    assert_eq!(
        fixity(&drain(&mut arenas)),
        [(OWNER, vec![device, host], true)]
    );
    // I3: the copy waits for every batch stated to write the owner's pages.
    assert_eq!(mv.stamps(), [stamp(3)]);
    assert_eq!(hold_at(&arenas, device), Some(Hold::Live(1)));
    assert!(matches!(hold_at(&arenas, host), Some(Hold::Moving { .. })));

    // It ends well: the block's page is the host's (unfixed now that it is live and not moving),
    // the device's waits for its readers.
    arenas.take(mv.finished_ledger(true, vec![stamp(4)]));
    let outputs = drain(&mut arenas);
    assert!(
        matches!(&outputs[..], [Output::Repointed(moved), Output::Fixed(unfixed)]
            if moved.from() == device
                && moved.to() == Location::Page(host)
                && unfixed.pages() == [host]
                && !unfixed.fixed())
    );
    assert_eq!(hold_at(&arenas, host), Some(Hold::Live(1)));
    assert!(matches!(
        hold_at(&arenas, device),
        Some(Hold::Retired { .. })
    ));
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 4,
    });
    let outputs = drain(&mut arenas);
    assert!(
        outputs
            .iter()
            .any(|output| matches!(output, Output::Deallocate(freed) if freed.pages() == [device]))
    );
    assert_eq!(hold_at(&arenas, device), None);

    // A move back that fails frees its destination and keeps the block's page where it was.
    let Some(Output::Migrate(question)) = outputs
        .into_iter()
        .find(|output| matches!(output, Output::Migrate(_)))
    else {
        panic!("a step's end asks for moves");
    };
    arenas.take(question.answer_ledger(vec![(host, Location::Page(device))]));
    let Some(Output::Move(mv)) = arenas.next() else {
        panic!("an accepted move leaves as a move");
    };
    assert_eq!(
        fixity(&drain(&mut arenas)),
        [(OWNER, vec![host, device], true)]
    );
    arenas.take(mv.finished_ledger(false, vec![stamp(5)]));
    let outputs = drain(&mut arenas);
    assert!(
        matches!(&outputs[..], [Output::Deallocate(freed), Output::Fixed(unfixed)]
            if freed.pages() == [device] && unfixed.pages() == [host] && !unfixed.fixed())
    );
    assert_eq!(hold_at(&arenas, host), Some(Hold::Live(1)));
    assert_eq!(hold_at(&arenas, device), None);
    assert_eq!(arenas.refusals(), 0);
    assert_apart(&arenas);
}

/// A first-fit allocator over the free ranges of each arena.
struct FirstFit {
    free: BTreeMap<u32, Vec<(u64, u64)>>,
    calls: u64,
    /// Whether, on every other call, every seventh page is sent onto the page before it, and the
    /// place it should have used given back to its own records.
    errs: bool,
}

impl FirstFit {
    fn new(arenas: &Arenas, errs: bool) -> Self {
        let free = arenas
            .arenas()
            .iter()
            .map(|arena| (arena.index(), vec![(0, arena.bytes())]))
            .collect();
        Self {
            free,
            calls: 0,
            errs,
        }
    }

    fn take(&mut self, arena: u32, bytes: u64, align: u64) -> Option<u64> {
        let free = self.free.get_mut(&arena)?;
        let index = free.iter().position(|&(start, length)| {
            let at = start.div_ceil(align) * align;
            at + bytes <= start + length
        })?;
        let (start, length) = free.remove(index);
        let at = start.div_ceil(align) * align;
        if at + bytes < start + length {
            free.insert(index, (at + bytes, start + length - at - bytes));
        }
        if at > start {
            free.insert(index, (start, at - start));
        }
        Some(at)
    }

    fn give(&mut self, page: Page) {
        let free = self
            .free
            .get_mut(&page.arena)
            .expect("an arena of the owner");
        free.push((page.offset, page.bytes));
        free.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (start, length) in free.drain(..) {
            match merged.last_mut() {
                Some(last) if last.0 + last.1 == start => last.1 += length,
                _ => merged.push((start, length)),
            }
        }
        *free = merged;
    }

    fn allocate(&mut self, demands: &[(BlockId, Demand)]) -> Vec<Option<u64>> {
        self.calls += 1;
        let offsets: Vec<Option<u64>> = demands
            .iter()
            .map(|(_, demand)| self.take(demand.arena, demand.bytes, demand.align))
            .collect();
        if !self.errs || self.calls.is_multiple_of(2) {
            return offsets;
        }
        let mut last = None;
        let mut chosen = Vec::new();
        for (index, (offset, (_, demand))) in offsets.into_iter().zip(demands).enumerate() {
            match (offset, last) {
                (Some(offset), Some(previous)) if index % 7 == 6 => {
                    self.give(Page {
                        arena: demand.arena,
                        offset,
                        bytes: demand.bytes,
                    });
                    chosen.push(Some(previous));
                }
                _ => {
                    last = offset.or(last);
                    chosen.push(offset);
                }
            }
        }
        chosen
    }
}

/// One request of the workload: a recurrent state page, then one block of two KV pages a step
/// until it has `blocks`.
struct Running {
    blocks: usize,
    state: Option<BlockId>,
    kv: Vec<BlockId>,
    /// The block asked for and not placed yet.
    asked: Option<BlockId>,
}

/// Drives the ledger through a workload with `allocator`: every step asks for the next block of
/// each running request, admits waiting requests while fewer than six run, ends the requests
/// that have their blocks, and ends its batch. A shortage preempts the request admitted last.
/// Checks I1 after every input and that every `Place` names its block's live pages; returns the
/// steps taken once every request ended.
fn replay(arenas: &mut Arenas, allocator: &mut FirstFit, requests: &[usize]) -> u64 {
    let mut waiting: VecDeque<usize> = (0..requests.len()).collect();
    let mut running: Vec<(usize, Running)> = Vec::new();
    let mut pages: BTreeMap<BlockId, Vec<Page>> = BTreeMap::new();
    let mut owners: BTreeMap<BlockId, usize> = BTreeMap::new();
    let mut next_block: BlockId = 1;
    let mut events: VecDeque<Input> = VecDeque::new();

    for step in 1..10_000u64 {
        while running.len() < 6 {
            let Some(request) = waiting.pop_front() else {
                break;
            };
            running.push((
                request,
                Running {
                    blocks: requests[request],
                    state: None,
                    kv: Vec::new(),
                    asked: None,
                },
            ));
        }
        // The pages of this step: a new request's state page, then its next KV block.
        let mut demands = Vec::new();
        for (request, run) in &mut running {
            if run.asked.is_some() || (run.state.is_some() && run.kv.len() == run.blocks) {
                continue;
            }
            let block = next_block;
            next_block += 1;
            owners.insert(block, *request);
            run.asked = Some(block);
            if run.state.is_none() {
                demands.push(demand(block, DEVICE, 64 << 10, 64 << 10));
            } else {
                demands.push(demand(block, DEVICE, 16 << 10, 16 << 10));
                demands.push(demand(block, DEVICE, 16 << 10, 16 << 10));
            }
        }
        events.push_back(Input::Step {
            stamp: stamp(step),
            queue: OWNER,
            demands,
        });

        while let Some(input) = events.pop_front() {
            arenas.take(input);
            assert_apart(arenas);
            for output in drain(arenas) {
                match output {
                    Output::Allocate(question) => {
                        let offsets = allocator.allocate(question.demands());
                        events.push_back(question.answer_ledger(offsets));
                    }
                    Output::Migrate(question) => {
                        events.push_back(question.answer_ledger(Vec::new()))
                    }
                    Output::Place(placed) => {
                        // The workers write the pages; each is its block's live page.
                        for page in placed.pages() {
                            assert_eq!(hold_at(arenas, *page), Some(Hold::Live(placed.block())));
                        }
                        let request = owners[&placed.block()];
                        pages.insert(placed.block(), placed.pages().to_vec());
                        match running.iter_mut().find(|(r, _)| *r == request) {
                            Some((_, run)) if run.asked == Some(placed.block()) => {
                                run.asked = None;
                                if run.state.is_none() {
                                    run.state = Some(placed.block());
                                } else {
                                    run.kv.push(placed.block());
                                }
                            }
                            // A block of a request that gave way meanwhile goes at once.
                            _ => events.push_back(Input::Release {
                                block: placed.block(),
                                pages: pages.remove(&placed.block()).expect("just placed"),
                                after: vec![stamp(step)],
                            }),
                        }
                    }
                    Output::Deallocate(freed) => {
                        for page in freed.pages() {
                            allocator.give(*page);
                        }
                    }
                    Output::Shortage(short) => {
                        // The blocks short are asked again at the next step.
                        for (block, _) in short.unplaced() {
                            let request = owners[block];
                            if let Some((_, run)) = running.iter_mut().find(|(r, _)| *r == request)
                            {
                                if run.asked == Some(*block) {
                                    run.asked = None;
                                }
                            }
                        }
                        // The request admitted last gives way, and waits again first.
                        let (request, run) = running.pop().expect("a request asked");
                        for block in run.state.into_iter().chain(run.kv) {
                            events.push_back(Input::Release {
                                block,
                                pages: pages.remove(&block).expect("a placed block"),
                                after: vec![stamp(step)],
                            });
                        }
                        waiting.push_front(request);
                    }
                    Output::Refused(_) | Output::Unpublished(_) | Output::Fixed(_) => {}
                    Output::Move(_) | Output::Repointed(_) | Output::ExternalEnded(_) => {
                        panic!("the allocator moves nothing")
                    }
                }
            }
        }

        // Requests with all their blocks end.
        let (done, kept): (Vec<_>, Vec<_>) = running
            .into_iter()
            .partition(|(_, run)| run.state.is_some() && run.kv.len() == run.blocks);
        running = kept;
        for (_, run) in done {
            for block in run.state.into_iter().chain(run.kv) {
                events.push_back(Input::Release {
                    block,
                    pages: pages.remove(&block).expect("a placed block"),
                    after: vec![stamp(step)],
                });
            }
        }
        events.push_back(Input::Advance {
            client: OWNER.0,
            group: GROUP,
            completed: step,
        });
        while let Some(input) = events.pop_front() {
            arenas.take(input);
            assert_apart(arenas);
            for output in drain(arenas) {
                match output {
                    Output::Deallocate(freed) => {
                        for page in freed.pages() {
                            allocator.give(*page);
                        }
                    }
                    Output::Migrate(question) => {
                        events.push_back(question.answer_ledger(Vec::new()))
                    }
                    Output::Allocate(question) => {
                        let offsets = allocator.allocate(question.demands());
                        events.push_back(question.answer_ledger(offsets));
                    }
                    Output::Refused(_) | Output::Unpublished(_) | Output::Fixed(_) => {}
                    other => panic!("{other:?} after a step's end"),
                }
            }
        }
        if waiting.is_empty() && running.is_empty() {
            assert!(pages.is_empty(), "every block was given up");
            return step;
        }
    }
    panic!("the workload makes no progress");
}

/// 40 requests of 2 to 9 blocks, from a fixed linear congruential sequence.
fn workload() -> Vec<usize> {
    let mut state: u64 = 20261129;
    (0..40)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            2 + ((state >> 33) % 8) as usize
        })
        .collect()
}

#[test]
fn a_right_allocator_places_every_page() {
    let mut arenas = ledger(2 << 20, 1 << 20);
    let mut allocator = FirstFit::new(&arenas, false);
    let steps = replay(&mut arenas, &mut allocator, &workload());
    println!("steps {steps}, refusals {}", arenas.refusals());
    assert_eq!(arenas.refusals(), 0);
}

/// An allocator that, on every other call, sends every seventh page onto the page before it and
/// gives the place it should have used back to its own records, as an allocator with a wrong
/// offset computation would: the ledger refuses those offsets, the block is asked for again,
/// every request ends, and no two held ranges ever meet (checked after every input).
#[test]
fn a_wrong_allocator_costs_room_and_never_a_page() {
    let mut arenas = ledger(2 << 20, 1 << 20);
    let mut allocator = FirstFit::new(&arenas, true);
    let steps = replay(&mut arenas, &mut allocator, &workload());
    println!("steps {steps}, refusals {}", arenas.refusals());
    assert!(arenas.refusals() > 0);
}

#[test]
fn migrate_is_asked_for_the_pages_without_room_and_allocate_again_for_their_block() {
    let mut arenas = ledger(16384, 0);
    place(
        &mut arenas,
        1,
        vec![demand(1, DEVICE, 8192, 4096)],
        vec![Some(0)],
    );

    // Block 2's first page finds a place and its second none: the block is undone, `migrate` is
    // asked for the second page alone, and `allocate` for both again once the move is done.
    let asked = vec![demand(2, DEVICE, 4096, 4096), demand(2, DEVICE, 8192, 4096)];
    let mut outputs = place(&mut arenas, 2, asked.clone(), vec![Some(8192), None]).into_iter();
    let Some(Output::Deallocate(undone)) = outputs.next() else {
        panic!("the placed page of an undone block is given back");
    };
    assert_eq!(
        undone.pages(),
        [Page {
            arena: DEVICE,
            offset: 8192,
            bytes: 4096
        }]
    );
    let Some(Output::Migrate(question)) = outputs.next() else {
        panic!("the shortage asks migrate");
    };
    assert_eq!(question.unplaced(), &asked[1..]);

    // The allocator moves block 1's page up; once the move ended and its source's readers did,
    // the block is asked for again whole.
    let source = Page {
        arena: DEVICE,
        offset: 0,
        bytes: 8192,
    };
    let to = Page {
        arena: DEVICE,
        offset: 8192,
        bytes: 8192,
    };
    arenas.take(question.answer_ledger(vec![(source, Location::Page(to))]));
    let Some(Output::Move(moved)) = arenas.next() else {
        panic!("the move is accepted");
    };
    assert_eq!(
        fixity(&drain(&mut arenas)),
        [(OWNER, vec![source, to], true)]
    );
    arenas.take(moved.finished_ledger(true, vec![stamp(2)]));
    assert!(matches!(
        drain(&mut arenas)[..],
        [Output::Repointed(_), Output::Fixed(ref unfixed)]
            if unfixed.pages() == [to] && !unfixed.fixed()
    ));
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let mut outputs = drain(&mut arenas).into_iter();
    let Some(Output::Deallocate(freed)) = outputs.next() else {
        panic!("the source returns once its readers ended");
    };
    assert_eq!(freed.pages(), [source]);
    let Some(Output::Allocate(again)) = outputs.next() else {
        panic!("the block is asked for again");
    };
    assert_eq!(again.demands(), &asked[..]);
}

#[test]
fn an_arena_grows_freely_and_shrinks_only_past_what_it_holds() {
    let mut arenas = ledger(8192, 0);
    place(
        &mut arenas,
        1,
        vec![demand(1, DEVICE, 4096, 4096)],
        vec![Some(4096)],
    );
    let bytes = |arenas: &Arenas| arenas.arenas()[0].bytes();

    arenas.take(Input::Resize {
        arena: DEVICE,
        bytes: 1 << 20,
    });
    assert_eq!(bytes(&arenas), 1 << 20);

    // The page ends at byte 8192: a shrink below it changes nothing, one to it is taken.
    arenas.take(Input::Resize {
        arena: DEVICE,
        bytes: 4096,
    });
    assert_eq!(bytes(&arenas), 1 << 20);
    arenas.take(Input::Resize {
        arena: DEVICE,
        bytes: 8192,
    });
    assert_eq!(bytes(&arenas), 8192);
    assert!(drain(&mut arenas).is_empty());
    assert_apart(&arenas);
}

/// Another session's queue pair, which maps the arenas without their lease.
const OTHER: QueueId = (2, 0);

/// The page of block 1, placed at offset 0 of the device arena.
const PAGE: Page = Page {
    arena: DEVICE,
    offset: 0,
    bytes: 4096,
};

/// A free page of the host arena, a move's destination.
const AWAY: Page = Page {
    arena: HOST,
    offset: 0,
    bytes: 4096,
};

/// A ledger of the lessee `OWNER` holding block 1's page at `PAGE`.
fn placed_ledger() -> Arenas {
    let mut arenas = ledger(1 << 20, 1 << 20);
    place(
        &mut arenas,
        1,
        vec![demand(1, DEVICE, 4096, 4096)],
        vec![Some(0)],
    );
    arenas
}

/// The fixity statements among `outputs`, as their owner, pages and fixity.
fn fixity(outputs: &[Output]) -> Vec<(QueueId, Vec<Page>, bool)> {
    outputs
        .iter()
        .filter_map(|output| match output {
            Output::Fixed(fixed) => Some((fixed.owner(), fixed.pages().to_vec(), fixed.fixed())),
            _ => None,
        })
        .collect()
}

/// The `migrate` question the end of a step of the lessee's client `client` asks.
fn moves_asked(arenas: &mut Arenas, client: ClientId, completed: u64) -> Migrate {
    arenas.take(Input::Advance {
        client,
        group: GROUP,
        completed,
    });
    drain(arenas)
        .into_iter()
        .find_map(|output| match output {
            Output::Migrate(question) => Some(question),
            _ => None,
        })
        .expect("a step's end asks for moves")
}

/// Answers `question` with the move of `PAGE` to `AWAY`; returns whether the move started.
fn move_page(arenas: &mut Arenas, question: Migrate) -> bool {
    arenas.take(question.answer_ledger(vec![(PAGE, Location::Page(AWAY))]));
    drain(arenas)
        .iter()
        .any(|output| matches!(output, Output::Move(moved) if moved.page() == PAGE))
}

#[test]
fn a_block_live_at_a_lease_is_fixed_until_the_previous_lessee_closes() {
    let mut arenas = placed_ledger();

    // The previous lessee's tables name the page: the new lessee's allocator learns it is fixed.
    arenas.take(Input::Lease { lessee: OTHER });
    assert_eq!(fixity(&drain(&mut arenas)), [(OTHER, vec![PAGE], true)]);
    let question = moves_asked(&mut arenas, OTHER.0, 1);
    assert!(!move_page(&mut arenas, question));
    assert_eq!(arenas.refusals(), 1);

    // Its session closes: the page may move again, and the move starts.
    arenas.take(Input::Close { client: OWNER.0 });
    assert_eq!(fixity(&drain(&mut arenas)), [(OTHER, vec![PAGE], false)]);
    let question = moves_asked(&mut arenas, OTHER.0, 2);
    assert!(move_page(&mut arenas, question));
    assert_eq!(arenas.refusals(), 1);
}

#[test]
fn a_pin_by_another_queue_pair_fixes_a_block_until_its_session_closes() {
    let mut arenas = placed_ledger();

    arenas.take(Input::Pin {
        queue: OTHER,
        block: 1,
    });
    assert_eq!(fixity(&drain(&mut arenas)), [(OWNER, vec![PAGE], true)]);
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    assert!(!move_page(&mut arenas, question));
    assert_eq!(arenas.refusals(), 1);

    arenas.take(Input::Close { client: OTHER.0 });
    assert_eq!(fixity(&drain(&mut arenas)), [(OWNER, vec![PAGE], false)]);
    let question = moves_asked(&mut arenas, OWNER.0, 2);
    assert!(move_page(&mut arenas, question));
    assert_eq!(arenas.refusals(), 1);
}

#[test]
fn a_move_of_a_block_fixed_after_the_question_is_dropped_without_a_refusal() {
    let mut arenas = placed_ledger();

    // The allocator is asked for moves; the block is pinned before it answers.
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    arenas.take(Input::Pin {
        queue: OTHER,
        block: 1,
    });
    assert_eq!(fixity(&drain(&mut arenas)), [(OWNER, vec![PAGE], true)]);
    arenas.take(question.answer_ledger(vec![(PAGE, Location::Page(AWAY))]));
    let outputs = drain(&mut arenas);
    assert!(
        !outputs
            .iter()
            .any(|output| matches!(output, Output::Move(_) | Output::Refused(_)))
    );
    assert_eq!(arenas.refusals(), 0);
    assert_eq!(hold_at(&arenas, PAGE), Some(Hold::Live(1)));
    assert_eq!(hold_at(&arenas, AWAY), None);
}

#[test]
fn publish_relocates_pages_and_handles_full_evicted_priority_and_snapshot() {
    let mut arenas = ledger(1 << 20, 8192);
    place(
        &mut arenas,
        1,
        vec![demand(1, DEVICE, 4096, 4096)],
        vec![Some(0)],
    );
    place(
        &mut arenas,
        2,
        vec![demand(2, DEVICE, 4096, 4096)],
        vec![Some(4096)],
    );
    let src1 = Page {
        arena: DEVICE,
        offset: 0,
        bytes: 4096,
    };
    let src2 = Page {
        arena: DEVICE,
        offset: 4096,
        bytes: 4096,
    };
    let mut pub1 = demand(1, HOST, 4096, 4096);
    pub1.1.copy_of = Some(Location::Page(src1));
    let mut pub2 = demand(2, HOST, 4096, 4096);
    pub2.1.copy_of = Some(Location::Page(src2));

    // Publish 1 asks Allocate; while it is open, queue publish 2 AND a Step for block 3.
    // On the normal hot path, active Step demands (`pending`) take priority over `pending_publishes`.
    arenas.take(Input::Publish {
        demands: vec![pub1],
    });
    let Some(Output::Allocate(q_pub1)) = arenas.next() else {
        panic!("publish asks allocate");
    };
    assert_eq!(q_pub1.demands(), &[pub1]);

    // Round-trip `LedgerSnapshot` while `Question::Publish` and `pending_publishes` are live.
    arenas.take(Input::Publish {
        demands: vec![pub2],
    });
    let image = arenas.stated().expect("outputs drained before snapshot");
    let mut arenas = Arenas::restore(&image).expect("image with Publish restores");
    assert_eq!(arenas.outstanding().len(), 1);

    let step3 = demand(3, DEVICE, 4096, 4096);
    arenas.take(Input::Step {
        stamp: stamp(2),
        queue: OWNER,
        demands: vec![step3],
    });

    // Answer publish 1 with a valid offset in HOST: Move starts, AND next question is Step 3
    // (NOT publish 2) because active Step demands preempt background publishes on the normal path.
    arenas.take(q_pub1.answer_ledger(vec![Some(0)]));
    let mut outs = drain(&mut arenas).into_iter();
    let Some(Output::Move(mv1)) = outs.next() else {
        panic!("publish starts a move");
    };
    let dst1 = Page {
        arena: HOST,
        offset: 0,
        bytes: 4096,
    };
    assert_eq!(mv1.page(), src1);
    assert_eq!(mv1.to(), Location::Page(dst1));
    assert!(matches!(
        outs.next(),
        Some(Output::Fixed(f)) if f.pages() == [src1, dst1] && f.fixed()
    ));
    let Some(Output::Allocate(q_step3)) = outs.next() else {
        panic!("queued Step preempts queued Publish");
    };
    assert_eq!(q_step3.demands(), &[step3]);

    // Finish Step 3 -> now publish 2 is asked.
    arenas.take(q_step3.answer_ledger(vec![Some(8192)]));
    let mut outs = drain(&mut arenas).into_iter();
    assert!(matches!(outs.next(), Some(Output::Place(_))));
    let Some(Output::Allocate(q_pub2)) = outs.next() else {
        panic!("queued Publish runs after pending Steps drain");
    };
    assert_eq!(q_pub2.demands(), &[pub2]);

    // Answer publish 2 with `None` (destination full): emits `Unpublished`, NOT `Shortage`, and
    // keeps `src2` live in DEVICE.
    arenas.take(q_pub2.answer_ledger(vec![None]));
    let outs = drain(&mut arenas);
    assert!(matches!(&outs[..], [Output::Unpublished(u)] if u.demands() == [pub2]));
    assert_eq!(hold_at(&arenas, src2), Some(Hold::Live(2)));

    // Complete move 1: Repointed and Fixed(dst1, false) fire immediately, and source `src1` frees on Advance.
    arenas.take(mv1.finished_ledger(true, vec![stamp(3)]));
    assert!(matches!(
        drain(&mut arenas)[..],
        [Output::Repointed(_), Output::Fixed(ref unfixed)]
            if unfixed.pages() == [dst1] && !unfixed.fixed()
    ));
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 3,
    });
    let outs = drain(&mut arenas);
    assert!(
        outs.iter()
            .any(|output| matches!(output, Output::Deallocate(d) if d.pages() == [src1])),
        "expected Deallocate(src1), got: {outs:?}"
    );
    assert_eq!(hold_at(&arenas, src1), None);
    // Answer the step-end Migrate question opened by Advance so the question slot is idle again.
    if let Some(Output::Migrate(q_mig)) = outs
        .into_iter()
        .find(|output| matches!(output, Output::Migrate(_)))
    {
        arenas.take(q_mig.answer_ledger(Vec::new()));
        assert!(drain(&mut arenas).is_empty());
    }

    // If a source block is released while its Publish question is open, answering with a valid
    // offset immediately Deallocates the destination offset (zero leak, zero refusals).
    arenas.take(Input::Publish {
        demands: vec![pub2],
    });
    let Some(Output::Allocate(q_pub2_evicted)) = arenas.next() else {
        panic!("retry publish asks allocate");
    };
    arenas.take(Input::Release {
        block: 2,
        pages: vec![src2],
        after: vec![],
    });
    assert_eq!(fixity(&drain(&mut arenas)), [(OWNER, vec![src2], true)]);
    assert!(matches!(hold_at(&arenas, src2), Some(Hold::Retired { .. })));
    arenas.take(q_pub2_evicted.answer_ledger(vec![Some(4096)]));
    let outs = drain(&mut arenas);
    assert!(
        matches!(&outs[..], [Output::Deallocate(d)] if d.pages() == [Page { arena: HOST, offset: 4096, bytes: 4096 }]),
        "unexpected outputs: {outs:?}"
    );
    assert_eq!(arenas.refusals(), 0);
    assert_apart(&arenas);
}

#[test]
fn a_move_carried_across_lease_notifies_the_previous_mover_before_the_lessee() {
    // Case A: Move starts under OWNER, Lease hands ownership to OTHER while move is in flight,
    // then Move finishes with a retirement waiting on OWNER's step 2.
    let mut arenas = placed_ledger();
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    arenas.take(question.answer_ledger(vec![(PAGE, Location::Page(AWAY))]));
    let Some(Output::Move(moved)) = arenas.next() else {
        panic!("move starts under OWNER");
    };
    assert_eq!(moved.owner(), OWNER);
    assert_eq!(
        fixity(&drain(&mut arenas)),
        [(OWNER, vec![PAGE, AWAY], true)]
    );

    // Hand the lease to OTHER while the move is in flight; `Lease` records OWNER as naming
    // block 1 so OTHER cannot move it while OWNER's tables may still read it.
    arenas.take(Input::Lease { lessee: OTHER });
    let _ = drain(&mut arenas);

    // Move finishes under OWNER, retiring PAGE with `mover = Some(OWNER)`.
    arenas.take(moved.finished_ledger(true, vec![stamp(2)]));
    let outs = drain(&mut arenas);
    assert!(outs.iter().any(|o| matches!(o, Output::Repointed(_))));

    // Snapshot / restore round-trip must preserve `Retirement.mover = Some(OWNER)`.
    let image = arenas.stated().expect("outputs drained before snapshot");
    let mut arenas = Arenas::restore(&image).expect("image with mover retirement restores");

    // Advance OWNER's group to 2: Deallocate for mover OWNER MUST precede Deallocate for lessee OTHER.
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let deallocs: Vec<(QueueId, Option<QueueId>, Vec<Page>)> = drain(&mut arenas)
        .into_iter()
        .filter_map(|o| match o {
            Output::Deallocate(d) => Some((d.owner(), d.mover(), d.pages().to_vec())),
            _ => None,
        })
        .collect();
    assert_eq!(
        deallocs,
        vec![(OTHER, Some(OWNER), vec![PAGE]), (OTHER, None, vec![PAGE]),],
        "previous mover must be notified strictly before lessee reuses the page"
    );
    assert_apart(&arenas);

    // Case B: Move finishes under OWNER BEFORE Lease, leaving a pending retirement with
    // `mover = Some(OWNER)`, then Lease hands ownership to OTHER, then OWNER advances.
    let mut arenas = placed_ledger();
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    arenas.take(question.answer_ledger(vec![(PAGE, Location::Page(AWAY))]));
    let Some(Output::Move(moved)) = arenas.next() else {
        panic!("move starts under OWNER");
    };
    arenas.take(moved.finished_ledger(true, vec![stamp(2)]));
    let _ = drain(&mut arenas);
    arenas.take(Input::Lease { lessee: OTHER });
    let _ = drain(&mut arenas);

    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let deallocs: Vec<(QueueId, Option<QueueId>, Vec<Page>)> = drain(&mut arenas)
        .into_iter()
        .filter_map(|o| match o {
            Output::Deallocate(d) => Some((d.owner(), d.mover(), d.pages().to_vec())),
            _ => None,
        })
        .collect();
    assert_eq!(
        deallocs,
        vec![(OTHER, Some(OWNER), vec![PAGE]), (OTHER, None, vec![PAGE]),]
    );
    assert_apart(&arenas);
}

#[test]
fn late_retire_costs_no_refusal() {
    // A page retired while `Question::Migrate` is open emits `Output::Fixed(..., true)` and drops
    // any stale move of that page in the in-flight answer with 0 refusals.
    let mut arenas = placed_ledger();
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    arenas.take(Input::Release {
        block: 1,
        pages: vec![PAGE],
        after: vec![stamp(2)],
    });
    assert_eq!(fixity(&drain(&mut arenas)), [(OWNER, vec![PAGE], true)]);
    arenas.take(question.answer_ledger(vec![(PAGE, Location::Page(AWAY))]));
    let outs = drain(&mut arenas);
    assert!(
        !outs
            .iter()
            .any(|o| matches!(o, Output::Move(_) | Output::Refused(_))),
        "late-retired move must be dropped cleanly without refusal: {outs:?}"
    );
    assert_eq!(arenas.refusals(), 0);
    assert_eq!(hold_at(&arenas, AWAY), None);
    assert_apart(&arenas);
}

#[test]
fn external_publish_pin_unpin_cancel_and_snapshot_roundtrip() {
    const MIB: u64 = 1 << 20;
    // Source ledger owns arena 2 (first_id = 1 << 48); destination ledger owns arena 0.
    let mut rw = Arenas::new_with_tag(OWNER, 1, &vec![(2, Medium::Device, 4 * MIB)], 1u64 << 48)
        .expect("mutable ledger");
    let mut ro = Arenas::new(OWNER, &vec![(0, Medium::Device, 4 * MIB)]).expect("shared ledger");
    assert_eq!(rw.first_arena(), Some(2));
    assert_eq!(ro.first_arena(), Some(0));

    // Place block 1 at arena 2 offset 0 in `rw`, then pin it with `PUBLISH_PIN`.
    rw.take(Input::Step {
        stamp: stamp(1),
        queue: OWNER,
        demands: vec![(
            1,
            Demand {
                owner: OwnerId(1),
                context: 0,
                position: 0,
                arena: 2,
                bytes: MIB,
                align: MIB,
                optional: false,
                copy_of: None,
            },
        )],
    });
    let Some(Output::Allocate(alloc_rw)) = drain(&mut rw).into_iter().next() else {
        panic!("expected rw Allocate");
    };
    assert!(alloc_rw.id() >= (1u64 << 48));
    rw.take(alloc_rw.answer_ledger(vec![Some(0)]));
    let _ = drain(&mut rw);

    let src = Page {
        arena: 2,
        offset: 0,
        bytes: MIB,
    };
    rw.take(Input::PinPages {
        block: 1,
        pages: vec![src],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![src], true)]);

    // Submit cross-ledger external Publish into `ro` (source arena 2 is outside `ro`).
    ro.take(Input::Publish {
        demands: vec![(
            1,
            Demand {
                owner: OwnerId(1),
                context: 0,
                position: 0,
                arena: 0,
                bytes: MIB,
                align: MIB,
                optional: false,
                copy_of: Some(Location::Page(src)),
            },
        )],
    });
    assert!(ro.has_external_publish_for_page(src));
    assert!(ro.has_publish_demand_for_page(src));
    let Some(Output::Allocate(pub_q)) = drain(&mut ro).into_iter().next() else {
        panic!("expected ro Publish Allocate");
    };
    ro.take(pub_q.answer_ledger(vec![Some(0)]));
    let Some(Output::Move(mv)) = drain(&mut ro).into_iter().next() else {
        panic!("expected external Move");
    };
    assert!(ro.has_flight_from(src));
    assert!(ro.has_external_publish_for_page(src));
    assert!(!ro.has_publish_demand_for_page(src));

    // Snapshot & restore while external flight is in flight (tag = 0 / tag = 1).
    let ro_snap = ro.stated().expect("ro snapshot");
    assert_eq!(ro_snap.tag, 0);
    assert!(ro_snap.flights[0].external);
    let mut ro = Arenas::restore(&ro_snap).expect("restore ro with external flight");
    assert!(ro.has_flight_from(src));
    assert!(ro.has_external_publish_for_page(src));

    // Release in flight -> finishing emits `Output::ExternalEnded` (released == true) and retires dst.
    ro.take(Input::Release {
        block: 1,
        pages: vec![src],
        after: vec![stamp(3)],
    });
    let _ = drain(&mut ro);
    ro.take(mv.finished_ledger(true, vec![stamp(4)]));
    let ended: Vec<_> = drain(&mut ro)
        .into_iter()
        .filter_map(|o| match o {
            Output::ExternalEnded(e) => Some((e.block(), e.from(), e.released())),
            _ => None,
        })
        .collect();
    assert_eq!(ended, vec![(1, src, true)]);
    assert!(!ro.has_flight_from(src));
    assert!(!ro.has_external_publish_for_page(src));

    // Unpin `src` from `rw` emits `Fixed(false)` and makes `src` movable again.
    rw.take(Input::UnpinPages {
        block: 1,
        pages: vec![src],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![src], false)]);

    // Cancelled queued external publish drops cleanly without starting a flight.
    ro.take(Input::Publish {
        demands: vec![(
            2,
            Demand {
                owner: OwnerId(1),
                context: 0,
                position: 0,
                arena: 0,
                bytes: MIB,
                align: MIB,
                optional: false,
                copy_of: Some(Location::Page(src)),
            },
        )],
    });
    assert!(ro.has_publish_demand_for_page(src));
    let Some(Output::Allocate(cancel_q)) = drain(&mut ro).into_iter().next() else {
        panic!("expected second ro Publish Allocate");
    };
    ro.cancel_external_publish(src);
    assert!(!ro.has_publish_demand_for_page(src));
    assert!(!ro.has_external_publish_for_page(src));
    ro.take(cancel_q.answer_ledger(vec![Some(MIB)]));
    let outs = drain(&mut ro);
    assert!(
        !outs.iter().any(|o| matches!(o, Output::Move(_))),
        "cancelled external publish must not start a Move: {outs:?}"
    );
    assert_apart(&rw);
    assert_apart(&ro);
}

#[test]
fn per_page_publish_pin_keeps_sibling_pages_in_shared_set_movable() {
    const MIB: u64 = 1 << 20;
    let mut rw = Arenas::new(OWNER, &vec![(DEVICE, Medium::Device, 8 * MIB)]).expect("ledger");

    // Place two pages under the same `Grow` page set (`block = 1`), modeling two context classes
    // sharing one `set` id.
    place(
        &mut rw,
        1,
        vec![demand(1, DEVICE, MIB, MIB), demand(1, DEVICE, MIB, MIB)],
        vec![Some(0), Some(MIB)],
    );
    let src_a = Page {
        arena: DEVICE,
        offset: 0,
        bytes: MIB,
    };
    let src_b = Page {
        arena: DEVICE,
        offset: MIB,
        bytes: MIB,
    };
    let dst_b = Page {
        arena: DEVICE,
        offset: 2 * MIB,
        bytes: MIB,
    };
    let dst_a = Page {
        arena: DEVICE,
        offset: 3 * MIB,
        bytes: MIB,
    };

    // Pin ONLY `src_a` -> emits `Output::Fixed(true)` ONLY for `src_a`, leaving `src_b` movable.
    rw.take(Input::PinPages {
        block: 1,
        pages: vec![src_a],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![src_a], true)]);

    // Open a step-end `Migrate` and propose moving sibling `src_b -> dst_b`: must succeed with 0
    // refusals even though `src_a` in the same `set` is publish-pinned.
    rw.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 1,
    });
    let Some(Output::Migrate(q_mig1)) = drain(&mut rw).into_iter().next() else {
        panic!("expected Migrate question after Advance");
    };
    rw.take(q_mig1.answer_ledger(vec![(src_b, Location::Page(dst_b))]));
    let outs = drain(&mut rw);
    let mv_b = outs
        .into_iter()
        .find_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .expect("sibling page src_b in same set must remain movable");
    assert_eq!(mv_b.page(), src_b);
    assert_eq!(mv_b.to(), Location::Page(dst_b));
    assert_eq!(rw.refusals(), 0);
    rw.take(mv_b.finished_ledger(true, vec![stamp(2)]));
    let _ = drain(&mut rw);

    // Proposing to move `src_a` while pinned before `Migrate` is refused; late-pinning `dst_b`
    // while `Migrate` is already open drops its move with 0 extra refusals.
    rw.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let Some(Output::Migrate(q_mig2)) = drain(&mut rw)
        .into_iter()
        .find(|o| matches!(o, Output::Migrate(_)))
    else {
        panic!("expected second Migrate question");
    };
    rw.take(Input::PinPages {
        block: 1,
        pages: vec![dst_b],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![dst_b], true)]);
    rw.take(q_mig2.answer_ledger(vec![
        (src_a, Location::Page(dst_a)),
        (
            dst_b,
            Location::Page(Page {
                arena: DEVICE,
                offset: 4 * MIB,
                bytes: MIB,
            }),
        ),
    ]));
    let outs = drain(&mut rw);
    assert!(
        !outs.iter().any(|o| matches!(o, Output::Move(_))),
        "neither pinned page may move: {outs:?}"
    );
    // Only `src_a` (pinned prior to `Migrate`) is counted as a refusal; `dst_b` (late-pinned
    // while `Migrate` was open) is dropped without refusal.
    assert_eq!(rw.refusals(), 1);

    // Unpin `src_a` -> emits `Output::Fixed(false)` ONLY for `src_a`, leaving `dst_b` pinned.
    rw.take(Input::UnpinPages {
        block: 1,
        pages: vec![src_a],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![src_a], false)]);

    rw.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 3,
    });
    let Some(Output::Migrate(q_mig3)) = drain(&mut rw)
        .into_iter()
        .find(|o| matches!(o, Output::Migrate(_)))
    else {
        panic!("expected third Migrate question");
    };
    rw.take(q_mig3.answer_ledger(vec![(src_a, Location::Page(dst_a))]));
    let mv_a = drain(&mut rw)
        .into_iter()
        .find_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .expect("unpinned src_a must become movable again");
    assert_eq!(mv_a.page(), src_a);
    assert_eq!(rw.refusals(), 1);
    assert_apart(&rw);
}

#[test]
fn advance_during_publish_defers_migrate_ahead_of_pending_publishes() {
    const MIB: u64 = 1 << 20;
    let mut ro = Arenas::new(OWNER, &vec![(0, Medium::Device, 4 * MIB)]).expect("shared ledger");
    let src1 = Page {
        arena: 2,
        offset: 0,
        bytes: MIB,
    };
    let src2 = Page {
        arena: 2,
        offset: MIB,
        bytes: MIB,
    };
    let pub1 = (
        1,
        Demand {
            owner: OwnerId(1),
            context: 0,
            position: 0,
            arena: 0,
            bytes: MIB,
            align: MIB,
            optional: false,
            copy_of: Some(Location::Page(src1)),
        },
    );
    let pub2 = (
        2,
        Demand {
            owner: OwnerId(1),
            context: 0,
            position: 1,
            arena: 0,
            bytes: MIB,
            align: MIB,
            optional: false,
            copy_of: Some(Location::Page(src2)),
        },
    );

    // Open `Question::Publish` with `pub1` and queue `pub2` in `pending_publishes`.
    ro.take(Input::Publish {
        demands: vec![pub1],
    });
    let Some(Output::Allocate(q_pub1)) = drain(&mut ro).into_iter().next() else {
        panic!("expected pub1 Allocate");
    };
    ro.take(Input::Publish {
        demands: vec![pub2],
    });
    assert!(drain(&mut ro).is_empty());

    // Step completes while `Question::Publish` occupies the question slot -> sets `pending_migrate`.
    ro.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 1,
    });
    assert!(drain(&mut ro).is_empty());
    assert!(ro.has_pending_migrate());

    // Answering `pub1` must open `Output::Migrate` BEFORE draining queued `pub2` (`#1440` T3).
    ro.take(q_pub1.answer_ledger(vec![Some(0)]));
    let outs = drain(&mut ro);
    assert!(!ro.has_pending_migrate());
    assert!(
        outs.iter().any(|o| matches!(o, Output::Move(_))),
        "pub1 must start its move: {outs:?}"
    );
    let q_mig = outs
        .into_iter()
        .find_map(|o| match o {
            Output::Migrate(q) => Some(q),
            _ => None,
        })
        .expect("deferred Migrate must preempt queued pending_publishes");

    // Answering `Migrate` then drains queued `pub2` with zero publish starvation.
    ro.take(q_mig.answer_ledger(Vec::new()));
    let q_pub2 = drain(&mut ro)
        .into_iter()
        .find_map(|o| match o {
            Output::Allocate(q) => Some(q),
            _ => None,
        })
        .expect("queued pub2 must open right after Migrate completes");
    assert_eq!(q_pub2.demands(), &[pub2]);
    assert_apart(&ro);
}

#[test]
fn mass_late_retire_and_bulk_leaf_drain_preserves_refusals_and_snapshot() {
    const COUNT: usize = 4_096;
    const PAGE_BYTES: u64 = 4096;
    let total_bytes = (COUNT as u64 + 16) * PAGE_BYTES;
    let mut arenas = ledger(total_bytes, total_bytes);

    let demands: Vec<(BlockId, Demand)> = (1..=COUNT)
        .map(|b| demand(b, DEVICE, PAGE_BYTES, PAGE_BYTES))
        .collect();
    let offsets: Vec<Option<u64>> = (0..COUNT as u64).map(|i| Some(i * PAGE_BYTES)).collect();
    let placed = place(&mut arenas, 1, demands, offsets);
    assert_eq!(
        placed
            .iter()
            .filter(|o| matches!(o, Output::Place(_)))
            .count(),
        COUNT
    );

    // Open a `Migrate` question, then release 4,094 pages (spanning >64 extent leaves) and
    // late-pin block 4,095 while the question is open.
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    let mut retired_pages = Vec::with_capacity(COUNT - 2);
    for idx in 0..(COUNT - 2) {
        let block = idx + 1;
        let page = Page {
            arena: DEVICE,
            offset: idx as u64 * PAGE_BYTES,
            bytes: PAGE_BYTES,
        };
        retired_pages.push(page);
        arenas.take(Input::Release {
            block,
            pages: vec![page],
            after: vec![stamp(2)],
        });
        let _ = drain(&mut arenas);
    }
    let pinned_block = COUNT - 1;
    let pinned_page = Page {
        arena: DEVICE,
        offset: (COUNT - 2) as u64 * PAGE_BYTES,
        bytes: PAGE_BYTES,
    };
    arenas.take(Input::Pin {
        queue: OTHER,
        block: pinned_block,
    });
    let _ = drain(&mut arenas);

    // Snapshot & restore while `late`, `late_retired` (4,094 pages), and `Question::Migrate` are live.
    let snap = arenas.stated().expect("outputs drained before snapshot");
    assert_eq!(snap.late, vec![pinned_block]);
    assert_eq!(snap.late_retired.len(), COUNT - 2);
    assert!(
        snap.late_retired
            .windows(2)
            .all(|w| (w[0].arena, w[0].offset, w[0].bytes) < (w[1].arena, w[1].offset, w[1].bytes)),
        "snapshot late_retired must remain canonically sorted"
    );
    let mut arenas = Arenas::restore(&snap).expect("restore with mass late_retired");

    let movable_block = COUNT;
    let movable_src = Page {
        arena: DEVICE,
        offset: (COUNT - 1) as u64 * PAGE_BYTES,
        bytes: PAGE_BYTES,
    };
    let movable_dst = Page {
        arena: HOST,
        offset: 0,
        bytes: PAGE_BYTES,
    };
    let bogus_src = Page {
        arena: DEVICE,
        offset: (COUNT as u64 + 4) * PAGE_BYTES,
        bytes: PAGE_BYTES,
    };

    let mut proposed: Vec<(Page, Location)> = Vec::with_capacity(COUNT + 1);
    for (i, &p) in retired_pages.iter().enumerate() {
        proposed.push((
            p,
            Location::Page(Page {
                arena: HOST,
                offset: (i as u64 + 1) * PAGE_BYTES,
                bytes: PAGE_BYTES,
            }),
        ));
    }
    proposed.push((
        pinned_page,
        Location::Page(Page {
            arena: HOST,
            offset: (COUNT as u64) * PAGE_BYTES,
            bytes: PAGE_BYTES,
        }),
    ));
    proposed.push((movable_src, Location::Page(movable_dst)));
    proposed.push((
        bogus_src,
        Location::Page(Page {
            arena: HOST,
            offset: (COUNT as u64 + 1) * PAGE_BYTES,
            bytes: PAGE_BYTES,
        }),
    ));

    arenas.take(question.answer_ledger(proposed));
    let outs = drain(&mut arenas);
    let moves: Vec<&Move> = outs
        .iter()
        .filter_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .collect();
    assert_eq!(
        moves.len(),
        1,
        "only the single movable page should start moving"
    );
    assert_eq!(moves[0].block, movable_block);
    assert_eq!(moves[0].page(), movable_src);
    assert_eq!(moves[0].to(), Location::Page(movable_dst));
    assert_eq!(
        arenas.refusals(),
        1,
        "all late-retired and late-pinned moves must drop with 0 refusals; only bogus_src refuses"
    );

    // Advance stamp 2: all 4,094 retired pages across >64 leaves deallocate in one sweep.
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let freed: Vec<Page> = drain(&mut arenas)
        .into_iter()
        .filter_map(|o| match o {
            Output::Deallocate(d) => Some(d.pages().to_vec()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(freed.len(), COUNT - 2);
    assert_eq!(arenas.arenas()[0].held().len(), 2);
    assert_eq!(
        hold_at(&arenas, pinned_page),
        Some(Hold::Live(pinned_block))
    );
    assert_eq!(
        hold_at(&arenas, movable_src),
        Some(Hold::Live(movable_block))
    );
    assert_apart(&arenas);
}

#[test]
fn many_simultaneous_flights_and_sparse_single_page_retirements_preserve_invariants() {
    const TOTAL_PAGES: usize = 2_048;
    const FLIGHT_COUNT: usize = 512;
    const PAGE_BYTES: u64 = 4096;
    let arena_bytes = (TOTAL_PAGES as u64 + 16) * PAGE_BYTES;
    let mut arenas = ledger(arena_bytes, arena_bytes);

    let demands: Vec<(BlockId, Demand)> = (1..=TOTAL_PAGES)
        .map(|b| demand(b, DEVICE, PAGE_BYTES, PAGE_BYTES))
        .collect();
    let offsets: Vec<Option<u64>> = (0..TOTAL_PAGES as u64)
        .map(|i| Some(i * PAGE_BYTES))
        .collect();
    let _ = place(&mut arenas, 1, demands, offsets);

    // Start 512 simultaneous flights spread sparsely across all 32 leaves of DEVICE into HOST.
    let question = moves_asked(&mut arenas, OWNER.0, 1);
    let mut proposed = Vec::with_capacity(FLIGHT_COUNT);
    for f in 0..FLIGHT_COUNT {
        let src_slot = (f * 4) as u64;
        let src = Page {
            arena: DEVICE,
            offset: src_slot * PAGE_BYTES,
            bytes: PAGE_BYTES,
        };
        let dst = Page {
            arena: HOST,
            offset: f as u64 * PAGE_BYTES,
            bytes: PAGE_BYTES,
        };
        proposed.push((src, Location::Page(dst)));
    }
    arenas.take(question.answer_ledger(proposed));
    let mut active: Vec<Move> = drain(&mut arenas)
        .into_iter()
        .filter_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .collect();
    assert_eq!(active.len(), FLIGHT_COUNT);
    assert_eq!(arenas.flights().len(), FLIGHT_COUNT);
    assert_eq!(arenas.refusals(), 0);

    // Snapshot & restore with all 512 flights live.
    let snap = arenas.stated().expect("outputs drained before snapshot");
    assert_eq!(snap.flights.len(), FLIGHT_COUNT);
    let mut arenas = Arenas::restore(&snap).expect("restore with 512 simultaneous flights");
    for mv in &active {
        assert!(arenas.has_flight_from(mv.page()));
    }

    // Complete flights in mixed order (middle, last, first) alternating ok=true/false, advancing
    // after each ok=true move so each retirement compacts a single sparse page in place while
    // HOST remains clean (skipped in O(1)).
    let mut step = 2u64;
    let mut expected_host_live = 0usize;
    let mut expected_device_freed = 0usize;
    let mut round = 0usize;
    while !active.is_empty() {
        let pick = match round % 3 {
            0 => active.len() / 2,
            1 => active.len() - 1,
            _ => 0,
        };
        let mv = active.swap_remove(pick);
        let block = mv.block;
        let src = mv.page();
        let to = mv.to();
        let ok = round % 4 != 3;
        arenas.take(mv.finished_ledger(ok, vec![stamp(step)]));
        let outs = drain(&mut arenas);
        assert!(!arenas.has_flight_from(src));
        if ok {
            expected_host_live += 1;
            expected_device_freed += 1;
            assert!(outs.iter().any(|o| matches!(o, Output::Repointed(_))));
            let Location::Page(dst) = to else {
                panic!("expected page destination");
            };
            assert_eq!(hold_at(&arenas, dst), Some(Hold::Live(block)));
            assert!(matches!(hold_at(&arenas, src), Some(Hold::Retired { .. })));
            // Advance reader stamp immediately to force single-page sparse leaf compaction.
            arenas.take(Input::Advance {
                client: OWNER.0,
                group: GROUP,
                completed: step,
            });
            let adv_outs = drain(&mut arenas);
            assert!(
                adv_outs
                    .iter()
                    .any(|o| matches!(o, Output::Deallocate(d) if d.pages() == [src])),
                "retired source page must deallocate on Advance"
            );
            assert_eq!(hold_at(&arenas, src), None);
            if let Some(Output::Migrate(q)) = adv_outs
                .into_iter()
                .find(|o| matches!(o, Output::Migrate(_)))
            {
                arenas.take(q.answer_ledger(Vec::new()));
                let _ = drain(&mut arenas);
            }
            step += 1;
        } else {
            let Location::Page(dst) = to else {
                panic!("expected page destination");
            };
            assert!(
                outs.iter()
                    .any(|o| matches!(o, Output::Deallocate(d) if d.pages() == [dst])),
                "failed move destination must deallocate immediately"
            );
            assert_eq!(hold_at(&arenas, src), Some(Hold::Live(block)));
            assert_eq!(hold_at(&arenas, dst), None);
        }
        round += 1;
    }

    assert!(arenas.flights().is_empty());
    assert_eq!(arenas.refusals(), 0);
    assert_eq!(
        arenas.arenas()[0].held().len(),
        TOTAL_PAGES - expected_device_freed
    );
    assert_eq!(arenas.arenas()[1].held().len(), expected_host_live);
    assert_apart(&arenas);
}

#[test]
fn publish_and_shortage_refusal_drain_same_arena_pending_publishes_without_follow_up_allocate() {
    const EXTRA: u32 = 2;
    const PAGE_BYTES: u64 = 4096;
    let mut arenas = Arenas::new(
        OWNER,
        &vec![
            (DEVICE, Medium::Device, 16 * PAGE_BYTES),
            (HOST, Medium::Host, 4 * PAGE_BYTES),
            (EXTRA, Medium::Host, 4 * PAGE_BYTES),
        ],
    )
    .expect("three arenas under distinct numbers");

    // Place blocks 1..=6 in DEVICE.
    let init_demands: Vec<(BlockId, Demand)> = (1..=6)
        .map(|b| demand(b, DEVICE, PAGE_BYTES, PAGE_BYTES))
        .collect();
    let init_offsets: Vec<Option<u64>> = (0..6u64).map(|i| Some(i * PAGE_BYTES)).collect();
    let _ = place(&mut arenas, 1, init_demands, init_offsets);

    let publish_demand = |block: BlockId, src_slot: u64, dst_arena: u32| -> (BlockId, Demand) {
        let src = Page {
            arena: DEVICE,
            offset: src_slot * PAGE_BYTES,
            bytes: PAGE_BYTES,
        };
        (
            block,
            Demand {
                owner: OwnerId(block as u64),
                context: 0,
                position: 0,
                arena: dst_arena,
                bytes: PAGE_BYTES,
                align: PAGE_BYTES,
                optional: false,
                copy_of: Some(Location::Page(src)),
            },
        )
    };

    // Part 1: Open Question::Publish targeting HOST for block 1. While it is open, queue 3 more
    // Publish batches targeting HOST (blocks 2, 3, 4), 1 Publish batch targeting EXTRA (block 5),
    // and 1 Step targeting DEVICE (block 7).
    arenas.take(Input::Publish {
        demands: vec![publish_demand(1, 0, HOST)],
    });
    let pub_q = match drain(&mut arenas).into_iter().next() {
        Some(Output::Allocate(q)) => q,
        other => panic!("expected open Publish Allocate, got {other:?}"),
    };
    for (b, slot) in [(2usize, 1u64), (3, 2), (4, 3)] {
        arenas.take(Input::Publish {
            demands: vec![publish_demand(b, slot, HOST)],
        });
        assert!(drain(&mut arenas).is_empty());
    }
    arenas.take(Input::Publish {
        demands: vec![publish_demand(5, 4, EXTRA)],
    });
    assert!(drain(&mut arenas).is_empty());
    arenas.take(Input::Step {
        stamp: stamp(2),
        queue: OWNER,
        demands: vec![demand(7, DEVICE, PAGE_BYTES, PAGE_BYTES)],
    });
    assert!(drain(&mut arenas).is_empty());

    // Refuse block 1 on HOST ([None]). All 4 HOST batches (1, 2, 3, 4) must emit as Unpublished
    // in exact FIFO order with ZERO follow-up Allocate for HOST, publish index cleared for 1..=4
    // and preserved for 5, and the waiting Step (block 7 on DEVICE) immediately promoted.
    arenas.take(pub_q.answer_ledger(vec![None]));
    let outs = drain(&mut arenas);
    let mut unpub_blocks = Vec::new();
    let mut next_alloc = None;
    for out in outs {
        match out {
            Output::Unpublished(u) => {
                unpub_blocks.extend(u.into_demands().into_iter().map(|(b, _)| b));
            }
            Output::Allocate(q) => {
                assert!(next_alloc.is_none(), "at most one follow-up Allocate");
                next_alloc = Some(q);
            }
            other => panic!("unexpected output on publish refusal: {other:?}"),
        }
    }
    assert_eq!(
        unpub_blocks,
        vec![1, 2, 3, 4],
        "current and all queued same-arena HOST publishes must drain in strict FIFO order"
    );
    for slot in 0..4u64 {
        let src = Page {
            arena: DEVICE,
            offset: slot * PAGE_BYTES,
            bytes: PAGE_BYTES,
        };
        assert!(
            !arenas.has_publish_from_page(src),
            "drained HOST publish at slot {slot} must be removed from publish_demand_counts"
        );
    }
    let extra_src = Page {
        arena: DEVICE,
        offset: 4 * PAGE_BYTES,
        bytes: PAGE_BYTES,
    };
    assert!(
        arenas.has_publish_from_page(extra_src),
        "unrelated EXTRA publish must remain indexed and queued"
    );

    // The waiting Step (block 7 on DEVICE) must open immediately, and answering it promotes the
    // surviving EXTRA publish (block 5).
    let step_q = next_alloc.expect("waiting Step on DEVICE must open immediately");
    assert_eq!(step_q.demands().len(), 1);
    assert_eq!(step_q.demands()[0].1.arena, DEVICE);
    arenas.take(step_q.answer_ledger(vec![Some(6 * PAGE_BYTES)]));
    let step_outs = drain(&mut arenas);
    let extra_q = step_outs
        .into_iter()
        .find_map(|o| match o {
            Output::Allocate(q) => Some(q),
            _ => None,
        })
        .expect("surviving EXTRA publish must open after Step completes");
    assert_eq!(extra_q.demands().len(), 1);
    assert_eq!(extra_q.demands()[0].1.arena, EXTRA);
    arenas.take(extra_q.answer_ledger(vec![None]));
    let _ = drain(&mut arenas);

    // Part 2: Question::Allocate { second: true } ending in Output::Shortage on HOST drains queued
    // HOST publishes while still prioritizing surviving publishes targeting unrelated EXTRA.
    arenas.take(Input::Step {
        stamp: stamp(3),
        queue: OWNER,
        demands: vec![demand(8, HOST, PAGE_BYTES, PAGE_BYTES)],
    });
    let first_q = match drain(&mut arenas).into_iter().next() {
        Some(Output::Allocate(q)) => q,
        other => panic!("expected first Allocate on HOST, got {other:?}"),
    };
    arenas.take(first_q.answer_ledger(vec![None]));
    let mig_q = match drain(&mut arenas).into_iter().next() {
        Some(Output::Migrate(q)) => q,
        other => panic!("expected Migrate after first Allocate refusal, got {other:?}"),
    };
    arenas.take(mig_q.answer_ledger(Vec::new()));
    let second_q = match drain(&mut arenas).into_iter().next() {
        Some(Output::Allocate(q)) => q,
        other => panic!("expected second Allocate on HOST after Migrate, got {other:?}"),
    };
    // Queue a doomed HOST publish (block 1) and an unrelated EXTRA publish (block 6) behind the
    // second attempt.
    arenas.take(Input::Publish {
        demands: vec![publish_demand(1, 0, HOST)],
    });
    arenas.take(Input::Publish {
        demands: vec![publish_demand(6, 5, EXTRA)],
    });
    assert!(drain(&mut arenas).is_empty());

    arenas.take(second_q.answer_ledger(vec![None]));
    let short_outs = drain(&mut arenas);
    let mut saw_shortage = false;
    let mut short_unpub = Vec::new();
    let mut promoted_q = None;
    for out in short_outs {
        match out {
            Output::Shortage(_) => saw_shortage = true,
            Output::Unpublished(u) => {
                short_unpub.extend(u.into_demands().into_iter().map(|(b, _)| b));
            }
            Output::Allocate(q) => promoted_q = Some(q),
            other => panic!("unexpected output on second Allocate shortage: {other:?}"),
        }
    }
    assert!(saw_shortage, "second Allocate refusal must emit Shortage");
    assert_eq!(
        short_unpub,
        vec![1],
        "queued HOST publish must drain on HOST Shortage"
    );
    let promoted = promoted_q.expect("unrelated EXTRA publish must still be promoted on Shortage");
    assert_eq!(promoted.demands().len(), 1);
    assert_eq!(promoted.demands()[0].1.arena, EXTRA);
    assert_apart(&arenas);
}

#[test]
fn repoint_flight_retires_source_without_moving_destination_and_roundtrips_snapshot() {
    const PAGE_BYTES: u64 = 4096;
    let mut arenas =
        Arenas::new(OWNER, &vec![(DEVICE, Medium::Device, 4 * PAGE_BYTES)]).expect("arenas");
    arenas.take(Input::Step {
        stamp: stamp(1),
        queue: OWNER,
        demands: vec![
            demand(10, DEVICE, PAGE_BYTES, PAGE_BYTES),
            demand(11, DEVICE, PAGE_BYTES, PAGE_BYTES),
        ],
    });
    let Some(Output::Allocate(q)) = drain(&mut arenas).into_iter().next() else {
        panic!("expected Allocate");
    };
    arenas.take(q.answer_ledger(vec![Some(0), Some(PAGE_BYTES)]));
    let _ = drain(&mut arenas);

    let src_ok = Page {
        arena: DEVICE,
        offset: 0,
        bytes: PAGE_BYTES,
    };
    let src_fail = Page {
        arena: DEVICE,
        offset: PAGE_BYTES,
        bytes: PAGE_BYTES,
    };
    let external_ro_dst = Page {
        arena: HOST,
        offset: 2 * PAGE_BYTES,
        bytes: PAGE_BYTES,
    };

    assert!(arenas.can_repoint(10, &vec![Location::Page(src_ok)]));
    arenas.take(Input::Repoint {
        block: 10,
        pages: vec![(src_ok, external_ro_dst)],
    });
    let outs1 = drain(&mut arenas);
    let mv_ok = outs1
        .iter()
        .find_map(|o| match o {
            Output::Move(m) => Some((m.id(), m.is_repoint(), m.page(), m.to())),
            _ => None,
        })
        .expect("repoint emits Move");
    assert!(mv_ok.1);
    assert_eq!(mv_ok.2, src_ok);
    assert_eq!(mv_ok.3, Location::Page(external_ro_dst));
    assert!(
        outs1
            .iter()
            .any(|o| matches!(o, Output::Fixed(f) if f.fixed() && f.pages() == [src_ok]))
    );
    assert!(arenas.has_flight_from(src_ok));
    assert!(!arenas.can_repoint(10, &vec![Location::Page(src_ok)]));

    // Start a second repoint for block 11 to verify `Finished(ok = false)` keeps the source live
    // (never emitting `Deallocate`/`Freed` while a worker's `PageTable` still names it).
    arenas.take(Input::Repoint {
        block: 11,
        pages: vec![(src_fail, external_ro_dst)],
    });
    let _ = drain(&mut arenas);

    // Snapshot & restore preserves out-of-band `repoints` and `outstanding()` flags.
    let snap = arenas.stated().expect("outputs drained");
    let repoint_ids = snap
        .repoints
        .as_ref()
        .expect("repoints recorded in snapshot");
    assert_eq!(repoint_ids.len(), 2);
    let mut arenas = Arenas::restore(&snap).expect("restore repoint flights");
    let mut moves: Vec<Move> = arenas
        .outstanding()
        .into_iter()
        .filter_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .collect();
    assert_eq!(moves.len(), 2);
    assert!(moves.iter().all(|m| m.is_repoint()));

    let m1 = moves.remove(0);
    let m2 = moves.remove(0);
    let p1 = m1.page();
    let p2 = m2.page();
    arenas.take(m1.finished_ledger(true, vec![stamp(2)]));
    let fin1 = drain(&mut arenas);
    assert!(
        !fin1
            .iter()
            .any(|o| matches!(o, Output::Repointed(_) | Output::Deallocate(_)))
    );
    assert!(matches!(hold_at(&arenas, p1), Some(Hold::Retired { .. })));

    arenas.take(m2.finished_ledger(false, vec![stamp(2)]));
    let fin2 = drain(&mut arenas);
    assert!(
        !fin2
            .iter()
            .any(|o| matches!(o, Output::Repointed(_) | Output::Deallocate(_)))
    );
    assert!(
        fin2.iter()
            .any(|o| matches!(o, Output::Fixed(f) if !f.fixed() && f.pages() == [p2])),
        "failed repoint must unfix source page when leaving it live: {fin2:?}"
    );
    assert_eq!(hold_at(&arenas, p2), Some(Hold::Live(11)));

    // Advance frees ONLY the successfully repointed source page, NEVER the failed one.
    arenas.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let adv = drain(&mut arenas);
    let mut freed: Vec<Page> = Vec::new();
    for out in adv {
        if let Output::Deallocate(d) = out {
            freed.extend_from_slice(d.pages());
        }
    }
    assert!(freed.contains(&src_ok));
    assert!(
        !freed.contains(&src_fail),
        "failed repoint must never emit Deallocate/Freed while source stays live: {freed:?}"
    );
    assert_eq!(hold_at(&arenas, src_ok), None);
    assert_eq!(hold_at(&arenas, src_fail), Some(Hold::Live(11)));
    assert_eq!(arenas.refusals(), 0);
}

#[test]
fn queued_same_arena_step_demands_coalesce_into_one_upcall_while_preserving_cross_arena_split() {
    const PAGE_BYTES: u64 = 4096;
    let mut arenas = Arenas::new(
        OWNER,
        &vec![
            (DEVICE, Medium::Device, 64 * PAGE_BYTES),
            (HOST, Medium::Host, 64 * PAGE_BYTES),
        ],
    )
    .expect("two arenas under distinct numbers");

    // First Step opens an Allocate question on DEVICE while the remaining steps queue in `pending`.
    arenas.take(Input::Step {
        stamp: stamp(1),
        queue: OWNER,
        demands: vec![demand(1, DEVICE, PAGE_BYTES, PAGE_BYTES)],
    });
    let q1 = match drain(&mut arenas).into_iter().next() {
        Some(Output::Allocate(q)) => q,
        other => panic!("expected opening Allocate question, got {other:?}"),
    };
    assert_eq!(q1.demands().len(), 1);

    // Three queued Steps targeting DEVICE with distinct BlockIds coalesce into one pending batch;
    // a subsequent Step targeting HOST starts a separate batch so each Upcall keeps a unique arena.
    arenas.take(Input::Step {
        stamp: stamp(2),
        queue: OWNER,
        demands: vec![demand(2, DEVICE, PAGE_BYTES, PAGE_BYTES)],
    });
    arenas.take(Input::Step {
        stamp: stamp(3),
        queue: OWNER,
        demands: vec![demand(3, DEVICE, PAGE_BYTES, PAGE_BYTES)],
    });
    arenas.take(Input::Step {
        stamp: stamp(4),
        queue: OWNER,
        demands: vec![demand(4, DEVICE, PAGE_BYTES, PAGE_BYTES)],
    });
    arenas.take(Input::Step {
        stamp: stamp(5),
        queue: OWNER,
        demands: vec![demand(5, HOST, PAGE_BYTES, PAGE_BYTES)],
    });
    assert!(drain(&mut arenas).is_empty());

    // Answering q1 emits one coalesced DEVICE Allocate covering blocks 2, 3, and 4 together.
    arenas.take(q1.answer_ledger(vec![Some(0)]));
    let outs1 = drain(&mut arenas);
    let q2 = outs1
        .into_iter()
        .find_map(|o| match o {
            Output::Allocate(q) => Some(q),
            _ => None,
        })
        .expect("expected coalesced DEVICE Allocate");
    let q2_blocks: Vec<BlockId> = q2.demands().iter().map(|(b, _)| *b).collect();
    assert_eq!(q2_blocks, vec![2, 3, 4]);
    assert!(q2.demands().iter().all(|(_, d)| d.arena == DEVICE));

    // Answering q2 places blocks 2, 3, and 4 independently and advances to the HOST Allocate.
    arenas.take(q2.answer_ledger(vec![
        Some(PAGE_BYTES),
        Some(2 * PAGE_BYTES),
        Some(3 * PAGE_BYTES),
    ]));
    let outs2 = drain(&mut arenas);
    let placed_blocks: Vec<BlockId> = outs2
        .iter()
        .filter_map(|o| match o {
            Output::Place(p) => Some(p.block()),
            _ => None,
        })
        .collect();
    assert_eq!(placed_blocks, vec![2, 3, 4]);
    let q3 = outs2
        .into_iter()
        .find_map(|o| match o {
            Output::Allocate(q) => Some(q),
            _ => None,
        })
        .expect("expected separate HOST Allocate");
    assert_eq!(q3.demands().len(), 1);
    assert_eq!(q3.demands()[0].0, 5);
    assert_eq!(q3.demands()[0].1.arena, HOST);
    assert_apart(&arenas);
}

#[test]
fn write_pin_blocks_compaction_composes_with_publish_pin_and_refcounts() {
    const MIB: u64 = 1 << 20;
    let mut rw = Arenas::new(OWNER, &vec![(DEVICE, Medium::Device, 8 * MIB)]).expect("rw ledger");
    let p0 = Page {
        arena: DEVICE,
        offset: 0,
        bytes: MIB,
    };
    let p1 = Page {
        arena: DEVICE,
        offset: MIB,
        bytes: MIB,
    };
    let dst = Page {
        arena: DEVICE,
        offset: 2 * MIB,
        bytes: MIB,
    };
    let dst2 = Page {
        arena: DEVICE,
        offset: 3 * MIB,
        bytes: MIB,
    };

    rw.take(Input::Step {
        stamp: stamp(1),
        queue: OWNER,
        demands: vec![demand(1, DEVICE, MIB, MIB), demand(1, DEVICE, MIB, MIB)],
    });
    let Some(Output::Allocate(q_alloc)) = drain(&mut rw).into_iter().next() else {
        panic!("expected Allocate question");
    };
    rw.take(q_alloc.answer_ledger(vec![Some(p0.offset), Some(p1.offset)]));
    let _ = drain(&mut rw);

    // Pin `p0` for an active copy writer: emits `Fixed(true)` and blocks `Migrate` on `p0`.
    rw.take(Input::PinWrite {
        block: 1,
        pages: vec![p0],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![p0], true)]);
    assert!(rw.has_page_pin(p0));

    // Adding a publish pin on `p0` and then removing it must NOT unfix `p0` while `writes > 0`.
    rw.take(Input::PinPages {
        block: 1,
        pages: vec![p0],
    });
    assert!(fixity(&drain(&mut rw)).is_empty());
    rw.take(Input::UnpinPages {
        block: 1,
        pages: vec![p0],
    });
    assert!(
        fixity(&drain(&mut rw)).is_empty(),
        "clearing publish pin must keep page fixed while copy write pin is active"
    );
    assert!(rw.has_page_pin(p0));

    // Adding a second concurrent writer pin and releasing one leaves `p0` fixed (`writes == 1`).
    rw.take(Input::PinWrite {
        block: 1,
        pages: vec![p0],
    });
    assert!(fixity(&drain(&mut rw)).is_empty());
    rw.take(Input::UnpinWrite {
        block: 1,
        pages: vec![p0],
    });
    assert!(
        fixity(&drain(&mut rw)).is_empty(),
        "decrementing write pin count 2 -> 1 must keep page fixed"
    );

    // Proposing a compaction move on write-pinned `p0` is refused, while late-write-pinning `p1`
    // while `Migrate` is open drops `p1`'s move with 0 extra refusals.
    rw.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 1,
    });
    let Some(Output::Migrate(q_mig1)) = drain(&mut rw)
        .into_iter()
        .find(|o| matches!(o, Output::Migrate(_)))
    else {
        panic!("expected Migrate question");
    };
    rw.take(Input::PinWrite {
        block: 1,
        pages: vec![p1],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![p1], true)]);
    rw.take(q_mig1.answer_ledger(vec![(p0, Location::Page(dst)), (p1, Location::Page(dst2))]));
    let outs = drain(&mut rw);
    assert!(
        !outs.iter().any(|o| matches!(o, Output::Move(_))),
        "neither write-pinned page may move: {outs:?}"
    );
    assert_eq!(rw.refusals(), 1);

    // Releasing the final write pin on `p0` emits `Fixed(false)` and allows compaction.
    rw.take(Input::UnpinWrite {
        block: 1,
        pages: vec![p0],
    });
    assert_eq!(fixity(&drain(&mut rw)), [(OWNER, vec![p0], false)]);
    assert!(!rw.has_page_pin(p0));

    rw.take(Input::Advance {
        client: OWNER.0,
        group: GROUP,
        completed: 2,
    });
    let Some(Output::Migrate(q_mig2)) = drain(&mut rw)
        .into_iter()
        .find(|o| matches!(o, Output::Migrate(_)))
    else {
        panic!("expected second Migrate question");
    };
    rw.take(q_mig2.answer_ledger(vec![(p0, Location::Page(dst))]));
    let mv = drain(&mut rw)
        .into_iter()
        .find_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .expect("unpinned p0 must become movable again");
    assert_eq!(mv.page(), p0);
    assert_eq!(mv.to(), Location::Page(dst));
    assert_eq!(rw.refusals(), 1);
    assert_apart(&rw);
}
