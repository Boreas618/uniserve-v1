//! The buffer pool's behaviour as its queue pairs see it: each request's
//! completions, and what the regions hold afterwards. Every step ends with
//! [`BufferPool::check`]. The serving queue pair's allocator is the
//! fixture's: it answers every question with the lowest free pages of the
//! KV arena and never moves a page.

use std::collections::{BTreeMap, BTreeSet};

use crate::key::Key;
use crate::storage::{
    Cause, Completion, Context, GROUPS, GroupId, Groups, Lender, Medium, OwnerId, Page, Request,
    RequestId,
};

mod core;
mod handoffs;
mod sessions;

use super::arena::Arenas;
use super::{BufferPool, Class, Group, Memories, Output, QueueId, Validity};

/// The KV class: an appended context of one position a block, each block one page of the KV
/// arena, with host copies of one unit.
const KV: u8 = 0;
/// The bytes of a KV page.
const PAGE: u64 = 64;
/// The class of stored trajectories: sized.
const TRAJECTORY: u8 = 1;
/// A media product: sized, one run on each of two ranks.
const PRODUCT: u8 = 2;
/// An encoder output: sized, in the first rank's product buffer, with host
/// copies in the host encoder pool.
const ENCODER: u8 = 3;

/// The regions: the KV arena, the slot rows of the two groups, the host KV
/// pool, the host latent pool, and the product buffers of two ranks.
const UNITS: u8 = 0;
const HOST: u8 = 3;
const LATENTS: u8 = 4;
/// The host encoder pool: units of 256 bytes, a part of 128 on each of two
/// ranks.
const ENCODERS: u8 = 7;
/// The decode group's KV arena of [`Fixture::apart`], which [`APART_QUEUE`] places.
const APART: u8 = 8;
/// The second queue pair of the serving session in [`Fixture::apart`].
const APART_QUEUE: (u32, u16) = (SERVING, 1);

const PREFILL: GroupId = GroupId(0);
const DECODE: GroupId = GroupId(1);

/// The host part both groups copy with unless a test says otherwise, as its
/// bit in a block's validity: part 0 on the one host, after the two groups'
/// memories.
const PART: Memories = Memories::one(2);
/// Part 0 on a second host.
const OTHER_PART: Memories = Memories::one(3);

/// A group whose ranks address the memory of bit `memory`, with its slot
/// rows in `slots`, its device regions per class, and `parts` the host
/// parts it copies every class with a host region with.
fn group(memory: u8, slots: u8, regions: Vec<Vec<u8>>, parts: Memories) -> Group {
    Group {
        parts: vec![parts, parts, Memories::NONE, parts],
        ..Group::new(memory, slots, regions)
    }
}

/// The serving engine's session and its queue pair.
const SERVING: u32 = 1;
const QUEUE: (u32, u16) = (SERVING, 0);

fn key(byte: u8) -> Key {
    Key([byte; 32])
}

/// The bytes of a unit of each region of the fixture.
fn part(region: u8) -> u64 {
    match region {
        UNITS | HOST => 64,
        1 | 2 => 8,
        LATENTS => 16,
        5 | 6 => 256,
        ENCODERS => 128,
        _ => panic!("the fixture has no region {region}"),
    }
}

/// The units `first .. first + count` of region `region`, as the queue pairs state them.
fn run(region: u8, first: u32, count: u32) -> Page {
    Page {
        arena: u32::from(region),
        offset: u64::from(first) * part(region),
        bytes: u64::from(count) * part(region),
    }
}

/// The KV page numbered `unit` of the KV arena: the arena's unit of that number.
fn page(unit: u32) -> Page {
    Page {
        arena: u32::from(UNITS),
        offset: u64::from(unit) * PAGE,
        bytes: PAGE,
    }
}

/// The number of a KV page of the KV arena.
fn unit_of(page: &Page) -> u32 {
    assert_eq!(
        page.arena,
        u32::from(UNITS),
        "a KV page lies in the KV arena"
    );
    u32::try_from(page.offset / PAGE).unwrap()
}

/// The classes of a session: KV blocks, stored trajectories, media
/// products, encoder outputs. Each states tensors of its own and the
/// serving layout's encoding.
fn classes() -> (Vec<Class>, u8) {
    laid_out([0; 32])
}

/// The classes of [`classes`], each in `encoding`: a session of another
/// parallel configuration of the same computation.
fn laid_out(encoding: [u8; 32]) -> (Vec<Class>, u8) {
    let class = |index: u8, units, host| Class {
        units,
        host,
        tensors: [index + 1; 32],
        encoding,
        context: None,
        pages: Vec::new(),
    };
    let classes = vec![
        Class {
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE, PAGE)],
            ..class(KV, 1, Some((HOST, 1)))
        },
        class(TRAJECTORY, 0, Some((LATENTS, 0))),
        class(PRODUCT, 0, None),
        class(ENCODER, 0, Some((ENCODERS, 0))),
    ];
    (classes, TRAJECTORY)
}

struct Fixture {
    pool: BufferPool,
    number: u64,
    pending: Vec<(QueueId, RequestId, Completion)>,
    /// The offsets of each arena the fixture's allocator has not given out.
    free_pages: BTreeMap<u32, BTreeSet<u64>>,
    /// The group each owner was attached to.
    groups: BTreeMap<u64, GroupId>,
    /// Follow control outputs emitted via `outbox.asked`.
    follow_outputs: Vec<Output>,
}

impl Fixture {
    /// A pool with a KV arena of four pages (1 to 4), two slot rows per group, two host KV
    /// units, eight host latent units, the product buffers of two ranks and sixteen host encoder
    /// units, and one session of two groups over two memories, both copying with one host part.
    fn new() -> Self {
        Self::with_parts(PART, PART)
    }

    /// As [`Self::new`], the prefill group copying with the host parts
    /// `prefill` and the decode group with `decode`.
    fn with_parts(prefill: Memories, decode: Memories) -> Self {
        Self::built(prefill, decode, 4, 2)
    }

    /// As [`Self::new`], with `host` host KV units.
    fn with_host_units(host: u32) -> Self {
        Self::built(PART, PART, 4, host)
    }

    /// As [`Self::new`], with the decode group's KV in an arena of its own ([`APART`], `units`
    /// pages), which a second queue pair of the session ([`APART_QUEUE`]) places, as two
    /// schedulers of one session each place their own group's pages in their own arena (an
    /// expert union's schedulers, one group each).
    fn apart(units: u32) -> Self {
        let mut fixture = Self::built_with(PART, PART, units, 2, true, classes());
        fixture.arena(APART_QUEUE, APART, units);
        fixture.checked();
        fixture
    }

    fn built(prefill: Memories, decode: Memories, units: u32, host: u32) -> Self {
        Self::built_with(prefill, decode, units, host, false, classes())
    }

    /// [`Self::with_host_units`] whose serving session's KV blocks each cover `positions` request
    /// positions ([`Context::Appended`]).
    fn with_block_positions(host: u32, positions: u32) -> Self {
        let (mut stated, trajectory) = classes();
        stated[usize::from(KV)].context = Some(Context::Appended { positions });
        Self::built_with(PART, PART, 4, host, false, (stated, trajectory))
    }

    fn built_with(
        prefill: Memories,
        decode: Memories,
        units: u32,
        host: u32,
        apart: bool,
        stated: (Vec<Class>, u8),
    ) -> Self {
        let mut pool = BufferPool::new((1_000, 1_000));
        for space in 0..9 {
            pool.grant(space, 0, 1 << 20);
        }
        assert_eq!(
            pool.open_region(
                "units",
                Medium::Device,
                0,
                (PAGE, PAGE),
                (0, units + 1, units + 1),
            ),
            UNITS
        );
        pool.open_region("prefill rows", Medium::Device, 1, (8, 8), (1, 2, 3));
        pool.open_region("decode rows", Medium::Device, 2, (8, 8), (1, 2, 3));
        assert_eq!(
            pool.open_region("host", Medium::Host, 3, (64, 64), (0, host, host)),
            HOST
        );
        assert_eq!(
            pool.open_region("latents", Medium::Host, 4, (16, 16), (0, 8, 8)),
            LATENTS
        );
        pool.open_region("products 0", Medium::Device, 5, (256, 256), (0, 4, 4));
        pool.open_region("products 1", Medium::Device, 6, (256, 256), (0, 4, 4));
        assert_eq!(
            pool.open_region("encoders", Medium::Host, 7, (256, 128), (0, 16, 16)),
            ENCODERS
        );
        if apart {
            assert_eq!(
                pool.open_region(
                    "decode units",
                    Medium::Device,
                    8,
                    (PAGE, PAGE),
                    (0, units + 1, units + 1),
                ),
                APART
            );
        }

        // The memories as admission numbers them: the groups' device memories, then the host
        // parts, which `PART` and `OTHER_PART` name.
        let mut reserved = Memories::NONE;
        for memory in [
            ("prefill".to_owned(), None),
            ("decode".to_owned(), None),
            ("host".to_owned(), Some(0)),
            ("other host".to_owned(), Some(0)),
        ] {
            pool.number_memory(memory, &mut reserved);
        }
        let regions = |kv| vec![vec![kv], Vec::new(), vec![5, 6], vec![5]];
        let decode_kv = if apart { APART } else { UNITS };
        pool.open(
            SERVING,
            1,
            false,
            stated,
            vec![
                (PREFILL, group(0, 1, regions(UNITS), prefill)),
                (DECODE, group(1, 2, regions(decode_kv), decode)),
            ],
        );
        let mut fixture = Self {
            pool,
            number: 0,
            pending: Vec::new(),
            free_pages: BTreeMap::new(),
            groups: BTreeMap::new(),
            follow_outputs: Vec::new(),
        };
        // The serving scheduler's allocator answers for the KV arena, which both groups' KV
        // class names.
        fixture.arena(QUEUE, UNITS, units);
        fixture.checked();
        fixture
    }

    /// The ledger of queue pair `queue`, whose allocator (the fixture's) answers for the arena
    /// region `region` of `pages + 1` units: it gives out pages 1 to `pages`, numbered as the
    /// region's units are, and never page 0.
    fn arena(&mut self, queue: QueueId, region: u8, pages: u32) {
        let bytes = u64::from(pages + 1) * PAGE;
        let ledger = Arenas::new(queue, &vec![(u32::from(region), Medium::Device, bytes)]).unwrap();
        self.pool
            .paging
            .ledgers
            .insert((queue, super::LEDGER_SHARED), ledger);
        let free = (1..=u64::from(pages)).map(|page| page * PAGE).collect();
        self.free_pages.insert(u32::from(region), free);
    }

    /// Queue pair `queue`, of a session that names the serving session's KV arena, takes the
    /// arena's lease, as an engine of the serving layout does when it is promoted: its steps place
    /// the pages from now on, which the fixture's one allocator gives out of the arena's one free
    /// list.
    fn lease(&mut self, queue: QueueId) {
        let id = self.submit(
            queue,
            Request::Lease {
                arena: u32::from(UNITS),
            },
        );
        assert_eq!(self.response(id), Some(Completion::Done));
    }

    /// Carries out what the ledgers asked and checks the pool's tables.
    fn checked(&mut self) {
        self.carry_out();
        if let Err(inconsistency) = self.pool.check() {
            panic!("{inconsistency}");
        }
    }

    /// Carries out what the pool's ledgers ask until they ask nothing more: each question
    /// answered with the lowest free pages, whole blocks or none (and no move), and freed pages
    /// taken back. As a Storage Server does, it gives the pool no `completed` word that did not
    /// move.
    fn carry_out(&mut self) {
        while let Some(output) = self.pool.next_asked() {
            let input = match output {
                Output::Allocate(question) => {
                    let mut offsets = Vec::new();
                    let demands = question.demands();
                    let mut d = 0;
                    while d < demands.len() {
                        // The demands of one page set are listed one after another, all in one
                        // arena: the set is placed whole or not at all.
                        let block = demands[d].0;
                        let size = demands[d..].iter().take_while(|(b, _)| *b == block).count();
                        let free = self.free_pages.get_mut(&demands[d].1.arena).unwrap();
                        let taken: Vec<u64> = free.iter().copied().take(size).collect();
                        if taken.len() == size {
                            for offset in &taken {
                                free.remove(offset);
                            }
                            offsets.extend(taken.into_iter().map(Some));
                        } else {
                            offsets.extend(std::iter::repeat_n(None, size));
                        }
                        d += size;
                    }
                    question.answer(offsets)
                }
                Output::Migrate(question) => question.answer(Vec::new()),
                Output::Move(moved) => moved.finished(true, Vec::new()),
                Output::Freed { pages, .. } => {
                    for freed in pages {
                        let free = self.free_pages.get_mut(&freed.arena).unwrap();
                        assert!(free.insert(freed.offset), "a page is freed once");
                    }
                    continue;
                }
                // The fixture's allocator moves nothing on its own, so fixity changes none of
                // its answers.
                Output::Fixed { .. } => continue,
                out @ (Output::FollowRemote { .. }
                | Output::StopFollowRemote { .. }
                | Output::FollowBatch { .. }
                | Output::FollowEnded { .. }) => {
                    self.follow_outputs.push(out);
                    continue;
                }
                other => panic!("the fixture's allocator carries out no {other:?}"),
            };
            crate::machine::Machine::take(&mut self.pool, input);
        }
    }

    /// Submits a request on a queue pair and returns its number.
    fn submit(&mut self, queue: (u32, u16), request: Request) -> RequestId {
        self.number += 1;
        let id = RequestId(self.number);
        self.pool.take(queue, id, request);
        self.carry_out();
        self.checked();
        id
    }

    /// `completed` of the serving session's group reaches `completed`.
    fn advance(&mut self, group: GroupId, completed: u64) {
        self.pool.advance(SERVING, group, completed);
        self.carry_out();
        self.checked();
    }

    /// Submits a request on the serving queue pair and returns the
    /// completion it has now, if any; other completions stay queued.
    fn ask(&mut self, request: Request) -> Option<Completion> {
        let id = self.submit(QUEUE, request);
        self.response(id)
    }

    /// The completion of a request, if it was produced.
    fn response(&mut self, id: RequestId) -> Option<Completion> {
        while let Some(item) = self.pool.next_completion() {
            self.pending.push(item);
        }
        let mut found = None;
        let mut kept = Vec::new();
        for (queue, request, completion) in self.pending.drain(..) {
            if request == id {
                found = Some(completion);
            } else {
                kept.push((queue, request, completion));
            }
        }
        self.pending = kept;
        found
    }

    fn drain_completions(&mut self) -> Vec<(QueueId, RequestId, Completion)> {
        while let Some(item) = self.pool.next_completion() {
            self.pending.push(item);
        }
        std::mem::take(&mut self.pending)
    }

    fn attach(&mut self, owner: u64, group: GroupId) -> u32 {
        match self.ask(Request::Attach {
            owner: OwnerId(owner),
            group,
        }) {
            Some(Completion::Attached { slot }) => {
                self.groups.insert(owner, group);
                slot
            }
            other => panic!("attach responded {other:?}"),
        }
    }

    /// The `Grow` of the owner's group's next batch that extends the owner's KV context through
    /// position `through`.
    fn grow(&mut self, owner: u64, through: u32) -> Option<Completion> {
        let group = self.groups[&owner];
        let stamp = self.pool.group_completed(SERVING, group).unwrap() + 1;
        self.ask(Request::Grow {
            group,
            stamp,
            items: vec![(OwnerId(owner), vec![(KV, through)])],
        })
    }

    /// Places `count` KV blocks at `at`, past the last the owner holds, and returns their pages'
    /// numbers.
    fn allocate(&mut self, owner: u64, at: u32, count: u32) -> Vec<u32> {
        match self.grow(owner, at + count) {
            Some(Completion::Place { blocks, .. }) => {
                assert!(blocks.iter().all(|block| block.0 == KV && block.1 >= at));
                blocks
                    .iter()
                    .flat_map(|block| block.2.iter().map(unit_of))
                    .collect()
            }
            other => panic!("grow responded {other:?}"),
        }
    }

    fn commit(
        &mut self,
        owner: u64,
        at: u32,
        name: u8,
        after: Vec<(GroupId, u64)>,
    ) -> Option<Completion> {
        self.ask(Request::Commit {
            owner: OwnerId(owner),
            class: KV,
            at,
            key: key(name),
            tokens: 64,
            after,
        })
    }

    fn release(
        &mut self,
        owner: u64,
        at: u32,
        count: u32,
        after: Vec<(GroupId, u64)>,
    ) -> Option<Completion> {
        self.ask(Request::Release {
            owner: OwnerId(owner),
            class: KV,
            at,
            count,
            after,
        })
    }

    fn pin(&mut self, owner: u64, at: u32, names: &[u8]) -> Option<Completion> {
        let keys = names.iter().map(|name| key(*name)).collect();
        self.ask(Request::Pin {
            owner: OwnerId(owner),
            class: KV,
            at,
            keys,
        })
    }

    fn detach(&mut self, owner: u64, after: Vec<(GroupId, u64)>) -> Option<Completion> {
        self.ask(Request::Detach {
            owner: OwnerId(owner),
            after,
        })
    }

    /// An owner on the prefill group that committed one block under `name`
    /// and detached: the block is shared without a pin. Returns its unit.
    fn cached(&mut self, owner: u64, name: u8) -> u32 {
        self.attach(owner, PREFILL);
        let unit = self.allocate(owner, 0, 1)[0];
        assert_eq!(
            self.commit(owner, 0, name, Vec::new()),
            Some(Completion::Committed)
        );
        assert_eq!(self.detach(owner, Vec::new()), Some(Completion::Done));
        unit
    }

    /// Runs a copy the pool responded with and finishes it.
    fn finish(&mut self, copy: RequestId, ok: bool) -> Option<Completion> {
        self.ask(Request::Finish {
            copy,
            ok,
            after: Vec::new(),
        })
    }

    /// The free units of a region, or the free pages of an arena.
    fn free(&self, region: u8) -> u32 {
        if let Some(free) = self.free_pages.get(&u32::from(region)) {
            u32::try_from(free.len()).unwrap()
        } else {
            self.pool.free_units(region)
        }
    }

    fn listing(&mut self) -> Vec<(Key, u8, u16, u8, Groups, Groups)> {
        match self.ask(Request::List) {
            Some(Completion::Listing { keys }) => keys,
            other => panic!("list responded {other:?}"),
        }
    }
}

fn drain_started(pool: &mut BufferPool) -> Vec<(QueueId, RequestId)> {
    let mut out = Vec::new();
    while let Some(item) = pool.next_started() {
        out.push(item);
    }
    out
}

fn drain_stopped(pool: &mut BufferPool) -> Vec<(QueueId, RequestId)> {
    let mut out = Vec::new();
    while let Some(item) = pool.next_stopped() {
        out.push(item);
    }
    out
}

/// The lender of this pool that an import of `session`'s owner `owner` names.
fn lender(session: u32, owner: u64) -> Lender {
    Lender {
        endpoint: None,
        session,
        owner: OwnerId(owner),
    }
}

/// Test-only helper returning committed (non-trial) cached device and host keys from `pool`.
fn cached_keys(pool: &BufferPool) -> (Vec<Key>, Vec<Key>) {
    let mut device = Vec::new();
    let mut host = Vec::new();
    for i in 0..pool.store.cache.len() {
        let key = *pool.store.cache.key_at(i);
        let entry = pool.store.cache.val_at(i);
        if entry.device.iter().any(|(_, maker)| maker.is_none()) {
            device.push(key);
        }
        if matches!(entry.host, Some((_, None, _))) {
            host.push(key);
        }
    }
    (device, host)
}

/// An import into owner `owner`'s positions `at .. at + count` from the lend of `lent`.
fn import(owner: u64, at: u32, count: u32, lent: u64) -> Request {
    Request::Import {
        owner: OwnerId(owner),
        tables: vec![(KV, at, count)],
        lender: lender(SERVING, lent),
        follow: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    }
}
