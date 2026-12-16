//! Sessions of engine epochs with the buffer pool: an engine's main process
//! opens its epoch's session on the server's socket, and its schedulers'
//! requests travel on their queue pairs in shared memory, which the buffer
//! pool's thread serves.
//!
//! The test process plays the engine: its main process (a head of the
//! epoch), its schedulers (the engine's ends of the queue pairs, whose
//! `completed` registers they write as the workers would) and its ranks
//! (workers). No GPU is needed: the regions' memory is host storage.

use std::collections::BTreeMap;
use std::os::fd::{AsFd as _, OwnedFd};
use std::os::unix::fs::FileExt as _;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ::storage::manifest::Segment as Held;
use ::storage::manifest::pages::{EntryField, Part};
use ::storage::manifest::region::IndexRange as Indices;
use ::storage::protocol::{
    ArenaClass, ArenaPage, BlockState, ErrorKind, Listing, UnitLayout, UnitRun, Waiting,
};
use ::storage::runtime::{
    Cause, Class, Completion, Context, Demand, Group, GroupId, Lender, Medium, Open, Opened,
    OwnerId, Page, Region, Registers, Request, RequestId, VERSIONS,
};
use ::storage::{
    Claim, Claimant, Client, Interest, Key, Location, Mode, QueueDescriptors, QueuePair, Role,
    Segment, Sharing, queue::Lane,
};

use crate::server::PutWhole as _;
use crate::server::{
    Running, claimed, device, engine_head, engine_head_before_reservations, epoch_worker, head,
    host, key, memfd, publish, scope, server_error, stand_in_program, tensor, with_stand_in,
    worker,
};

pub(crate) const PREFILL: GroupId = GroupId(0);
pub(crate) const DECODE: GroupId = GroupId(1);

/// The class of KV blocks: a page of one unit of the group's arena each, host copies of one unit.
pub(crate) const KV: u8 = 0;

/// The indices of the layout's regions: the prefill scheduler's arena, the host region and the
/// decode scheduler's arena.
pub(crate) const UNITS: usize = 0;
pub(crate) const HOST: usize = 3;
pub(crate) const DECODE_UNITS: usize = 4;

/// The bytes of one rank's part of a unit of the arenas: a KV page.
pub(crate) const PART: u64 = 32;

/// The arena region of `group`'s scheduler in epoch `epoch`.
pub(crate) fn arena(group: &str, epoch: u64) -> String {
    format!("{group} units {epoch}")
}

/// The unit of its arena a KV page lies in: its offset in parts of a unit.
pub(crate) fn unit(page: &Page) -> u32 {
    assert_eq!(page.offset % PART, 0, "a KV page lies on a unit");
    u32::try_from(page.offset / PART).unwrap()
}

/// A region of a layout, its units of `unit_bytes` in parts of `part_bytes`.
fn region(
    name: &str,
    tier: Medium,
    (unit_bytes, part_bytes): (u64, u64),
    reserved: u32,
    units: u32,
) -> Region {
    Region {
        name: name.into(),
        tier,
        space: name.into(),
        unit_bytes,
        part_bytes,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: String::new(),
    }
}

/// The layout of an engine epoch: a prefill group and a decode group on
/// memories of their own, each the only group of its scheduler, each scheduler with its own KV
/// arena of eight units (the epoch's own), their slot rows (two each, the epoch's own) and a
/// host region of four units of 32 bytes, two parts of 16.
pub(crate) fn layout(epoch: u64) -> Open {
    Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            region(&arena("prefill", epoch), Medium::Device, (64, PART), 0, 8),
            region(
                &format!("prefill rows {epoch}"),
                Medium::Device,
                (8, 8),
                1,
                2,
            ),
            region(
                &format!("decode rows {epoch}"),
                Medium::Device,
                (8, 8),
                1,
                2,
            ),
            region("host", Medium::Host, (32, 16), 0, 4),
            region(&arena("decode", epoch), Medium::Device, (64, PART), 0, 8),
        ],
        classes: vec![Class {
            units: 1,
            host: Some((HOST as u8, 1)),
            tensors: [0; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(PART, PART)],
        }],
        trajectory: KV,
        groups: vec![
            Group {
                id: PREFILL,
                memory: "gpu0".into(),
                slots: 1,
                regions: vec![vec![UNITS as u8]],
                receives: Vec::new(),
                parts: Vec::new(),
            },
            Group {
                id: DECODE,
                memory: "gpu1".into(),
                slots: 2,
                regions: vec![vec![DECODE_UNITS as u8]],
                receives: Vec::new(),
                parts: Vec::new(),
            },
        ],
        schedulers: vec![vec![PREFILL], vec![DECODE]],
    }
}

/// The queue pair's allocator, as the tests stand in for it: each page at the lowest offset of
/// its arena, at a multiple of its alignment, that no page it placed holds, and none when it
/// would pass the arena's end. It moves nothing.
#[derive(Default)]
pub(crate) struct FirstFit {
    /// The bytes of each arena, by number.
    bytes: BTreeMap<u32, u64>,
    /// The places it gave and were not freed, by arena and offset, with their bytes.
    held: BTreeMap<(u32, u64), u64>,
}

impl FirstFit {
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
        demands
            .iter()
            .map(|demand| {
                let mut offset = 0;
                for (&(_, at), &bytes) in self
                    .held
                    .range((demand.arena, 0)..=(demand.arena, u64::MAX))
                {
                    if at >= offset + demand.bytes {
                        break;
                    }
                    offset = offset.max((at + bytes).next_multiple_of(demand.align));
                }
                let end = self.bytes.get(&demand.arena).copied().unwrap_or(0);
                if offset + demand.bytes > end {
                    return None;
                }
                self.held.insert((demand.arena, offset), demand.bytes);
                Some(offset)
            })
            .collect()
    }

    fn free(&mut self, pages: &[Page]) {
        for page in pages {
            self.held.remove(&(page.arena, page.offset));
        }
    }
}

/// A scheduler's end of its queue pair and its registers, with the allocator it answers the
/// pool's questions with.
pub(crate) struct Scheduler {
    pair: QueuePair,
    registers: Registers,
    number: u64,
    allocator: FirstFit,
    /// The context classes its steps grow ([`Self::grow`]): the KV class unless stated.
    contexts: Vec<u8>,
}

impl Scheduler {
    /// Each scheduler of a response to `Open`, in order, whose allocator takes every region
    /// for an arena of units of [`PART`] bytes ([`Self::arena`] states another).
    pub(crate) fn all(opened: &Opened, descriptors: Vec<QueueDescriptors>) -> Vec<Self> {
        let bytes: BTreeMap<u32, u64> = opened
            .regions
            .iter()
            .map(|(number, units)| (u32::from(*number), u64::from(*units) * PART))
            .collect();
        opened
            .registers
            .iter()
            .zip(descriptors)
            .map(|(registers, descriptor)| Self {
                pair: QueuePair::open(descriptor, true).unwrap(),
                registers: registers.clone(),
                number: 0,
                allocator: FirstFit {
                    bytes: bytes.clone(),
                    held: BTreeMap::new(),
                },
                contexts: vec![KV],
            })
            .collect()
    }

    /// The allocator's arena numbered `number` takes `bytes`.
    pub(crate) fn arena(&mut self, number: u8, bytes: u64) {
        self.allocator.bytes.insert(u32::from(number), bytes);
    }

    /// The scheduler's steps grow the context classes `classes`.
    pub(crate) fn contexts(&mut self, classes: Vec<u8>) {
        self.contexts = classes;
    }

    /// Submits `request` under the next number on its priority lane (`Lane::Cold` for
    /// maintenance requests, `Lane::Hot` for online requests).
    pub(crate) fn submit(&mut self, request: Request) -> RequestId {
        let lane = match request {
            Request::List | Request::Evict { .. } | Request::SetTarget { .. } => Lane::Cold,
            _ => Lane::Hot,
        };
        self.number += 1;
        let id = RequestId(self.number);
        let mut record = Vec::new();
        request.encode(id, &mut record);
        assert!(
            self.pair.submit_on(lane, &record).unwrap(),
            "the {lane:?} submission queue is full"
        );
        id
    }

    /// The next completion of a request, within the tests' patience. What the pool asks the
    /// queue pair's allocator meanwhile is answered as the scheduler answers it ([`Self::serve`]).
    pub(crate) fn next(&mut self) -> (RequestId, Completion) {
        loop {
            let received = self.receive();
            if let Some(completion) = self.serve(received) {
                return completion;
            }
        }
    }

    /// Serves `received` when the pool addressed it to the allocator: each page asked for is
    /// placed by [`FirstFit`], no move is asked on the allocator's own, the places freed are
    /// taken back, and a lend's end is taken as read. A completion of a request is returned.
    fn serve(&mut self, received: (RequestId, Completion)) -> Option<(RequestId, Completion)> {
        match received {
            (
                RequestId(0),
                Completion::Upcall {
                    question,
                    migrate,
                    demands,
                    held,
                    ..
                },
            ) => {
                if let Some(held) = held {
                    assert!(
                        held.is_empty(),
                        "the arenas hold {held:?} before a question"
                    );
                }
                let offsets = if migrate {
                    Vec::new()
                } else {
                    self.allocator.allocate(&demands)
                };
                self.submit(Request::Reply {
                    question,
                    offsets,
                    moves: Vec::new(),
                });
                None
            }
            (RequestId(0), Completion::Freed { pages } | Completion::Undone { pages }) => {
                self.allocator.free(&pages);
                None
            }
            // A lend of this queue pair ended (its importer gave it back or its lease passed):
            // a notice to the lender, which only a draining scheduler waits on.
            (RequestId(0), Completion::Returned { .. }) => None,
            // Authoritative fixity notices to the allocator (`FirstFit` proposes no moves).
            (RequestId(0), Completion::Fixed { .. }) => None,
            completion => Some(completion),
        }
    }

    /// Answers the next question the pool asks the queue pair's allocator as [`Self::serve`]
    /// answers it, serving what else arrives under number 0 first. The pool takes a queue pair's
    /// requests in order, so a request submitted after this returns is taken after the answer.
    ///
    /// Panics when a completion of a request arrives before the question.
    pub(crate) fn answer(&mut self) {
        loop {
            let received = self.receive();
            let question = matches!(received, (RequestId(0), Completion::Upcall { .. }));
            if let Some(completion) = self.serve(received) {
                panic!("{completion:?} arrived before the allocator was asked");
            }
            if question {
                return;
            }
        }
    }

    /// Waits for an unsolicited `Completion::Returned { owner }` notice on this queue pair.
    pub(crate) fn wait_returned(&mut self, expected: OwnerId) {
        loop {
            match self.receive() {
                (RequestId(0), Completion::Returned { owner }) if owner == expected => return,
                received => {
                    if let Some(other) = self.serve(received) {
                        panic!("expected Returned({expected:?}), got {other:?}");
                    }
                }
            }
        }
    }

    /// The next completion on the queue pair, of a request or under number 0.
    fn receive(&mut self) -> (RequestId, Completion) {
        let deadline = Instant::now() + crate::PATIENCE;
        let mut record = Vec::new();
        loop {
            let seen = self.pair.signals();
            if self.pair.next_completion(&mut record).unwrap() {
                return Completion::decode(&record).unwrap();
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let woken = self.pair.wait(Interest::RECORDS, seen, Some(remaining));
            assert!(woken.unwrap(), "no completion arrived");
        }
    }

    /// Submits `request` and returns its completion, the next to arrive.
    pub(crate) fn ask(&mut self, request: Request) -> Completion {
        let id = self.submit(request);
        let (responded, completion) = self.next();
        assert_eq!(responded, id, "{completion:?} responds to another request");
        completion
    }

    /// Writes the `completed` word of the scheduler's group `index`, as its
    /// worker does.
    pub(crate) fn complete_batches(&self, index: usize, completed: u64) {
        let register = self.registers.completed[index] as usize;
        self.pair
            .register(register)
            .store(completed, Ordering::Release);
        self.pair.notify_registers();
    }

    /// Grows owner `owner`'s contexts on `group` through position `through` for the step of
    /// batch `stamp`, the pool asking the allocator for the pages: the pages of the blocks it
    /// placed, by class and position, or `None` when it found no room.
    pub(crate) fn grow(
        &mut self,
        owner: u64,
        group: GroupId,
        stamp: u64,
        through: u32,
    ) -> Option<Vec<(u8, u32, Vec<Page>)>> {
        let grow = Request::Grow {
            group,
            stamp,
            items: vec![(
                OwnerId(owner),
                self.contexts
                    .iter()
                    .map(|&class| (class, through))
                    .collect(),
            )],
        };
        match self.ask(grow) {
            Completion::Place { blocks, .. } => Some(blocks),
            Completion::Shortage { .. } => None,
            other => panic!("a grow was answered {other:?}"),
        }
    }
}

/// The buffer pool of the deployment as an operator lists it.
pub(crate) fn listed(socket: &std::path::Path) -> ::storage::protocol::BufferPoolListing {
    let mut operator = Client::connect(socket, Role::Operator).unwrap();
    let listing = operator.list().unwrap();
    listing
        .buffer_pools
        .into_iter()
        .find(|pool| pool.deployment == "model")
        .expect("the deployment's buffer pool is listed")
}

#[test]
fn an_engine_opens_a_session_and_its_schedulers_are_served_on_their_queue_pairs() {
    serve_a_session(&Running::with_children(None));
}

/// An engine opens a session on `server`, its two schedulers are served on
/// their queue pairs, and it closes the session.
pub(crate) fn serve_a_session(server: &Running) {
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut engine = engine_head(&server.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let units: Vec<u32> = opened.regions.iter().map(|(_, units)| *units).collect();
    assert_eq!(units, [8, 2, 2, 4, 8]);
    let number = u32::from(opened.regions[UNITS].0);
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let [prefill, decode] = &mut schedulers[..] else {
        panic!("two schedulers were responded to");
    };

    // An owner on the prefill group, two private blocks, a commit stamped
    // with the prefill group's batch 5.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: PREFILL,
    };
    assert_eq!(prefill.ask(attach), Completion::Attached { slot: 1 });
    let page = |offset| Page {
        arena: number,
        offset,
        bytes: PART,
    };
    let placed = vec![(KV, 0, vec![page(0)]), (KV, 1, vec![page(PART)])];
    assert_eq!(prefill.grow(1, PREFILL, 1, 128), Some(placed));
    let commit = prefill.submit(Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: vec![(PREFILL, 5)],
    });

    // The commit takes effect when the group's `completed` reaches its stamp.
    //
    // A batch's end with no question open asks the allocator for the moves it wants (`migrate`).
    // The scheduler answers before its next request, so the pool has taken the answer before
    // batch 5 completes, and that end asks again: every run gives the pool the same inputs.
    prefill.complete_batches(0, 4);
    prefill.answer();
    let release = Request::Release {
        owner: OwnerId(1),
        class: KV,
        at: 1,
        count: 1,
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(release), Completion::Done);
    prefill.complete_batches(0, 5);
    assert_eq!(prefill.next(), (commit, Completion::Committed));

    // The owner's pin is a holder: once it leaves, the cache alone holds the shared block.
    let detach = Request::Detach {
        owner: OwnerId(1),
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(detach), Completion::Done);

    // The decode scheduler's queue pair is its own: its group's memory does
    // not hold the block, so a pin finds nothing there.
    let attach = Request::Attach {
        owner: OwnerId(2),
        group: DECODE,
    };
    assert_eq!(decode.ask(attach), Completion::Attached { slot: 1 });
    let pin = Request::Pin {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let none = Completion::Pinned {
        blocks: Vec::new(),
        host: 0,
    };
    assert_eq!(decode.ask(pin), none);

    // A record that is no request is refused under its number.
    let mut record = 50_u64.to_le_bytes().to_vec();
    record.push(200);
    assert!(decode.pair.submit(&record).unwrap());
    let refused = Completion::Refused {
        cause: Cause::Request,
    };
    assert_eq!(decode.next(), (RequestId(50), refused));

    // The operator sees the shared block, the decode owner's slot row and
    // what each group last completed.
    let pool = listed(&server.socket);
    let shared = pool
        .blocks
        .iter()
        .find(|count| count.region == arena("prefill", 0));
    let shared = shared.map(|count| (count.class, count.state, count.blocks));
    assert_eq!(shared, Some((Some(KV), BlockState::Shared, 1)));
    let groups: Vec<(u8, u64)> = pool
        .groups
        .iter()
        .map(|group| (group.group, group.completed))
        .collect();
    assert_eq!(groups, [(0, 5), (1, 0)]);

    // Closing the session detaches its owners; what it committed stays.
    engine.close_pool().unwrap();
    let pool = listed(&server.socket);
    assert!(pool.groups.is_empty());
    assert_eq!(
        pool.blocks
            .iter()
            .map(|count| count.region.as_str())
            .collect::<Vec<_>>(),
        Vec::<&str>::new(),
        "the KV arena closed with its last session, and its copies with it"
    );
}

/// A head that resolves the cached blocks of its arena's tail by page address is served in a
/// protocol version that no server ignoring the tail speaks, so across a handover of the server
/// its query is still answered with the blocks and never with the segment table: a successor of a
/// build before [`TAIL_PAGES`] refuses to take the connection over (a successor refuses a version
/// its window does not hold), and one that takes it over resolves the tail. Only the pages that
/// hold a cached block no request holds are named in the answer, each block once.
///
/// [`TAIL_PAGES`]: ::storage::protocol::TAIL_PAGES
#[test]
fn a_head_resolves_its_arena_tail_in_a_version_a_server_ignoring_the_tail_does_not_speak() {
    use ::storage::protocol::{CachedBlock, Request as Query, TAIL_PAGES, TailPages};

    let mut server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut engine = engine_head(&server.socket, 0, claim);
    assert!(
        engine.version() >= TAIL_PAGES,
        "a head agreed on version {}, which a server that ignores a segment tail speaks",
        engine.version()
    );
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let number = u32::from(opened.regions[UNITS].0);
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    // Owner 1 places two pages of the prefill arena, commits the first under key 7 once batch 5
    // completes, releases the second at once and detaches: the cache alone holds the first
    // page's block, and the second page holds no block.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: PREFILL,
    };
    assert_eq!(prefill.ask(attach), Completion::Attached { slot: 1 });
    let page = |offset| Page {
        arena: number,
        offset,
        bytes: PART,
    };
    let placed = vec![(KV, 0, vec![page(0)]), (KV, 1, vec![page(PART)])];
    assert_eq!(prefill.grow(1, PREFILL, 1, 128), Some(placed));
    let commit = prefill.submit(Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: vec![(PREFILL, 5)],
    });
    prefill.complete_batches(0, 4);
    prefill.answer();
    let release = Request::Release {
        owner: OwnerId(1),
        class: KV,
        at: 1,
        count: 1,
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(release), Completion::Done);
    prefill.complete_batches(0, 5);
    assert_eq!(prefill.next(), (commit, Completion::Committed));
    let detach = Request::Detach {
        owner: OwnerId(1),
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(detach), Completion::Done);

    // The tail from the first page on, last page first, as a scheduler names it: the decode group
    // reads no block of the prefill arena, so the prefill group is the block's source.
    let tail = Query::Segments {
        region: arena("prefill", 0),
        tail: Some(TailPages {
            arena: number,
            groups: vec![DECODE, PREFILL],
            offsets: vec![PART, 0, 0],
        }),
    };
    let cached = vec![CachedBlock {
        group: PREFILL,
        class: KV,
        key: key(7),
        hosted: false,
        offset: 0,
    }];
    let resolved = |engine: &mut Client| {
        let (response, _) = engine.call(&tail, &[]).unwrap();
        response.into_cached_blocks().unwrap()
    };
    assert_eq!(resolved(&mut engine), cached);

    // The successor serves the head's connection in the version it agreed on and resolves its
    // tail as its predecessor did.
    server.hand_over(Some(stand_in_program()));
    assert_eq!(resolved(&mut engine), cached);

    engine.close_pool().unwrap();
}

/// Bytes a detached owner gave up return before the next step is placed though no batch completes
/// after the detach: a group that one request's step fills, whose last batch completed, places
/// the next request's step in the same bytes.
#[test]
fn an_idle_group_places_the_next_step_in_the_bytes_a_detached_owner_gave_up() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut engine = engine_head(&server.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    // Owner 1's step, batch 1, fills the prefill arena's eight units, a block of 64 positions
    // each, and completes.
    let attach = |owner| Request::Attach {
        owner: OwnerId(owner),
        group: PREFILL,
    };
    assert_eq!(prefill.ask(attach(1)), Completion::Attached { slot: 1 });
    let filled = prefill
        .grow(1, PREFILL, 1, 8 * 64)
        .map(|blocks| blocks.len());
    assert_eq!(filled, Some(8));
    prefill.complete_batches(0, 1);
    let detach = Request::Detach {
        owner: OwnerId(1),
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(detach), Completion::Done);

    // No batch completes from here on: owner 2's step, batch 2, is placed in the bytes owner 1
    // gave up.
    assert_eq!(prefill.ask(attach(2)), Completion::Attached { slot: 1 });
    let placed = prefill
        .grow(2, PREFILL, 2, 8 * 64)
        .map(|blocks| blocks.len());
    assert_eq!(placed, Some(8));

    engine.close_pool().unwrap();
}

/// The operator's `list` prints each deployment's buffer pool as the architecture documentation states
/// it, a line each: the blocks of each region and class in each observed state, each worker group's `completed` word with the stamps of what waits on it,
/// and each request whose copies are in flight.
#[test]
fn the_operator_s_list_prints_the_buffer_pool_s_blocks_groups_and_copies() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut engine = engine_head(&server.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    // An owner on the prefill group holds a slot row and three private blocks.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: PREFILL,
    };
    assert_eq!(prefill.ask(attach), Completion::Attached { slot: 1 });
    assert!(prefill.grow(1, PREFILL, 1, 192).is_some());

    // The first block is committed at once: shared, the owner's pin on it. The second's commit
    // waits for the prefill group's batch 9, and the second stays private. The third leaves the
    // owner's table at once, but its release waits for batch 9: only the waiting release holds
    // it, and it is retired.
    let commit = |at, byte, after| Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at,
        key: key(byte),
        tokens: 64,
        after,
    };
    assert_eq!(prefill.ask(commit(0, 7, Vec::new())), Completion::Committed);
    prefill.submit(commit(1, 8, vec![(PREFILL, 9)]));
    let release = Request::Release {
        owner: OwnerId(1),
        class: KV,
        at: 2,
        count: 1,
        after: vec![(PREFILL, 9)],
    };
    assert_eq!(prefill.ask(release), Completion::Done);

    // A store of the shared block to the host: its copy, which the prefill group's workers
    // runs, is in flight until its `Finish`, and the host block it writes is private until then.
    let store = prefill.submit(Request::Store {
        group: PREFILL,
        keys: vec![key(7)],
        tier: Medium::Host,
        reservation: None,
    });
    let (responded, response) = prefill.next();
    assert!(
        responded == store && matches!(response, Completion::Copy { .. }),
        "{responded:?} responded {response:?}"
    );

    // The operator's command prints the listing as JSON for tools.
    let mut printed = Vec::new();
    storage_server::list(
        &server.socket,
        storage_server::Rendering::Json,
        &mut printed,
    )
    .unwrap();
    let listing: Listing = serde_json::from_slice(&printed).unwrap();
    let [pool] = &listing.buffer_pools[..] else {
        panic!("one buffer pool is listed: {listing:?}");
    };
    assert_eq!(pool.deployment, "model");
    let blocks = |region: &str, class: Option<u8>, state: BlockState| {
        let found = pool
            .blocks
            .iter()
            .find(|count| count.region == region && count.class == class && count.state == state);
        found.map(|count| count.blocks)
    };
    let units = arena("prefill", 0);
    assert_eq!(blocks(&units, Some(0), BlockState::Shared), Some(1));
    assert_eq!(blocks(&units, Some(0), BlockState::Private), Some(1));
    assert_eq!(blocks(&units, Some(0), BlockState::Retired), Some(1));
    assert_eq!(blocks("host", Some(0), BlockState::Private), Some(1));
    assert_eq!(blocks("prefill rows 0", None, BlockState::Private), Some(1));
    assert_eq!(pool.blocks.len(), 5, "{pool:?}");

    let groups: Vec<(u8, u64)> = pool
        .groups
        .iter()
        .map(|group| (group.group, group.completed))
        .collect();
    assert_eq!(groups, [(0, 0), (1, 0)]);
    let waiting: Vec<&[(u64, Waiting)]> =
        pool.groups.iter().map(|group| &group.waiting[..]).collect();
    assert_eq!(
        waiting,
        [&[(9, Waiting::Commit), (9, Waiting::Release)][..], &[][..]]
    );
    let copies: Vec<(Option<u64>, u16, u64, u32)> = pool
        .copies
        .iter()
        .map(|copy| (copy.epoch, copy.scheduler, copy.request, copy.copies))
        .collect();
    assert_eq!(copies, [(Some(0), 0, store.0, 1)]);
}

#[test]
fn a_session_is_refused_what_the_server_does_not_serve() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0, 1]);
    let mut engine = engine_head(&server.socket, 0, claim);

    // A window of the interface's versions that shares none with the server's, both named, and
    // another epoch than the head's.
    for version in [VERSIONS.oldest() - 1, VERSIONS.newest() + 1] {
        let mut other = layout(0);
        other.oldest = version;
        other.newest = None;
        let refused = engine.open_pool(other).unwrap_err();
        let ::storage::Error::Server { kind, message } = refused else {
            panic!("{refused}");
        };
        assert_eq!(kind, ErrorKind::Invalid);
        assert!(
            message.contains(&format!("speaks versions {version} "))
                && message.contains(&format!("buffer pool {VERSIONS}")),
            "{message}"
        );
    }
    assert_eq!(
        server_error(engine.open_pool(layout(1))),
        ErrorKind::Invalid
    );

    // One session per engine of an epoch.
    let (first, _) = engine.open_pool(layout(0)).unwrap();
    assert_eq!(server_error(engine.open_pool(layout(0))), ErrorKind::Held);

    // A region stated again under its name is that region, of its layout.
    let mut next = engine_head(&server.socket, 1, claim);
    let mut restated = layout(1);
    restated.regions[HOST].unit_bytes = 64;
    assert_eq!(server_error(next.open_pool(restated)), ErrorKind::Invalid);

    // At most 64 memories and host parts over the deployment's sessions.
    let mut wide = layout(1);
    for index in 2..66 {
        wide.groups.push(Group {
            id: GroupId(index),
            memory: format!("gpu{index}"),
            slots: 1,
            regions: vec![vec![DECODE_UNITS as u8]],
            receives: Vec::new(),
            parts: Vec::new(),
        });
        wide.schedulers[1].push(GroupId(index));
    }
    assert_eq!(server_error(next.open_pool(wide)), ErrorKind::Invalid);

    // Two epochs of one layout name the same host region; their arenas and slot rows are each
    // epoch's own.
    let (second, _) = next.open_pool(layout(1)).unwrap();
    assert_eq!(second.regions[HOST], first.regions[HOST]);
    assert_ne!(second.regions[UNITS].0, first.regions[UNITS].0);
    assert_ne!(second.regions[1].0, first.regions[1].0);
}

/// Another epoch whose layout names the serving epoch's arena (a target of its layout, the
/// previous epoch at a rollback) opens a session that maps it: the arena is the serving epoch's
/// region, one ledger whose lease the serving engine's scheduler holds until the other epoch's
/// promotion takes it (`Request::Lease`).
#[test]
fn another_epoch_naming_the_serving_epochs_arena_maps_it() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0, 1]);
    let mut serving = engine_head(&server.socket, 0, claim);
    let (first, _) = serving.open_pool(layout(0)).unwrap();

    let mut target = engine_head(&server.socket, 1, claim);
    let mut shared = layout(1);
    shared.regions[UNITS] = layout(0).regions[UNITS].clone();
    let (second, _) = target.open_pool(shared).unwrap();
    assert_eq!(second.regions[UNITS].0, first.regions[UNITS].0);
}

/// The standby of an epoch's serving engine, its own engine of the epoch (its own launch
/// generation), opens a session of its own beside the serving engine's: it names the epoch's
/// host region and finds its segment table, and keeps arenas and slot rows of its own. Each
/// engine's session closes on its own, and the other stays open.
#[test]
fn an_epochs_standby_opens_a_session_of_its_own_beside_its_serving_engines() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut serving = engine_head(&server.socket, 0, claim);
    let (opened, _) = serving.open_pool(layout(0)).unwrap();

    let mut standby = Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 2,
            claim: Some(claim),
        },
    )
    .unwrap();
    let mut own = layout(0);
    for (index, name) in [
        (UNITS, "prefill units of the standby"),
        (1, "prefill rows of the standby"),
        (2, "decode rows of the standby"),
        (DECODE_UNITS, "decode units of the standby"),
    ] {
        own.regions[index].name = name.to_owned();
        own.regions[index].space = name.to_owned();
    }
    let (beside, _) = standby.open_pool(own.clone()).unwrap();
    assert_eq!(beside.regions[HOST], opened.regions[HOST]);
    assert_eq!(beside.segments[HOST], opened.segments[HOST]);
    assert_ne!(beside.regions[UNITS].0, opened.regions[UNITS].0);
    assert_ne!(beside.regions[1].0, opened.regions[1].0);
    assert_eq!(server_error(standby.open_pool(own)), ErrorKind::Held);

    standby.close_pool().unwrap();
    serving.close_pool().unwrap();
}

/// A session opens only under its deployment's current claim, for an epoch the claim holds, and
/// is its opener's connection's: a process of the host that names the deployment in its hello
/// without the claim's token, with a token the server did not issue, or for an epoch the claim
/// does not hold opens nothing, and no other connection closes the session, even one that states
/// the claim and names the same engine, nor once the opener's connection closed while the
/// engine's processes (here this test's own) live on.
#[test]
fn a_session_opens_only_under_its_claim_and_closes_only_on_its_opener_s_connection() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let head_of = |epoch, claim| {
        Client::connect(
            &server.socket,
            Role::Head {
                deployment: "model".into(),
                epoch,
                generation: 0,
                claim,
            },
        )
        .unwrap()
    };

    for (epoch, stated) in [(0, None), (0, Some(Claim([7; 16]))), (1, Some(claim))] {
        let mut impostor = head_of(epoch, stated);
        let refused = impostor.open_pool(layout(epoch));
        assert_eq!(server_error(refused), ErrorKind::Invalid, "{stated:?}");
    }

    // The engine opens its session under the claim: none of the refused opens took it.
    let mut engine = head_of(0, Some(claim));
    engine.open_pool(layout(0)).unwrap();

    // Another connection naming the same engine closes nothing: the session stays the opener's,
    // so opening it again is refused as held, until the opener closes it.
    let mut other = head_of(0, Some(claim));
    assert_eq!(server_error(other.close_pool()), ErrorKind::Invalid);
    assert_eq!(server_error(other.open_pool(layout(0))), ErrorKind::Held);
    engine.close_pool().unwrap();

    // Once its opener's connection closes, the session waits for the engine's processes, and no
    // connection closes it meanwhile.
    other.open_pool(layout(0)).unwrap();
    drop(other);
    let mut late = head_of(0, Some(claim));
    assert_eq!(server_error(late.close_pool()), ErrorKind::Invalid);
    assert_eq!(server_error(late.open_pool(layout(0))), ErrorKind::Held);
}

/// A worker of `group`'s rank `rank`, of epoch 0.
pub(crate) fn rank(socket: &Path, group: &str, rank: u32, claim: Claim) -> Client {
    worker(socket, scope(group, rank), 1, claim)
}

/// The heads of each layer of the KV region of the handoff cases, the bytes of a head of a
/// token, the tokens of a page and the units a rank holds: a page of a rank that holds both heads
/// is its keys' plane, two tokens of two heads of four bytes, then its values' plane, one unit.
pub(crate) const HEADS: u32 = 2;
pub(crate) const HEAD_BYTES: u32 = 4;
pub(crate) const PAGE: u32 = 2;
const CELLS: u32 = 9;

/// Where a page's values' plane begins, on every rank: half a unit in.
const VALUES: u64 = PART / 2;

/// How a rank holding `heads` heads from `offset` lays out a KV page in the copy manifest's
/// vocabulary: a page a unit of its arena, its keys from byte 0 and its values from [`VALUES`],
/// each [`PAGE`] entries of the rank's heads of the logical planes `kv/0/keys/0` and
/// `kv/0/values/0`.
pub(crate) fn kv_layout(offset: u32, heads: u32) -> UnitLayout {
    let plane = |name: &str, at: u64| Part {
        offset: at,
        per_page: u64::from(PAGE),
        entry_bytes: u64::from(heads * HEAD_BYTES),
        fields: vec![EntryField {
            tensor: format!("kv/0/{name}/0"),
            dtype: "uint8".into(),
            element: 1,
            offset: 0,
            entry: vec![u64::from(HEADS), u64::from(HEAD_BYTES)],
            dims: vec!["head".into(), "byte".into()],
            units: vec![1, 0],
            held: vec![
                vec![Held {
                    span: Indices::range(u64::from(offset), u64::from(heads)),
                    local: 0,
                }],
                vec![Held {
                    span: Indices::range(0, u64::from(HEAD_BYTES)),
                    local: 0,
                }],
            ],
            strides: vec![u64::from(HEAD_BYTES), 1],
        }],
        scaled: false,
        local: false,
    };
    UnitLayout {
        paged: vec![ArenaClass {
            class: KV,
            positions: 64,
            pages: vec![ArenaPage {
                bytes: PART,
                parts: vec![plane("keys", 0), plane("values", VALUES)],
            }],
            scales: Vec::new(),
        }],
    }
}

/// Where a rank keeps its part of the arena's units in the tensor `key` at `location`: one field,
/// [`CELLS`] units of [`PART`] bytes from the tensor's first byte.
pub(crate) fn kv_runs(key: Key, location: Location) -> Vec<UnitRun> {
    vec![UnitRun {
        field: "arena/0".into(),
        key,
        location,
        first: 0,
        count: CELLS,
        offset: 0,
        bytes: PART,
    }]
}

/// The bytes of a rank's tensor of [`kv_runs`].
pub(crate) fn kv_bytes() -> u64 {
    u64::from(CELLS) * PART
}

/// Places the units of `rank` of `group`, held in the tensor `key` at `location`, as part
/// `part` of its group's `memory`, holding `heads` heads from `offset` ([`kv_runs`],
/// [`kv_layout`]). The units lie in the group's arena of epoch 0, the region [`layout`] opens
/// for the group: an import plans its copies from the ranks placed in the region its pages
/// lie in, so a rank placed in any other region leaves the import without a side.
pub(crate) fn place_kv(
    rank: &mut Client,
    (group, memory, part): (&str, &str, u32),
    key: Key,
    (offset, heads): (u32, u32),
    location: Location,
) {
    rank.place(
        arena(group, 0),
        memory.into(),
        part,
        kv_runs(key, location),
        Some(kv_layout(offset, heads)),
    )
    .unwrap();
}

/// The byte of plane `plane` (keys or values) of page `page`, token `token`, head `head`.
pub(crate) fn kv_byte(page: u32, plane: u32, token: u32, head: u32, byte: u32) -> u8 {
    (page * 37 + plane * 19 + token * 7 + head * 5 + byte + 1) as u8
}

/// Writes pages, page `index` into unit `units[index]`, as a rank holding `heads` heads from
/// `offset` holds them in the tensor `file` laid out by [`kv_runs`] and [`kv_layout`].
pub(crate) fn write_pages(file: &std::fs::File, units: &[u32], (offset, heads): (u32, u32)) {
    for (page, unit) in units.iter().enumerate() {
        for kind in 0..2 {
            let mut bytes = Vec::new();
            for token in 0..PAGE {
                for head in offset..offset + heads {
                    for byte in 0..HEAD_BYTES {
                        bytes.push(kv_byte(page as u32, kind, token, head, byte));
                    }
                }
            }
            let at = u64::from(*unit) * PART + u64::from(kind) * VALUES;
            file.write_all_at(&bytes, at).unwrap();
        }
    }
}

/// The ranks of the handoff cases' two replicas, on one server: the prefill group's rank 0,
/// which holds both heads, and the decode group's ranks 0 and 1, one head each; each with the
/// tensor it holds its units in, placed in its group's memory.
pub(crate) fn handoff_ranks(socket: &Path, claim: Claim) -> [(Client, OwnedFd); 3] {
    let placed =
        |group: &str, number: u32, memory: &str, part: u32, (offset, heads): (u32, u32)| {
            let mut rank = rank(socket, group, number, claim);
            let storage = memfd(&vec![0; kv_bytes() as usize]);
            let name = 20 + number as u8 + if group == "decode" { 10 } else { 0 };
            let values = tensor(key(name), "kv", 0, 0, Sharing::Private);
            let storage = rank
                .put_whole(vec![values], &[(host(kv_bytes()), storage.as_fd())])
                .unwrap()
                .remove(0);
            place_kv(
                &mut rank,
                (group, memory, part),
                key(name),
                (offset, heads),
                Location::Host { numa_node: None },
            );
            (rank, OwnedFd::from(storage))
        };
    [
        placed("prefill", 0, "gpu0", 0, (0, HEADS)),
        placed("decode", 1, "gpu1", 0, (0, 1)),
        placed("decode", 2, "gpu1", 1, (1, 1)),
    ]
}

/// Lends owner 1 of the prefill scheduler, whose rank wrote two pages into the units of its
/// arena they lie in (`write`, given the units), and attaches owner 2 of the decode scheduler.
/// Returns the lender.
pub(crate) fn lend_two_pages(
    schedulers: &mut [Scheduler],
    opened: &Opened,
    write: impl FnOnce(&[u32]),
) -> Lender {
    let lender = lend_pages(&mut schedulers[0], opened, write);
    attach_decode(&mut schedulers[1]);
    lender
}

/// Attaches owner `owner` to `group` through `scheduler`.
pub(crate) fn attach(scheduler: &mut Scheduler, owner: u64, group: GroupId) {
    let attach = Request::Attach {
        owner: OwnerId(owner),
        group,
    };
    assert!(matches!(scheduler.ask(attach), Completion::Attached { .. }));
}

/// The decode scheduler attaches owner 2, which imports a lend.
pub(crate) fn attach_decode(decode: &mut Scheduler) {
    attach(decode, 2, DECODE);
}

/// The prefill scheduler's half of [`lend_two_pages`]: owner 1 grows into two pages, `write`
/// fills their units, and the owner lends them.
pub(crate) fn lend_pages(
    prefill: &mut Scheduler,
    opened: &Opened,
    write: impl FnOnce(&[u32]),
) -> Lender {
    attach(prefill, 1, PREFILL);
    let placed = prefill
        .grow(1, PREFILL, 1, 128)
        .expect("the arena has room");
    let lent: Vec<u32> = placed
        .iter()
        .flat_map(|(.., pages)| pages.iter().map(unit))
        .collect();
    write(&lent);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 60_000_000_000,
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(lend), Completion::Done);
    Lender {
        endpoint: None,
        session: opened.session,
        owner: OwnerId(1),
    }
}

/// The units of an import's response: the units of the importer's arena its pages lie in.
pub(crate) fn imported_units(completion: Completion) -> Vec<u32> {
    let Completion::Imported { pages } = completion else {
        panic!("the import responded {completion:?}");
    };
    pages.iter().map(unit).collect()
}

/// The class of recurrent-state blocks in [`hybrid_layout`]: one page of two units of the
/// group's arena a request.
pub(crate) const STATE: u8 = 1;

/// The units of one state block.
const STATE_UNITS: u32 = 2;

/// [`layout`] with the class of recurrent-state blocks, kept in each group's arena: a hybrid
/// model's two replicas.
pub(crate) fn hybrid_layout(epoch: u64) -> Open {
    let mut open = layout(epoch);
    open.classes.push(Class {
        units: 0,
        host: None,
        tensors: [0; 32],
        encoding: [0; 32],
        context: Some(Context::Overwritten),
        pages: vec![(u64::from(STATE_UNITS) * PART, PART)],
    });
    for group in &mut open.groups {
        let arena = group.regions[0].clone();
        group.regions.push(arena);
    }
    open
}

/// The bytes of a state block.
pub(crate) const STATE_BYTES: u64 = STATE_UNITS as u64 * PART;

/// [`kv_layout`] with the class of recurrent-state blocks, which the model states no split of:
/// each block one state, the rank's own bytes of the whole page.
pub(crate) fn hybrid_kv_layout(offset: u32, heads: u32) -> UnitLayout {
    let mut layout = kv_layout(offset, heads);
    layout.paged.push(ArenaClass {
        class: STATE,
        positions: 0,
        pages: vec![ArenaPage {
            bytes: STATE_BYTES,
            parts: vec![Part {
                offset: 0,
                per_page: 1,
                entry_bytes: STATE_BYTES,
                fields: vec![EntryField {
                    tensor: "state/0/conv/0".into(),
                    dtype: "uint8".into(),
                    element: 1,
                    offset: 0,
                    entry: vec![STATE_BYTES],
                    dims: vec!["byte".into()],
                    units: vec![0],
                    held: vec![vec![Held {
                        span: Indices::range(0, STATE_BYTES),
                        local: 0,
                    }]],
                    strides: vec![1],
                }],
                scaled: false,
                local: true,
            }],
        }],
        scales: Vec::new(),
    });
    layout
}

/// The byte of part `part`'s state block at `byte`.
pub(crate) fn state_byte(part: u32, byte: u64) -> u8 {
    (u64::from(part) * 53 + byte + 200) as u8
}

/// A lend whose lease passes with no further request of its scheduler ends at the pool's next
/// tick: its owner's slot row is given again.
#[test]
fn an_expired_lend_gives_its_slot_row_again_without_further_requests() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut engine = engine_head(&server.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let mut prefill = Scheduler::all(&opened, descriptors).remove(0);

    for owner in [OwnerId(1), OwnerId(2)] {
        assert!(matches!(
            prefill.ask(Request::Attach {
                owner,
                group: PREFILL,
            }),
            Completion::Attached { .. }
        ));
        assert_eq!(
            prefill.ask(Request::Lend {
                owner,
                lease: 50_000_000,
                after: Vec::new(),
            }),
            Completion::Done
        );
    }
    // Both slot rows are held by the lends.
    let attach = |owner| Request::Attach {
        owner: OwnerId(owner),
        group: PREFILL,
    };
    assert_eq!(
        prefill.ask(attach(3)),
        Completion::Shortage {
            owner: Some(OwnerId(3)),
            rollback_pages: Vec::new(),
        }
    );

    // Once the 50 ms leases expired in the pool's tick, the rows are free again.
    let deadline = Instant::now() + crate::PATIENCE;
    let mut owner = 4;
    loop {
        if let Completion::Attached { .. } = prefill.ask(attach(owner)) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the lends' slot rows were not given again"
        );
        std::thread::sleep(Duration::from_millis(5));
        owner += 1;
    }
}

#[test]
fn a_region_s_storage_is_mapped_in_standby_by_another_epoch_without_taking_its_writer() {
    let server = Running::with_children(None);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![0]).unwrap();
    let mut serving = rank(&server.socket, "prefill", 0, claim);
    let storage = memfd(&[1; 16]);
    let values_tensor = tensor(key(10), "values", 0, 0, Sharing::Private);
    publish(
        &mut serving,
        vec![values_tensor],
        &[(host(16), storage.as_fd())],
    )
    .unwrap();

    // A rank of the next epoch, of the same scope and a later launch, maps it in standby: no
    // writer passes on, so the serving rank is not shot down.
    daemon
        .claim(Claimant::Head, 1, vec![scope("prefill", 0)], Vec::new())
        .unwrap();
    let mut target = Client::connect(
        &server.socket,
        Role::Worker {
            scope: scope("prefill", 0),
            generation: 2,
            claim,
            epoch: 1,
        },
    )
    .unwrap();
    let (got, descriptors) = target
        .get(vec![key(10)], Mode::Standby, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty());
    assert_eq!(descriptors.len(), 1);
    let listing = target.list().unwrap();
    let writer = listing.tensors.iter().find(|tensor| tensor.key == key(10));
    assert_eq!(
        writer.and_then(|tensor| tensor.writer),
        Some(std::process::id() as i32)
    );
    assert!(serving.list().is_ok(), "the serving rank is connected");
}

/// The memfds of the host region's parts, of 16 bytes a unit, that the two
/// prefill ranks of the deployment take.
pub(crate) fn host_parts(socket: &Path, claim: Claim) -> Vec<OwnedFd> {
    (0..2)
        .map(|index| {
            let mut part = rank(socket, "prefill", index, claim);
            let (units, descriptor) = part.host_part("host".into(), index, 16, None).unwrap();
            assert_eq!(units, 4);
            descriptor
        })
        .collect()
}

/// A host region's parts are named by the ranks' index in their worker
/// groups: the prefill and the decode group's ranks of one index hold the
/// same share of every unit and share one part, so a deployment of two
/// groups fills each unit once, whatever the deployment numbers its ranks.
#[test]
fn the_ranks_of_one_index_in_two_groups_share_a_part_of_a_host_region() {
    let server = Running::with_children(None);
    let scopes = vec![
        scope("prefill", 0),
        scope("prefill", 1),
        scope("decode", 2),
        scope("decode", 3),
    ];
    let claim = head(&server.socket)
        .claim(Claimant::Head, 0, scopes, Vec::new())
        .unwrap();
    let mut engine = engine_head(&server.socket, 0, claim);
    engine.open_pool(layout(0)).unwrap();

    // The prefill group's two ranks take the region's two parts of 16 bytes.
    let parts = host_parts(&server.socket, claim);

    // The decode group's ranks, the deployment's ranks 2 and 3, are its
    // ranks 0 and 1: each takes the part of its index, and what one group
    // writes there the other reads.
    for (index, written) in parts.iter().enumerate() {
        let index = u32::try_from(index).unwrap();
        let mut decode = rank(&server.socket, "decode", 2 + index, claim);
        let (units, descriptor) = decode.host_part("host".into(), index, 16, None).unwrap();
        assert_eq!(units, 4);

        let written = std::fs::File::from(written.try_clone().unwrap());
        written.write_all_at(&[index as u8 + 1; 16], 16).unwrap();
        let mut read = [0; 16];
        std::fs::File::from(descriptor)
            .read_exact_at(&mut read, 16)
            .unwrap();
        assert_eq!(read, [index as u8 + 1; 16]);
    }

    // A third part would hold more of a unit than the region's unit size.
    let mut third = rank(&server.socket, "decode", 3, claim);
    assert_eq!(
        server_error(third.host_part("host".into(), 2, 16, None)),
        ErrorKind::Invalid
    );
}

/// A held host region keeps the numbering its parts were created with: an
/// epoch that states it at another size opens over it, and its scheduler
/// resizes it to the units it asks for within that numbering, as a device
/// region is resized.
#[test]
fn an_epoch_that_states_a_held_host_region_at_another_size_resizes_it() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0, 1]);
    let mut serving = engine_head(&server.socket, 0, claim);
    serving.open_pool(layout(0)).unwrap();

    // The next epoch's host tier is half the size: two units of the four.
    let mut smaller = layout(1);
    smaller.regions[HOST].units = 2;
    smaller.regions[HOST].limit = 2;
    let mut target = engine_head(&server.socket, 1, claim);
    let (opened, descriptors) = target.open_pool(smaller).unwrap();
    assert_eq!(opened.limits[HOST], 4);
    let host = opened.regions[HOST].0;

    let mut schedulers = Scheduler::all(&opened, descriptors);
    // The host region's units, of 16 bytes a part.
    let resize = |units: u64| Request::SetTarget {
        arena: u32::from(host),
        bytes: units * 16,
    };
    let resized = |units: u64| Completion::Resized { bytes: units * 16 };
    assert_eq!(schedulers[0].ask(resize(2)), resized(2));
    // A grow reaches the numbering and no further: the parts hold no more.
    assert_eq!(schedulers[0].ask(resize(8)), resized(4));
}

/// A host region whose ranks lie on several hosts holds on each host only
/// that host's parts: a session's `Open` admits nothing of it, and each part
/// is admitted, whole, as a rank of this host takes it. A part the host
/// cannot hold is refused with the bytes the host lacks for it.
#[test]
fn a_host_region_is_admitted_part_by_part_as_its_ranks_take_them() {
    for refused in [true, false] {
        // A server that leaves the host's whole storage to other processes
        // admits no new host storage.
        let server = Running::reserving(if refused { u64::MAX } else { 0 });
        let claim = head(&server.socket)
            .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
            .unwrap();
        let mut engine = engine_head(&server.socket, 0, claim);
        engine.open_pool(layout(0)).unwrap();

        let mut part = rank(&server.socket, "prefill", 0, claim);
        let taken = part.host_part("host".into(), 0, 16, None);
        if refused {
            // The region numbers 4 units of 16 bytes a part, and the host
            // can hold none of them.
            match taken {
                Err(::storage::Error::Server {
                    kind: ErrorKind::Resource,
                    message,
                }) => assert!(message.contains(", 64 bytes short"), "{message}"),
                other => panic!("expected a refusal of the part, got {other:?}"),
            }
        } else {
            let (units, _descriptor) = taken.unwrap();
            assert_eq!(units, 4);
        }
    }
}

/// A brand-new host region whose `Request::HostPart` admission fails is retired and purged when
/// its failed session closes, rather than lingering in `unnamed_host_regions` with orphaned
/// partial parts and unallocated promises.
#[test]
fn a_failed_host_part_admission_purges_uncommitted_region_on_session_close() {
    let server = Running::reserving(u64::MAX);
    let claim = head(&server.socket)
        .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
        .unwrap();

    {
        let mut engine = engine_head(&server.socket, 0, claim);
        engine.open_pool(layout(0)).unwrap();
        let mut part = rank(&server.socket, "prefill", 0, claim);
        let refused = part.host_part("host".into(), 0, 16, None);
        assert!(
            matches!(
                refused,
                Err(::storage::Error::Server {
                    kind: ErrorKind::Resource,
                    ..
                })
            ),
            "expected Resource refusal for host part under full reserve, got {refused:?}"
        );
        engine.close_pool().unwrap();
    }

    // Closing the failed session immediately purged `"host"` rather than parking it in
    // `unnamed_host_regions`.
    let mut operator = head(&server.socket);
    let usage = operator.usage(Vec::new()).unwrap();
    assert_eq!(usage.host.unnamed, 0);
    assert_eq!(usage.host.unallocated, 0);
}

/// The host storage a server reports counts what a host region no session names returns as it
/// retires: once the only session that named the region closes, a connection of the version that
/// states it is told the bytes the region's part promises, and one of an older version is told
/// none, which its version does not state.
#[test]
fn the_reported_host_storage_states_what_an_unnamed_host_region_returns() {
    use ::storage::protocol::{
        ClientMessage, Hello, Request as Query, Response as Answer, Role as Of, ServerMessage,
        UNNAMED_HOST_REGIONS, VERSIONS,
    };

    let server = Running::start();
    let claim = head(&server.socket)
        .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
        .unwrap();
    let mut engine = engine_head(&server.socket, 0, claim);
    engine.open_pool(layout(0)).unwrap();
    let mut part = rank(&server.socket, "prefill", 0, claim);
    let (units, _descriptor) = part.host_part("host".into(), 0, 16, None).unwrap();
    assert_eq!(units, 4);

    // The unnamed bytes an operator of the window `oldest..=newest` is told.
    let unnamed = |oldest: u32, newest: u32| {
        let stream = std::os::unix::net::UnixStream::connect(&server.socket).unwrap();
        let mut connection = service::Connection::new(stream).unwrap();
        let hello = Hello {
            oldest,
            newest: Some(newest),
            role: Of::Operator,
        };
        connection.send(&ClientMessage::Hello(hello)).unwrap();
        connection
            .recv::<ServerMessage>(crate::PATIENCE)
            .unwrap()
            .unwrap();
        let usage = ClientMessage::Request {
            id: 1,
            request: Query::Usage { gpus: Vec::new() },
        };
        connection.send(&usage).unwrap();
        match connection.recv::<ServerMessage>(crate::PATIENCE).unwrap() {
            Some(ServerMessage::Response {
                response: Answer::Usage(usage),
                ..
            }) => usage.host.unnamed,
            other => panic!("expected the host's usage, got {other:?}"),
        }
    };

    // While the session names the region, nothing of it returns.
    assert_eq!(unnamed(VERSIONS.oldest(), VERSIONS.newest()), 0);

    // The region's part promises its 4 units of 16 bytes.
    engine.close_pool().unwrap();
    assert_eq!(unnamed(VERSIONS.oldest(), VERSIONS.newest()), 64);
    assert_eq!(unnamed(VERSIONS.oldest(), UNNAMED_HOST_REGIONS - 1), 0);
}

#[test]
fn an_engine_s_session_closes_once_its_processes_are_out() {
    let server = Running::with_children(None);
    // An engine process opens the session of epoch 0, attaches an owner, closes its connection
    // once the server acted on its requests, and stays until its standard input ends.
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let open_layout = layout(0);
    let open = ::storage::protocol::encode(&open_layout).unwrap();
    let arguments = [
        "--socket".to_owned(),
        server.socket.display().to_string(),
        "--epoch".to_owned(),
        "0".to_owned(),
        "--claim".to_owned(),
        crate::server::hex(&claim.0),
        "--open".to_owned(),
        crate::server::hex(&open),
    ];
    let mut child = crate::server::start_client("engine", &arguments, |_| {});

    // The connection closed while the engine's process lives: its owner
    // stays attached.
    let attached = |socket: &Path| {
        let pool = listed(socket);
        let rows = pool
            .blocks
            .iter()
            .find(|count| count.region == "prefill rows 0");
        (pool.groups.len(), rows.map(|count| count.blocks))
    };
    assert_eq!(attached(&server.socket), (2, Some(1)));
    // Once it has exited, the session closes and the owner is detached.
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    let deadline = Instant::now() + crate::PATIENCE;
    while attached(&server.socket) != (0, None) {
        assert!(Instant::now() < deadline, "the session did not close");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn what_an_epoch_on_trial_commits_is_its_own_until_its_head_publishes_it() {
    let server = Running::with_children(None);
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    daemon.publish(vec![0]).unwrap();
    daemon
        .claim(Claimant::Head, 1, Vec::new(), Vec::new())
        .unwrap();

    // The serving epoch and the target on trial, of one layout.
    let mut serving = engine_head(&server.socket, 0, claim);
    let (opened, descriptors) = serving.open_pool(layout(0)).unwrap();
    let mut serving_schedulers = Scheduler::all(&opened, descriptors);
    let mut target = engine_head(&server.socket, 1, claim);
    let mut trial = layout(1);
    trial.trial = true;
    let (opened, descriptors) = target.open_pool(trial).unwrap();
    let mut target_schedulers = Scheduler::all(&opened, descriptors);

    let attach = Request::Attach {
        owner: OwnerId(1),
        group: PREFILL,
    };
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    let on_trial = &mut target_schedulers[0];
    on_trial.ask(attach.clone());
    assert!(on_trial.grow(1, PREFILL, 1, 64).is_some());
    assert_eq!(on_trial.ask(commit), Completion::Committed);

    // R8: the serving epoch does not see it until the update is committed.
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let prefill = &mut serving_schedulers[0];
    prefill.ask(attach);
    let none = Completion::Pinned {
        blocks: Vec::new(),
        host: 0,
    };
    assert_eq!(prefill.ask(pin.clone()), none);
    daemon.publish(vec![1]).unwrap();
    assert!(matches!(prefill.ask(pin), Completion::Pinned { blocks, .. } if blocks.len() == 1));
}

/// A segment of the KV region's memory space.
fn segment(epoch: u64, ordinal: u32) -> Segment {
    Segment { epoch, ordinal }
}

/// The layout of an engine epoch whose ranks created the first segment of the prefill arena's
/// memory, units 0 to 4, of which it asks for three.
fn segmented(epoch: u64) -> Open {
    let mut open = layout(epoch);
    open.regions[UNITS].units = 3;
    open.regions[UNITS].segments = vec![(segment(epoch, 0), 0, 4)];
    open
}

#[test]
fn a_region_grows_into_the_segments_its_ranks_created_and_releases_them_after_a_shrink() {
    grow_into_segments(&Running::with_children(None));
}

/// The scenario of the test above on `server`: grants and withdrawals of the
/// prefill arena's segments, some refused (a segment granted twice, one sharing a
/// unit with another, one withdrawn while its units are in the arena), by
/// the epoch's head, and the arena resized into and out of them by its scheduler. The trace's
/// test replays it (`super::trace`).
pub(crate) fn grow_into_segments(server: &Running) {
    let (_daemon, claim) = claimed(&server.socket, &[0]);
    let mut engine = engine_head(&server.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(segmented(0)).unwrap();
    assert_eq!(opened.regions[UNITS].1, 3);
    assert_eq!(opened.segments[UNITS], [(segment(0, 0), 0, 4)]);
    assert!(opened.segments[HOST].is_empty());
    let number = u32::from(opened.regions[UNITS].0);
    let units = arena("prefill", 0);
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];
    let resize = |units: u64| Request::SetTarget {
        arena: number,
        bytes: units * PART,
    };
    let resized = |units: u64| Completion::Resized {
        bytes: units * PART,
    };

    // The arena grows only into units whose segments exist: a grant of
    // the next segment lets it.
    assert_eq!(prefill.ask(resize(7)), resized(4));
    engine
        .grant(units.clone(), 4, &[(segment(0, 1), 4)])
        .unwrap();
    assert_eq!(prefill.ask(resize(7)), resized(7));

    // A segment is granted once, and none shares a unit with another.
    let again = engine.grant(units.clone(), 4, &[(segment(0, 1), 4)]);
    assert_eq!(server_error(again), ErrorKind::Invalid);
    let overlapping = engine.grant(units.clone(), 6, &[(segment(0, 2), 3)]);
    assert_eq!(server_error(overlapping), ErrorKind::Invalid);

    // Its units are in the arena: it is not withdrawn until a shrink has
    // taken them out; then the arena grows no more into them.
    let withdrawn = engine.withdraw(units.clone(), segment(0, 1));
    assert_eq!(server_error(withdrawn), ErrorKind::Invalid);
    assert_eq!(prefill.ask(resize(4)), resized(4));
    engine.withdraw(units.clone(), segment(0, 1)).unwrap();
    assert_eq!(prefill.ask(resize(7)), resized(4));

    // A run of segments is granted whole or refused whole: one whose second segment is in the
    // table already, or that names a segment twice, leaves the table and the free units as they
    // were, so the arena grows no further and the run's first segment is granted alone after.
    let in_table = engine.grant(units.clone(), 4, &[(segment(0, 5), 2), (segment(0, 0), 2)]);
    assert_eq!(server_error(in_table), ErrorKind::Invalid);
    let twice = engine.grant(units.clone(), 4, &[(segment(0, 5), 2), (segment(0, 5), 2)]);
    assert_eq!(server_error(twice), ErrorKind::Invalid);
    assert_eq!(prefill.ask(resize(7)), resized(4));
    engine
        .grant(units.clone(), 4, &[(segment(0, 5), 2)])
        .unwrap();
    assert_eq!(prefill.ask(resize(7)), resized(6));
    assert_eq!(prefill.ask(resize(4)), resized(4));
    engine.withdraw(units.clone(), segment(0, 5)).unwrap();

    // Sleep: the arena shrunk to nothing, its last segment withdrawn.
    assert_eq!(prefill.ask(resize(0)), resized(0));
    engine.withdraw(units.clone(), segment(0, 0)).unwrap();

    // Wake: the ranks create the segments again, the head grants them as one run, and the arena
    // grows.
    engine
        .grant(units, 0, &[(segment(0, 3), 4), (segment(0, 4), 4)])
        .unwrap();
    assert_eq!(prefill.ask(resize(7)), resized(7));
}

/// `worker`, a rank, creates the storage of each of `segments` on the GPU, a part of the KV cache
/// under the key of the byte beside it, as an engine's ranks create a segment before its head
/// grants it.
fn create_segments(worker: &mut Client, segments: &[(Segment, u8)]) {
    let bytes: Vec<std::fs::File> = segments
        .iter()
        .map(|(_, byte)| memfd(&[*byte; 4]))
        .collect();
    let tensors = segments
        .iter()
        .enumerate()
        .map(|(index, (segment, byte))| {
            let name = format!("values#{}/{}", segment.epoch, segment.ordinal);
            tensor(key(*byte), &name, index as u32, 0, Sharing::Private)
        })
        .collect();
    let storages: Vec<_> = segments
        .iter()
        .zip(&bytes)
        .map(|((segment, _), file)| (device(10, Some(*segment)), file.as_fd()))
        .collect();
    publish(worker, tensors, &storages).unwrap();
}

/// The layout every epoch of the test below opens: the prefill arena's memory space is one
/// layout's, whatever the epoch, and the session asks for none of its units, whose memory the
/// ranks create once it is open.
fn shared_layout(epoch: u64) -> Open {
    let mut open = layout(0);
    open.epoch = epoch;
    open.regions[UNITS].units = 0;
    open
}

/// A memory space's table holds only the segments whose storage an epoch retains. A target whose
/// update was rolled back ends without withdrawing what it granted (its drain could not, or its
/// engine was lost), and the claim that retires it ends its storage: its segments leave the
/// table with it, so the next target of the layout opens the region with none of them and grants
/// its own from the first unit. A retired epoch's segment that a successor maps stays, the
/// successor's.
#[test]
fn a_retired_epoch_s_segments_leave_the_table_unless_a_successor_maps_them() {
    let server = with_stand_in();
    let ranks = vec![scope("text", 0)];
    let mut daemon = head(&server.socket);
    daemon
        .claim(Claimant::Head, 1, ranks.clone(), Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let units = arena("prefill", 0);

    // The target, epoch 2, creates two segments, grants them and ends: its session closes with
    // both still in the table, and the rollback's claim retires it.
    let claim = daemon
        .claim(Claimant::Head, 2, ranks.clone(), Vec::new())
        .unwrap();
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    create_segments(&mut rank, &[(segment(2, 0), 20), (segment(2, 1), 21)]);
    let mut target = engine_head(&server.socket, 2, claim);
    let (opened, _) = target.open_pool(shared_layout(2)).unwrap();
    assert!(opened.segments[UNITS].is_empty());
    target
        .grant(units.clone(), 0, &[(segment(2, 0), 4), (segment(2, 1), 4)])
        .unwrap();
    target.close_pool().unwrap();
    rank.close().unwrap();
    daemon
        .claim(Claimant::Head, 1, ranks.clone(), vec![2])
        .unwrap();

    // The next target of the layout, epoch 3, finds none of them, and its own segment takes
    // their units.
    let claim = daemon
        .claim(Claimant::Head, 3, ranks.clone(), Vec::new())
        .unwrap();
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 3, claim);
    create_segments(&mut rank, &[(segment(3, 0), 30)]);
    let mut target = engine_head(&server.socket, 3, claim);
    let (opened, _) = target.open_pool(shared_layout(3)).unwrap();
    assert!(opened.segments[UNITS].is_empty(), "{:?}", opened.segments);
    target
        .grant(units.clone(), 0, &[(segment(3, 0), 4)])
        .unwrap();

    // Epoch 3 is committed; its successor, epoch 4, maps its segment, which outlives epoch 3's
    // retirement in the table.
    daemon.publish(vec![3]).unwrap();
    let claim = daemon
        .claim(Claimant::Head, 4, ranks.clone(), Vec::new())
        .unwrap();
    let mut successor = epoch_worker(&server.socket, scope("text", 0), 4, claim);
    successor
        .get(vec![key(30)], Mode::Standby, Vec::new())
        .unwrap();
    target.close_pool().unwrap();
    rank.close().unwrap();
    let claim = daemon.claim(Claimant::Head, 4, ranks, vec![3]).unwrap();
    let mut next = engine_head(&server.socket, 4, claim);
    let (opened, _) = next.open_pool(shared_layout(4)).unwrap();
    assert_eq!(opened.segments[UNITS], [(segment(3, 0), 0, 4)]);
}

/// An update abandoned after its grants, as an epoch of a layout whose predecessor serves beside
/// it goes through one: the predecessor gives back its last segment, the target creates that
/// segment again under the predecessor's name and grants it, and the target's update is
/// abandoned before it serves. The claim that returns the deployment to the predecessor retires
/// the target, which ends the segment's storage: the entry the target granted leaves the table
/// with it although the predecessor's name is on it, and the predecessor grows into its units
/// again. With `handed`, the Storage Server hands itself over to a successor between the
/// abandoned update and the claim, and the successor knows who granted the entry.
fn an_abandoned_update_s_grants_leave_the_table(handed: bool) {
    let mut server = with_stand_in();
    let ranks = vec![scope("text", 0)];
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, ranks.clone(), Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let units = arena("prefill", 0);

    // The predecessor, epoch 1, serves two segments.
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    create_segments(&mut rank, &[(segment(1, 0), 10), (segment(1, 1), 11)]);
    let mut predecessor = engine_head(&server.socket, 1, claim);
    predecessor.open_pool(shared_layout(1)).unwrap();
    predecessor
        .grant(units.clone(), 0, &[(segment(1, 0), 4)])
        .unwrap();
    predecessor
        .grant(units.clone(), 4, &[(segment(1, 1), 4)])
        .unwrap();

    // The target, epoch 2, starts beside it: the predecessor gives back its last segment, and
    // the target creates it again under the predecessor's name and grants it.
    let target_claim = daemon
        .claim(Claimant::Head, 2, ranks.clone(), Vec::new())
        .unwrap();
    predecessor.withdraw(units.clone(), segment(1, 1)).unwrap();
    rank.release(vec![key(11)]).unwrap();
    let mut target_rank = epoch_worker(&server.socket, scope("text", 0), 2, target_claim);
    create_segments(&mut target_rank, &[(segment(1, 1), 21)]);
    let mut target = engine_head(&server.socket, 2, target_claim);
    let (opened, _) = target.open_pool(shared_layout(2)).unwrap();
    assert_eq!(opened.segments[UNITS], [(segment(1, 0), 0, 4)]);
    target
        .grant(units.clone(), 4, &[(segment(1, 1), 4)])
        .unwrap();

    // The target's update is abandoned mid-prepare: its session closes with the entry still in
    // the table, and the deployment returns to the predecessor, which retires the target.
    target.close_pool().unwrap();
    target_rank.close().unwrap();
    if handed {
        server.hand_over(Some(stand_in_program()));
    }
    daemon
        .claim(Claimant::Head, 1, ranks.clone(), vec![2])
        .unwrap();

    // The predecessor grows again: its rank creates the segment it gave back, and its head
    // grants it at the units it held.
    create_segments(&mut rank, &[(segment(1, 1), 12)]);
    predecessor
        .grant(units.clone(), 4, &[(segment(1, 1), 4)])
        .unwrap();
}

#[test]
fn an_abandoned_update_s_grants_leave_the_table_and_the_predecessor_grows_again() {
    an_abandoned_update_s_grants_leave_the_table(false);
}

#[test]
fn an_abandoned_update_s_grants_leave_the_table_across_a_server_handover() {
    an_abandoned_update_s_grants_leave_the_table(true);
}

/// The tables a deployment's sessions open with as its epochs change, with the Storage Server
/// handing itself over to a successor before each change when `handed`: the successor counts who
/// holds each segment's storage afresh from the ledger it takes over, where the server that goes
/// on keeps it as the ledger changes. Each stage's table is what the holders decided.
fn tables_through_changes(handed: bool) -> Vec<Vec<(Segment, u32, u32)>> {
    let mut server = with_stand_in();
    let pass_on = |server: &mut Running| {
        if handed {
            server.hand_over(Some(stand_in_program()));
        }
    };
    let ranks = vec![scope("text", 0)];
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, ranks.clone(), Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let units = arena("prefill", 0);
    let mut tables = Vec::new();

    // Epoch 1 serves three segments of two units, granted as one run.
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    create_segments(
        &mut rank,
        &[
            (segment(1, 0), 10),
            (segment(1, 1), 11),
            (segment(1, 2), 12),
        ],
    );
    let mut serving = engine_head(&server.socket, 1, claim);
    serving.open_pool(shared_layout(1)).unwrap();
    let run = [(segment(1, 0), 2), (segment(1, 1), 2), (segment(1, 2), 2)];
    serving.grant(units.clone(), 0, &run).unwrap();

    // Its target, epoch 2, maps the storage of the table's first two segments, the prefix a
    // successor imports, and allocates a segment of its own that it has not put yet.
    pass_on(&mut server);
    let target_claim = daemon
        .claim(Claimant::Head, 2, ranks.clone(), Vec::new())
        .unwrap();
    let mut target_rank = epoch_worker(&server.socket, scope("text", 0), 2, target_claim);
    target_rank
        .get(vec![key(10), key(11)], Mode::Standby, Vec::new())
        .unwrap();
    let own = device(10, Some(segment(2, 0)));
    target_rank
        .allocate(own.location, own.bytes, own.segment)
        .unwrap();
    let mut target = engine_head(&server.socket, 2, target_claim);
    let (opened, _) = target.open_pool(shared_layout(2)).unwrap();
    tables.push(opened.segments[UNITS].clone());

    // Epoch 1's engine and ranks end, and the commit retires it: the last segment, whose storage
    // only epoch 1 held, leaves the table, and the two epoch 2 maps stay.
    pass_on(&mut server);
    serving.close_pool().unwrap();
    rank.close().unwrap();
    pass_on(&mut server);
    daemon
        .claim(Claimant::Head, 2, ranks.clone(), vec![1])
        .unwrap();
    // The table each later session of epoch 2 opens with: its head closes its session and opens
    // the next.
    let reopened = |target: &mut Client| {
        target.close_pool().unwrap();
        let (opened, _) = target.open_pool(shared_layout(2)).unwrap();
        opened.segments[UNITS].clone()
    };
    tables.push(reopened(&mut target));

    // Epoch 2's head grants its own segment over the units epoch 1's last segment left.
    pass_on(&mut server);
    target.grant(units, 4, &[(segment(2, 0), 2)]).unwrap();
    tables.push(reopened(&mut target));
    tables
}

/// Who holds each segment's storage, as the server keeps it while storages are created, mapped
/// by a successor, allocated and not put, and retired with their epoch, decides the pool's tables
/// as a count afresh from the ledger does: the tables match, stage by stage, those of the same
/// changes with a handover of the Storage Server before each.
#[test]
fn a_pool_s_holders_kept_as_storages_change_decide_its_tables_as_a_count_afresh() {
    let kept = tables_through_changes(false);
    assert_eq!(
        kept,
        [
            vec![
                (segment(1, 0), 0, 2),
                (segment(1, 1), 2, 2),
                (segment(1, 2), 4, 2),
            ],
            vec![(segment(1, 0), 0, 2), (segment(1, 1), 2, 2)],
            vec![
                (segment(1, 0), 0, 2),
                (segment(1, 1), 2, 2),
                (segment(2, 0), 4, 2),
            ],
        ]
    );
    assert_eq!(kept, tables_through_changes(true));
}

/// A session opened without a host tier can attach a temporary switch host region via
/// `Request::AttachHost`, materialize its memfd via `Request::HostPart`, share the region with a
/// second same-layout session, and release the memfd immediately when the last session detaches.
///
/// The heads speak a version before host region reservations, whose attachment states the
/// units its stores need ([`engine_head_before_reservations`]).
#[test]
fn attach_host_part_and_detach_releases_switch_host_memory() {
    let mut server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[1, 2]);
    let mut head1 = engine_head_before_reservations(&server.socket, 1, claim);
    let mut head2 = engine_head_before_reservations(&server.socket, 2, claim);
    let mut worker1 = Client::connect(
        &server.socket,
        Role::Worker {
            scope: ::storage::protocol::Scope {
                deployment: "model".to_owned(),
                group: "text".to_owned(),
                rank: 0,
            },
            generation: 1,
            claim,
            epoch: 1,
        },
    )
    .unwrap();

    // Open both sessions with no steady-state host tier (`host_tier = false`).
    let strip_host = |epoch: u64| {
        let mut l = layout(epoch);
        l.regions.remove(HOST);
        for class in &mut l.classes {
            class.host = None;
        }
        for group in &mut l.groups {
            for regs in &mut group.regions {
                for r in regs {
                    if usize::from(*r) > HOST {
                        *r -= 1;
                    }
                }
            }
            group.parts.clear();
        }
        l
    };
    let _ = head1.open_pool(strip_host(1)).unwrap();
    let _ = head2.open_pool(strip_host(2)).unwrap();

    let switch_name = "host kv switch 0".to_owned();
    let attachment = ::storage::runtime::HostAttachment {
        region: Region {
            name: switch_name.clone(),
            tier: Medium::Host,
            space: switch_name.clone(),
            unit_bytes: 4096,
            part_bytes: 4096,
            reserved: 0,
            units: 4,
            limit: 12,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: vec![(GroupId(0), vec![(0, vec![("node-0".to_owned(), 0)])])],
    };

    // Attach to session 1, materialize host part via `Request::HostPart`.
    let (reg1, units1) = head1.attach_host(attachment.clone()).unwrap();
    assert_eq!(units1, 4);
    // `Request::Segments` reports the live host unit count before session 2 calls `attach_host`.
    let (host_segs, host_units, _) = head2.region_state(switch_name.clone()).unwrap();
    assert!(host_segs.is_empty());
    assert_eq!(host_units, Some(4));
    let (part_units, _fd) = worker1
        .host_part(switch_name.clone(), 0, 4096, None)
        .unwrap();
    assert_eq!(part_units, 12);

    // The successor must include the first head's reservation when
    // the second head subsequently requests its own four units.
    server.hand_over(Some(stand_in_program()));
    let (reg2, units2) = head2.attach_host(attachment.clone()).unwrap();
    assert_eq!((reg2, units2), (reg1, 8));
    assert_eq!(head2.region_state(switch_name.clone()).unwrap().1, Some(8));
    assert_eq!(head1.attach_host(attachment.clone()).unwrap(), (reg1, 8));

    // Detaching session 1 keeps the region alive while session 2 still names it.
    assert!(!head1.detach_host(switch_name.clone()).unwrap());
    let mut enlarged = attachment.clone();
    enlarged.region.units = 9;
    assert_eq!(head2.attach_host(enlarged).unwrap(), (reg1, 9));
    assert_eq!(head2.region_state(switch_name.clone()).unwrap().1, Some(9));

    // A request past the region's address range (12 units) is refused with the units it lacks
    // instead of being granted in part, so the engine never stores past what it holds.
    let mut beyond = attachment;
    beyond.region.units = 13;
    let refusal = head2.attach_host(beyond).unwrap_err().to_string();
    assert!(
        refusal.contains("grants 12 of the 13 units")
            && refusal.contains("lacks 1 units (4096 bytes)"),
        "a short grant must be refused with the exact units it lacks: {refusal}"
    );

    // Detaching session 2 retires the region immediately and frees its host part.
    assert!(head2.detach_host(switch_name.clone()).unwrap());
    assert!(matches!(
        head2.region_state(switch_name.clone()),
        Err(_) | Ok((_, None, _))
    ));
    assert_eq!(
        server_error(worker1.host_part(switch_name, 0, 4096, None)),
        ErrorKind::Invalid
    );
}

/// A switch-time host region's parts span its whole address range but promise only its active
/// prefix of host memory: a range larger than the host's memory is attached and its part created,
/// and a growth of the prefix past what the host admits is refused with the bytes it lacks.
///
/// The heads speak a version before host region reservations, whose attachment states the
/// units its stores need ([`engine_head_before_reservations`]).
#[test]
fn switch_host_region_parts_promise_their_active_prefix_not_their_range() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[1]);
    let mut head = engine_head_before_reservations(&server.socket, 1, claim);
    let mut worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: ::storage::protocol::Scope {
                deployment: "model".to_owned(),
                group: "text".to_owned(),
                rank: 0,
            },
            generation: 1,
            claim,
            epoch: 1,
        },
    )
    .unwrap();
    let mut open = layout(1);
    open.regions.remove(HOST);
    for class in &mut open.classes {
        class.host = None;
    }
    for group in &mut open.groups {
        for regs in &mut group.regions {
            for r in regs {
                if usize::from(*r) > HOST {
                    *r -= 1;
                }
            }
        }
        group.parts.clear();
    }
    let _ = head.open_pool(open).unwrap();

    // An address range twice the host's available memory, at a MiB a unit.
    const PART: u64 = 1 << 20;
    let available = std::fs::read_to_string("/proc/meminfo")
        .unwrap()
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| {
            rest.trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<u64>()
                .ok()
        })
        .unwrap()
        * 1024;
    let limit = u32::try_from(2 * available / PART).unwrap();
    let name = "host kv switch range".to_owned();
    let attach = |units: u32| ::storage::runtime::HostAttachment {
        region: Region {
            name: name.clone(),
            tier: Medium::Host,
            space: name.clone(),
            unit_bytes: PART,
            part_bytes: PART,
            reserved: 0,
            units,
            limit,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: vec![(GroupId(0), vec![(0, vec![("node-0".to_owned(), 0)])])],
    };

    let (_, units, granted_limit) = head.attach_host_with_limit(attach(4)).unwrap();
    assert_eq!((units, granted_limit), (4, limit));
    let (part_units, _fd) = worker.host_part(name.clone(), 0, PART, None).unwrap();
    assert_eq!(
        part_units, limit,
        "the part spans the region's whole address range"
    );

    let refusal = head
        .attach_host_with_limit(attach(limit))
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("bytes short"),
        "a growth past the host's memory must be refused with the bytes it lacks: {refusal}"
    );
    assert!(head.detach_host(name).unwrap());
}

/// A head of the version with reservations attaches a switch host region growing nothing, and
/// the units its reclaim's stores take are the ones it reserves: a reservation grows the region by
/// exactly the units the unreserved free units lack, one past the head's limit reserves nothing
/// and states the units it lacks, and an ended reservation's units serve the next one without
/// growth. A growth this host's memory cannot admit is refused whole with the units and bytes it
/// lacks, growing and reserving nothing: a region of sixteen TiB a unit takes more memory with
/// its first unit than any host holds, whatever it has available.
#[test]
fn a_reservation_grows_a_switch_host_region_by_the_units_it_lacks() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[1]);
    let mut head = engine_head(&server.socket, 1, claim);
    assert_eq!(head.version(), ::storage::protocol::VERSIONS.newest());
    assert!(head.version() >= ::storage::protocol::HOST_RESERVATIONS);
    let mut worker = Client::connect(
        &server.socket,
        Role::Worker {
            scope: ::storage::protocol::Scope {
                deployment: "model".to_owned(),
                group: "text".to_owned(),
                rank: 0,
            },
            generation: 1,
            claim,
            epoch: 1,
        },
    )
    .unwrap();
    let mut open = layout(1);
    open.regions.remove(HOST);
    for class in &mut open.classes {
        class.host = None;
    }
    for group in &mut open.groups {
        for regs in &mut group.regions {
            for r in regs {
                if usize::from(*r) > HOST {
                    *r -= 1;
                }
            }
        }
        group.parts.clear();
    }
    let _ = head.open_pool(open).unwrap();

    let attach = |name: &str, part: u64, limit: u32| ::storage::runtime::HostAttachment {
        region: Region {
            name: name.to_owned(),
            tier: Medium::Host,
            space: name.to_owned(),
            unit_bytes: part,
            part_bytes: part,
            reserved: 0,
            units: 4,
            limit,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: vec![(GroupId(0), vec![(0, vec![("node-0".to_owned(), 0)])])],
    };

    // A region of a KiB a unit, whose growths any host admits.
    const SMALL: u64 = 1 << 10;
    let name = "host kv switch reservations".to_owned();
    let (_, units, granted_limit) = head
        .attach_host_with_limit(attach(&name, SMALL, 8))
        .unwrap();
    assert_eq!(
        (units, granted_limit),
        (0, 8),
        "a head's attachment grows nothing"
    );
    let (_, _small_fd) = worker.host_part(name.clone(), 0, SMALL, None).unwrap();

    let (first, active) = head.reserve_host(name.clone(), 3, 8).unwrap().unwrap();
    assert_eq!(active, 3, "the region grows by the three units it lacks");
    let (second, active) = head.reserve_host(name.clone(), 2, 8).unwrap().unwrap();
    assert_ne!(first, second);
    assert_eq!(
        active, 5,
        "the second reservation grows it by its two units alone"
    );
    assert_eq!(
        head.reserve_host(name.clone(), 4, 6).unwrap(),
        Err(3),
        "a limit of six active units leaves one of the four units to grow by"
    );
    head.end_reservation(first).unwrap();
    let (_, active) = head.reserve_host(name.clone(), 3, 5).unwrap().unwrap();
    assert_eq!(
        active, 5,
        "the ended reservation's units serve the next without growth"
    );
    assert!(head.detach_host(name).unwrap());

    // A region of sixteen TiB a unit: its part is created while it promises no unit, and the
    // growth by one unit is more memory than the host admits.
    const HUGE: u64 = 1 << 44;
    let huge = "host kv switch beyond memory".to_owned();
    let _ = head.attach_host_with_limit(attach(&huge, HUGE, 2)).unwrap();
    let (_, _huge_fd) = worker.host_part(huge.clone(), 0, HUGE, None).unwrap();
    assert_eq!(
        head.reserve_host(huge.clone(), 1, 2).unwrap(),
        Err(1),
        "a growth the host's memory cannot admit reserves nothing and lacks its one unit"
    );
    let (_, units, _) = head.attach_host_with_limit(attach(&huge, HUGE, 2)).unwrap();
    assert_eq!(units, 0, "the refused growth left the region as it was");
    assert!(head.detach_host(huge).unwrap());
}

/// Reopening a retired host region (via `Request::AttachHost` or `Request::Open`) with a smaller
/// caller `limit` MUST preserve the `BufferPool`'s authoritative `span.1` in `Response::HostAttached`,
/// `Opened::limits`, and `Request::HostPart` so sibling growth never allocates host units past the
/// backing memfd length. On a cross-node peer host-only session (`parts.is_empty()`), `AttachHost`
/// also honors the larger of local `pool_limit` and the remote head's `attach.region.limit`.
///
/// The heads speak a version before host region reservations, whose attachment states the
/// units its stores need ([`engine_head_before_reservations`]).
#[test]
fn reopened_host_region_after_retire_preserves_pool_limit_across_smaller_reattach_and_peer() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[1, 2, 3, 4]);
    let mut head1 = engine_head_before_reservations(&server.socket, 1, claim);
    let mut head2 = engine_head_before_reservations(&server.socket, 2, claim);
    let mut worker1 = Client::connect(
        &server.socket,
        Role::Worker {
            scope: ::storage::protocol::Scope {
                deployment: "model".to_owned(),
                group: "text".to_owned(),
                rank: 0,
            },
            generation: 1,
            claim,
            epoch: 1,
        },
    )
    .unwrap();

    let strip_host = |epoch: u64| {
        let mut l = layout(epoch);
        l.regions.remove(HOST);
        for class in &mut l.classes {
            class.host = None;
        }
        for group in &mut l.groups {
            for regs in &mut group.regions {
                for r in regs {
                    if usize::from(*r) > HOST {
                        *r -= 1;
                    }
                }
            }
            group.parts.clear();
        }
        l
    };
    let _ = head1.open_pool(strip_host(1)).unwrap();
    let _ = head2.open_pool(strip_host(2)).unwrap();

    let switch_name = "host kv switch reopen".to_owned();
    let make_attach =
        |name: &str, units: u32, limit: u32, with_parts: bool| ::storage::runtime::HostAttachment {
            region: Region {
                name: name.to_owned(),
                tier: Medium::Host,
                space: name.to_owned(),
                unit_bytes: 4096,
                part_bytes: 4096,
                reserved: 0,
                units,
                limit,
                segments: Vec::new(),
                memory: String::new(),
            },
            bindings: vec![(0, 1)],
            parts: if with_parts {
                vec![(GroupId(0), vec![(0, vec![("node-0".to_owned(), 0)])])]
            } else {
                Vec::new()
            },
        };

    // 1. First switch attaches with limit=8, units=4, then detaches so the region retires and its
    //    memfd is released while `BufferPool` retains `regions[reg].span.1 == 8`.
    let (reg1, units1, limit1) = head1
        .attach_host_with_limit(make_attach(&switch_name, 4, 8, true))
        .unwrap();
    assert_eq!((units1, limit1), (4, 8));
    let (part_units1, _fd1) = worker1
        .host_part(switch_name.clone(), 0, 4096, None)
        .unwrap();
    assert_eq!(part_units1, 8);
    assert!(head1.detach_host(switch_name.clone()).unwrap());
    assert_eq!(
        server_error(worker1.host_part(switch_name.clone(), 0, 4096, None)),
        ErrorKind::Invalid
    );

    // 2. Next switch reopens the SAME canonical region with a smaller caller `limit = 4, units = 2`.
    //    Storage Server MUST return `BufferPool`'s authoritative limit `8` and size `HostPart` to
    //    `8` units so sibling session 2's six units, which grow the region to `units = 8`, never
    //    overflow the memfd.
    let (reg_reopen, units_reopen, limit_reopen) = head1
        .attach_host_with_limit(make_attach(&switch_name, 2, 4, true))
        .unwrap();
    assert_eq!((reg_reopen, units_reopen, limit_reopen), (reg1, 2, 8));

    let (reg_sib, units_sib, limit_sib) = head2
        .attach_host_with_limit(make_attach(&switch_name, 6, 12, true))
        .unwrap();
    assert_eq!((reg_sib, units_sib, limit_sib), (reg1, 8, 8));

    let (part_units_reopen, _fd_reopen) = worker1
        .host_part(switch_name.clone(), 0, 4096, None)
        .unwrap();
    assert_eq!(
        part_units_reopen, 8,
        "reopened host part MUST cover BufferPool's authoritative 8-unit ceiling, not caller's 4"
    );
    assert!(!head1.detach_host(switch_name.clone()).unwrap());
    assert!(head2.detach_host(switch_name).unwrap());

    // 3. Peer host-only session (`groups = []`, `parts = []`): before any memfd is materialized, a
    //    subsequent `AttachHost` carrying a remote head's larger authoritative limit (`8 > 4`)
    //    must raise the stored host limit to `8`.
    let mut peer_head = engine_head_before_reservations(&server.socket, 3, claim);
    let mut peer_open = strip_host(3);
    peer_open.regions.clear();
    peer_open.groups.clear();
    peer_open.schedulers.clear();
    let _ = peer_head.open_pool(peer_open).unwrap();
    let peer_name = "host kv switch peer".to_owned();
    let (peer_reg, peer_u1, peer_l1) = peer_head
        .attach_host_with_limit(make_attach(&peer_name, 2, 4, false))
        .unwrap();
    assert_eq!((peer_u1, peer_l1), (2, 4));
    let (peer_reg2, _peer_u2, peer_l2) = peer_head
        .attach_host_with_limit(make_attach(&peer_name, 4, 8, false))
        .unwrap();
    assert_eq!((peer_reg2, peer_l2), (peer_reg, 8));
    let (peer_part_units, _peer_fd) = worker1.host_part(peer_name.clone(), 0, 4096, None).unwrap();
    assert_eq!(peer_part_units, 8);
    assert!(peer_head.detach_host(peer_name).unwrap());
    peer_head.close_pool().unwrap();

    // 4. Steady-state `Request::Open` reopening a retired host region with a smaller caller
    //    `limit` must likewise honor `Opened::limits` when sizing `HostPart`.
    let steady_name = "host steady reopen".to_owned();
    let steady_attach = ::storage::runtime::HostAttachment {
        region: Region {
            name: steady_name.clone(),
            tier: Medium::Host,
            space: steady_name.clone(),
            unit_bytes: 32,
            part_bytes: 16,
            reserved: 0,
            units: 4,
            limit: 8,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: vec![(GroupId(0), vec![(0, vec![("node-0".to_owned(), 0)])])],
    };
    let (_, _, steady_limit) = head1.attach_host_with_limit(steady_attach).unwrap();
    assert_eq!(steady_limit, 8);
    assert_eq!(
        worker1
            .host_part(steady_name.clone(), 0, 16, None)
            .unwrap()
            .0,
        8
    );
    assert!(head1.detach_host(steady_name.clone()).unwrap());
    assert_eq!(
        server_error(worker1.host_part(steady_name.clone(), 0, 16, None)),
        ErrorKind::Invalid
    );

    let mut open_smaller = layout(4);
    open_smaller.regions[HOST] = Region {
        name: steady_name.clone(),
        tier: Medium::Host,
        space: steady_name.clone(),
        unit_bytes: 32,
        part_bytes: 16,
        reserved: 0,
        units: 4,
        limit: 4,
        segments: Vec::new(),
        memory: String::new(),
    };
    let mut head4 = engine_head_before_reservations(&server.socket, 4, claim);
    let (opened4, _) = head4.open_pool(open_smaller).unwrap();
    assert_eq!(opened4.limits[HOST], 8);
    assert_eq!(
        worker1.host_part(steady_name, 0, 16, None).unwrap().0,
        8,
        "reopened steady-state host part via Open MUST match Opened::limits (8), not caller's 4"
    );
    head4.close_pool().unwrap();
}

/// Protocol v53 `Request::Segments`: an open engine head reads the authoritative segment table
/// for a shared device region even after another epoch withdraws or grants segments.
#[test]
fn head_reads_authoritative_region_segments_across_concurrent_epoch_changes() {
    let server = Running::with_children(None);
    let mut daemon = head(&server.socket);
    let ranks = vec![scope("text", 0)];
    let claim1 = daemon
        .claim(Claimant::Head, 1, ranks.clone(), Vec::new())
        .unwrap();
    let claim2 = daemon.claim(Claimant::Head, 2, ranks, Vec::new()).unwrap();
    let units = arena("prefill", 0);

    let mut head1 = engine_head(&server.socket, 1, claim1);
    let (opened1, _) = head1.open_pool(shared_layout(1)).unwrap();
    assert!(opened1.segments[UNITS].is_empty());
    head1
        .grant(units.clone(), 0, &[(segment(1, 0), 4), (segment(1, 1), 4)])
        .unwrap();

    // Epoch 2 opens when both segments are present, then Epoch 1 withdraws segment 1/1.
    let mut head2 = engine_head(&server.socket, 2, claim2);
    let (opened2, _) = head2.open_pool(shared_layout(2)).unwrap();
    assert_eq!(
        opened2.segments[UNITS],
        [(segment(1, 0), 0, 4), (segment(1, 1), 4, 4)]
    );
    head1.withdraw(units.clone(), segment(1, 1)).unwrap();

    // Epoch 2 queries the live table via `Request::Segments` and sees only `1/0`, plus
    // Protocol v54 `peer_mapped_units == Some(4)` (Epoch 1 withdrew `1/1`) and `sessions == 2`.
    let (segs, peer_mapped, sessions) = head2.region_state(units.clone()).unwrap();
    assert_eq!(segs, [(segment(1, 0), 0, 4)]);
    assert_eq!(peer_mapped, Some(4));
    assert_eq!(sessions, Some(2));

    // Epoch 2 re-grants `1/1` contiguously at unit 4, and both heads observe both segments.
    // Epoch 1 still maps only 4 units while Epoch 2 maps 8, so Epoch 2's peer cap stays 4.
    head2
        .grant(units.clone(), 4, &[(segment(1, 1), 4)])
        .unwrap();
    assert_eq!(
        head1.segments(units.clone()).unwrap(),
        [(segment(1, 0), 0, 4), (segment(1, 1), 4, 4)]
    );
    assert_eq!(head2.region_state(units.clone()).unwrap().1, Some(4));

    // Unknown region is refused as invalid.
    assert_eq!(
        server_error(head2.segments("missing region".into())),
        ErrorKind::Invalid
    );

    // Once Epoch 1 closes its session, Epoch 2 observes `peer_mapped == None` and `sessions == 1`.
    head1.close_pool().unwrap();
    let (_, peer_after, sessions_after) = head2.region_state(units).unwrap();
    assert_eq!(peer_after, None);
    assert_eq!(sessions_after, Some(1));
}

/// Layouts and bytes for a transferred-lend import across epochs and block sizes:
/// `HEADS` heads of `HEAD_BYTES` bytes, `block_tokens` tokens per block, keys then values.
fn block_kv_layout(block_tokens: u32, offset: u32, heads: u32) -> (u64, UnitLayout) {
    let entry_bytes = u64::from(heads * HEAD_BYTES);
    let plane_bytes = u64::from(block_tokens) * entry_bytes;
    let page_bytes = 2 * plane_bytes;
    let plane = |name: &str, at: u64| Part {
        offset: at,
        per_page: u64::from(block_tokens),
        entry_bytes,
        fields: vec![EntryField {
            tensor: format!("kv/0/{name}/0"),
            dtype: "uint8".into(),
            element: 1,
            offset: 0,
            entry: vec![u64::from(HEADS), u64::from(HEAD_BYTES)],
            dims: vec!["head".into(), "byte".into()],
            units: vec![1, 0],
            held: vec![
                vec![Held {
                    span: Indices::range(u64::from(offset), u64::from(heads)),
                    local: 0,
                }],
                vec![Held {
                    span: Indices::range(0, u64::from(HEAD_BYTES)),
                    local: 0,
                }],
            ],
            strides: vec![u64::from(HEAD_BYTES), 1],
        }],
        scaled: false,
        local: false,
    };
    let layout = UnitLayout {
        paged: vec![ArenaClass {
            class: KV,
            positions: u64::from(block_tokens),
            pages: vec![ArenaPage {
                bytes: page_bytes,
                parts: vec![plane("keys", 0), plane("values", plane_bytes)],
            }],
            scales: Vec::new(),
        }],
    };
    (page_bytes, layout)
}

/// Deterministic byte for a request's global `token`, `plane` (0 = keys, 1 = values), `head`, and
/// `byte` within the head: distinct across tokens, planes, heads and bytes so any mispairing or
/// wrong offset fails bitwise comparison.
fn token_kv_byte(token: u32, plane: u32, head: u32, byte: u32) -> u8 {
    (token
        .wrapping_mul(41)
        .wrapping_add(plane.wrapping_mul(19))
        .wrapping_add(head.wrapping_mul(7))
        .wrapping_add(byte)
        .wrapping_add(3)) as u8
}

/// Encodes `block_tokens` tokens starting at `first_token` for a rank holding `heads` heads from
/// `offset` in the layout of [`block_kv_layout`].
fn encode_kv_block(first_token: u32, block_tokens: u32, (offset, heads): (u32, u32)) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in 0..2 {
        for local_token in 0..block_tokens {
            let token = first_token + local_token;
            for head in offset..offset + heads {
                for byte in 0..HEAD_BYTES {
                    out.push(token_kv_byte(token, plane, head, byte));
                }
            }
        }
    }
    out
}

/// Runs one import of `total_tokens` KV tokens from epoch 1 (1 rank, 2 heads, `lender_tokens`
/// positions/block) into epoch 2 (2 ranks, 1 head each, `importer_tokens` positions/block) on a
/// real Storage Server and host-only Transfer Server, returning each importer rank's imported
/// blocks concatenated in logical block order.
///
/// When `transfer_and_retire` is `true`, epoch 1 swaps its lent blocks to the shared host region,
/// a successor demand triggers the release plan and transfers the lend to epoch 2, epoch 1 receives
/// `Completion::Returned`, closes its pool session, and retires (`publish([2])`), and only then
/// does epoch 2 import by epoch 1's lender identity. When `false`, epoch 2 imports directly while
/// epoch 1 stays open (the no-switch baseline).
fn run_epoch_import(
    lender_tokens: u32,
    importer_tokens: u32,
    total_tokens: u32,
    transfer_and_retire: bool,
) -> [Vec<u8>; 2] {
    use ::storage::client::Wait;
    use ::storage::protocol::{Event, ReleaseStep, RequestKey, StorageTag};
    use ::storage::runtime::TransportCode;

    use crate::server::{GPU, whole, with_stand_in_gpus};
    use crate::transfer::read;

    const SWITCH_HOST: &str = "switch host";
    const HOST_UNITS: u32 = 8;
    const ARENA_UNITS: u32 = 8;
    const LENDER_GPU: [u8; 16] = [0xA0; 16];
    const IMPORTER_GPUS: [[u8; 16]; 2] = [[0xB0; 16], [0xB1; 16]];

    let server = with_stand_in_gpus(&[GPU, LENDER_GPU, IMPORTER_GPUS[0], IMPORTER_GPUS[1]]);
    let mut daemon = head(&server.socket);
    let claim1 = daemon
        .claim(Claimant::Head, 1, vec![scope("lender", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let claim2 = daemon
        .claim(
            Claimant::Head,
            2,
            vec![scope("importer", 1), scope("importer", 2)],
            Vec::new(),
        )
        .unwrap();

    let (lender_page, lender_unit_layout) = block_kv_layout(lender_tokens, 0, HEADS);
    let (importer_page, _) = block_kv_layout(importer_tokens, 0, 1);

    // Non-zero representation exercises `TransferredLender` recording and reading representations
    // after the lender's session closes.
    let repr_tensors = [0x11; 32];
    let repr_encoding = [0x22; 32];

    let lender_open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region(
                &arena("lender", 1),
                Medium::Device,
                (lender_page, lender_page),
                0,
                ARENA_UNITS,
            ),
            region("lender rows 1", Medium::Device, (8, 8), 1, 2),
            region(
                SWITCH_HOST,
                Medium::Host,
                (lender_page, lender_page),
                0,
                HOST_UNITS,
            ),
        ],
        classes: vec![Class {
            units: 1,
            host: Some((2, 1)),
            tensors: repr_tensors,
            encoding: repr_encoding,
            context: Some(Context::Appended {
                positions: lender_tokens,
            }),
            pages: vec![(lender_page, lender_page)],
        }],
        trajectory: KV,
        groups: vec![Group {
            id: PREFILL,
            memory: "gpu0".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![(SWITCH_HOST.into(), 0)]],
        }],
        schedulers: vec![vec![PREFILL]],
    };

    let mut pred_head = engine_head(&server.socket, 1, claim1);
    let (opened1, descriptors1) = pred_head.open_pool(lender_open).unwrap();
    let mut lender_sched = Scheduler::all(&opened1, descriptors1).remove(0);
    lender_sched.arena(opened1.regions[0].0, u64::from(ARENA_UNITS) * lender_page);

    // Place epoch 1's single rank (both heads) in stand-in device storage on `LENDER_GPU` and take
    // part 0 of the shared host region.
    let mut lender_rank = epoch_worker(&server.socket, scope("lender", 0), 1, claim1);
    let lender_bytes = u64::from(ARENA_UNITS) * lender_page;
    let (lender_storage, _, lender_fd) = lender_rank
        .allocate(Location::Device { gpu: LENDER_GPU }, lender_bytes, None)
        .unwrap();
    let lender_tensor = whole(tensor(key(81), "kv", 0, 0, Sharing::Private), lender_bytes);
    lender_rank
        .put(vec![lender_storage], vec![lender_tensor])
        .unwrap();
    let lender_file = std::fs::File::from(lender_fd);
    lender_rank
        .place(
            arena("lender", 1),
            "gpu0".into(),
            0,
            vec![UnitRun {
                field: "arena/0".into(),
                key: key(81),
                location: Location::Device { gpu: LENDER_GPU },
                first: 0,
                count: ARENA_UNITS,
                offset: 0,
                bytes: lender_page,
            }],
            Some(lender_unit_layout),
        )
        .unwrap();
    let (host_units, host_fd) = lender_rank
        .host_part(SWITCH_HOST.into(), 0, lender_page, None)
        .unwrap();
    assert_eq!(host_units, HOST_UNITS);
    let host_file = std::fs::File::from(host_fd);

    // Epoch 1 grows `total_tokens`, writes deterministic per-token KV bytes, and lends OwnerId(1).
    attach(&mut lender_sched, 1, PREFILL);
    let placed = lender_sched
        .grow(1, PREFILL, 1, total_tokens)
        .expect("lender arena has room");
    let lender_blocks = total_tokens / lender_tokens;
    assert_eq!(placed.len(), lender_blocks as usize);
    for (block_idx, (_, pos, pages)) in placed.iter().enumerate() {
        assert_eq!(*pos, block_idx as u32);
        assert_eq!(pages.len(), 1);
        let bytes = encode_kv_block(*pos * lender_tokens, lender_tokens, (0, HEADS));
        lender_file.write_all_at(&bytes, pages[0].offset).unwrap();
    }
    lender_sched.complete_batches(0, 1);
    assert_eq!(
        lender_sched.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 60_000_000_000,
            after: Vec::new(),
        }),
        Completion::Done
    );
    let lender = Lender {
        endpoint: None,
        session: opened1.session,
        owner: OwnerId(1),
    };

    // Open epoch 2 (two ranks, one head each, `importer_tokens` positions/block) sharing the same
    // host region.
    let importer_open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 2,
        trial: false,
        regions: vec![
            region(
                &arena("importer", 2),
                Medium::Device,
                (importer_page * 2, importer_page),
                0,
                ARENA_UNITS,
            ),
            region("importer rows 2", Medium::Device, (8, 8), 1, 2),
            region(
                SWITCH_HOST,
                Medium::Host,
                (lender_page, lender_page),
                0,
                HOST_UNITS,
            ),
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: repr_tensors,
            encoding: repr_encoding,
            context: Some(Context::Appended {
                positions: importer_tokens,
            }),
            pages: vec![(importer_page, importer_page)],
        }],
        trajectory: KV,
        groups: vec![Group {
            id: PREFILL,
            memory: "gpu1".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![PREFILL]],
    };
    let mut imp_head = engine_head(&server.socket, 2, claim2);
    let (opened2, descriptors2) = imp_head.open_pool(importer_open).unwrap();
    let mut imp_sched = Scheduler::all(&opened2, descriptors2).remove(0);
    imp_sched.arena(opened2.regions[0].0, u64::from(ARENA_UNITS) * importer_page);

    let importer_bytes = u64::from(ARENA_UNITS) * importer_page;
    let mut importer_ranks = Vec::new();
    let mut importer_files = Vec::new();
    for head_idx in 0..HEADS {
        let gpu = IMPORTER_GPUS[head_idx as usize];
        let mut r = epoch_worker(&server.socket, scope("importer", 1 + head_idx), 2, claim2);
        let (storage_id, _, fd) = r
            .allocate(Location::Device { gpu }, importer_bytes, None)
            .unwrap();
        let key_byte = 91 + head_idx as u8;
        let t = whole(
            tensor(key(key_byte), "kv", 0, 0, Sharing::Private),
            importer_bytes,
        );
        r.put(vec![storage_id], vec![t]).unwrap();
        let file = std::fs::File::from(fd);
        let (_, unit_layout) = block_kv_layout(importer_tokens, head_idx, 1);
        r.place(
            arena("importer", 2),
            "gpu1".into(),
            head_idx,
            vec![UnitRun {
                field: "arena/0".into(),
                key: key(key_byte),
                location: Location::Device { gpu },
                first: 0,
                count: ARENA_UNITS,
                offset: 0,
                bytes: importer_page,
            }],
            Some(unit_layout),
        )
        .unwrap();
        importer_ranks.push(r);
        importer_files.push(file);
    }

    if transfer_and_retire {
        // Swap epoch 1's lent blocks into the host region: the worker copies each page from the
        // lender's arena into part 0 of `SWITCH_HOST` and finishes the copy task.
        let swap = lender_sched.submit(Request::SwapOut {
            owner: OwnerId(1),
            reservations: Vec::new(),
        });
        let (responded, response) = lender_sched.next();
        assert_eq!(responded, swap);
        let Completion::Copy { from, to, .. } = response else {
            panic!("expected SwapOut copy task, got {response:?}");
        };
        assert_eq!(from.len(), lender_blocks as usize);
        assert_eq!(to.len(), lender_blocks as usize);
        for (src, dst) in from.iter().zip(&to) {
            let bytes = read(&lender_file, src.offset, lender_page as usize);
            host_file.write_all_at(&bytes, dst.offset).unwrap();
        }
        assert_eq!(
            lender_sched.ask(Request::Finish {
                copy: swap,
                ok: true,
                after: Vec::new(),
            }),
            Completion::Done
        );

        // Trigger the real `ReleasePlan` + `CommandDone` -> `transfer_host_lends` path.
        lender_rank
            .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
            .unwrap();
        let socket = server.socket.clone();
        let demand = std::thread::spawn(move || {
            let mut worker2 = epoch_worker(&socket, scope("importer", 1), 2, claim2);
            worker2.allocate(
                Location::Device { gpu: GPU },
                300,
                Some(Segment {
                    epoch: 2,
                    ordinal: 0,
                }),
            )
        });
        let next_event = |client: &mut Client| {
            let deadline = Instant::now() + Duration::from_secs(5);
            match client.wait_next_event(None, Some(deadline)).unwrap() {
                Wait::Done((event, _)) => event,
                other => panic!("expected an event, got {other:?}"),
            }
        };
        assert!(matches!(
            next_event(&mut pred_head),
            Event::DescribeRelease { gpu, need: 200 } if gpu == GPU
        ));
        let lent_req = RequestKey {
            origin: 1,
            request: 1,
        };
        pred_head
            .release_plan(
                GPU,
                vec![ReleaseStep {
                    object: 7,
                    bytes: 50,
                    holders: Vec::new(),
                    chain: None,
                }],
                true,
                vec![lent_req],
            )
            .unwrap();
        let command = match next_event(&mut pred_head) {
            Event::Hand {
                command,
                request,
                host_stage,
                ..
            } => {
                assert_eq!(request, lent_req);
                assert!(host_stage);
                command
            }
            other => panic!("expected host-stage Hand event, got {other:?}"),
        };
        pred_head.command_done(GPU, command).unwrap();
        assert!(
            demand.join().unwrap().is_err(),
            "demand beyond the plan waits for epoch 1's retirement"
        );

        // The transfer ends the lend for epoch 1 so epoch 1 can close its session and retire
        // completely before epoch 2 imports.
        lender_sched.wait_returned(OwnerId(1));
        pred_head.close_pool().unwrap();
        drop(lender_sched);
        drop(pred_head);
        drop(lender_rank);
        drop(lender_file);
        daemon.publish(vec![2]).unwrap();
        assert!(
            listed(&server.socket).groups.iter().all(|g| g.epoch != 1),
            "epoch 1's session must be gone before epoch 2 imports"
        );
    }

    // Epoch 2 imports `total_tokens` into `importer_blocks` blocks by epoch 1's original lender
    // identity, resharding heads 0..2 onto two ranks and repacking across block sizes.
    let importer_blocks = total_tokens / importer_tokens;
    attach(&mut imp_sched, 2, PREFILL);
    let completion = imp_sched.ask(Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 0, importer_blocks)],
        lender: lender.clone(),
        follow: false,
        transport: TransportCode(0),
        trace: 0,
    });
    let Completion::Imported { pages } = completion else {
        panic!(
            "expected import to succeed (transfer_and_retire={transfer_and_retire}, \
             {lender_tokens}->{importer_tokens}), got {completion:?}"
        );
    };
    assert_eq!(pages.len(), importer_blocks as usize);

    // A second import of the same lend fails: the transfer ended with its import.
    assert_eq!(
        imp_sched.ask(Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, importer_blocks, 1)],
            lender,
            follow: false,
            transport: TransportCode(0),
            trace: 0,
        }),
        Completion::Failed
    );

    let rank0: Vec<u8> = pages
        .iter()
        .flat_map(|page| read(&importer_files[0], page.offset, importer_page as usize))
        .collect();
    let rank1: Vec<u8> = pages
        .iter()
        .flat_map(|page| read(&importer_files[1], page.offset, importer_page as usize))
        .collect();

    imp_head.close_pool().unwrap();
    drop(importer_ranks);
    drop(host_file);
    [rank0, rank1]
}

/// End-to-end test across Storage Server + Transfer Server: a lend swapped to the host and
/// transferred to epoch 2 imports after epoch 1's session closes and epoch 1 retires, producing
/// bytes bitwise identical to a direct no-switch import, both for the same block size (2 -> 2)
/// and across different block sizes (4 -> 2 and 2 -> 4) with head resharding.
#[test]
fn a_transferred_lend_imports_bitwise_identically_after_its_lenders_epoch_retires() {
    const TOTAL_TOKENS: u32 = 8;

    for (lender_tokens, importer_tokens) in [(2, 2), (4, 2), (2, 4)] {
        let direct = run_epoch_import(lender_tokens, importer_tokens, TOTAL_TOKENS, false);
        let transferred = run_epoch_import(lender_tokens, importer_tokens, TOTAL_TOKENS, true);

        let importer_blocks = TOTAL_TOKENS / importer_tokens;
        let expected: [Vec<u8>; 2] = std::array::from_fn(|head| {
            (0..importer_blocks)
                .flat_map(|block| {
                    encode_kv_block(block * importer_tokens, importer_tokens, (head as u32, 1))
                })
                .collect()
        });

        assert_eq!(
            direct, expected,
            "direct no-switch baseline matches ground-truth layout for {lender_tokens} -> {importer_tokens}"
        );
        assert_eq!(
            transferred, direct,
            "transferred lend after lender session close and epoch retirement must be bitwise \
             identical to no-switch import for {lender_tokens} -> {importer_tokens}"
        );
    }
}

/// End-to-end Storage Server test: a lend swapped to host memory and transferred to epoch 2
/// (`transfer_host_lends`) after epoch 1 closes and retires is still borrowable across hosts via
/// `Request::Borrow` using epoch 1's original `(session, owner)`. The response carries
/// `LentRank::host_part = Some(host_region)` so the importing host exposes `Region::Part`, and
/// `Request::Return` releases the transferred lend cleanly.
#[test]
fn a_transferred_lend_is_borrowed_across_hosts_with_host_part_after_lender_retires() {
    use ::storage::client::Wait;
    use ::storage::protocol::{ErrorKind, Event, ReleaseStep, RequestKey, StorageTag};
    use ::storage::{Client, Error};

    use crate::server::{GPU, PEER_SECRET, peer_head, whole, with_stand_in_gpus};
    use crate::transfer::read;

    const SWITCH_HOST: &str = "switch host";
    const HOST_UNITS: u32 = 8;
    const ARENA_UNITS: u32 = 8;
    const LENDER_GPU: [u8; 16] = [0xA0; 16];
    const IMPORTER_GPU: [u8; 16] = [0xB0; 16];
    const TOKENS_PER_BLOCK: u32 = 2;
    const BLOCKS: u32 = 2;

    let server = with_stand_in_gpus(&[GPU, LENDER_GPU, IMPORTER_GPU]);
    let mut daemon = peer_head(&server.socket);
    let claim1 = daemon
        .claim(Claimant::Head, 1, vec![scope("lender", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let claim2 = daemon
        .claim(Claimant::Head, 2, vec![scope("importer", 1)], Vec::new())
        .unwrap();

    let (page_bytes, unit_layout) = block_kv_layout(TOKENS_PER_BLOCK, 0, HEADS);
    let repr_tensors = [0x11; 32];
    let repr_encoding = [0x22; 32];

    let lender_open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region(
                &arena("lender", 1),
                Medium::Device,
                (page_bytes, page_bytes),
                0,
                ARENA_UNITS,
            ),
            region("lender rows 1", Medium::Device, (8, 8), 1, 2),
            region(
                SWITCH_HOST,
                Medium::Host,
                (page_bytes, page_bytes),
                0,
                HOST_UNITS,
            ),
        ],
        classes: vec![Class {
            units: 1,
            host: Some((2, 1)),
            tensors: repr_tensors,
            encoding: repr_encoding,
            context: Some(Context::Appended {
                positions: TOKENS_PER_BLOCK,
            }),
            pages: vec![(page_bytes, page_bytes)],
        }],
        trajectory: KV,
        groups: vec![Group {
            id: PREFILL,
            memory: "gpu0".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![vec![(SWITCH_HOST.into(), 0)]],
        }],
        schedulers: vec![vec![PREFILL]],
    };
    let mut pred_head = engine_head(&server.socket, 1, claim1);
    let (opened1, descriptors1) = pred_head.open_pool(lender_open).unwrap();
    let mut lender_sched = Scheduler::all(&opened1, descriptors1).remove(0);
    lender_sched.arena(opened1.regions[0].0, u64::from(ARENA_UNITS) * page_bytes);

    let mut lender_rank = epoch_worker(&server.socket, scope("lender", 0), 1, claim1);
    let arena_bytes = u64::from(ARENA_UNITS) * page_bytes;
    let (lender_storage, _, lender_fd) = lender_rank
        .allocate(Location::Device { gpu: LENDER_GPU }, arena_bytes, None)
        .unwrap();
    lender_rank
        .put(
            vec![lender_storage],
            vec![whole(
                tensor(key(81), "kv", 0, 0, Sharing::Private),
                arena_bytes,
            )],
        )
        .unwrap();
    let lender_file = std::fs::File::from(lender_fd);
    lender_rank
        .place(
            arena("lender", 1),
            "gpu0".into(),
            0,
            vec![UnitRun {
                field: "arena/0".into(),
                key: key(81),
                location: Location::Device { gpu: LENDER_GPU },
                first: 0,
                count: ARENA_UNITS,
                offset: 0,
                bytes: page_bytes,
            }],
            Some(unit_layout),
        )
        .unwrap();

    let (host_units, host_fd) = lender_rank
        .host_part(SWITCH_HOST.into(), 0, page_bytes, None)
        .unwrap();
    assert_eq!(host_units, HOST_UNITS);
    let host_file = std::fs::File::from(host_fd);

    attach(&mut lender_sched, 1, PREFILL);
    let placed = lender_sched
        .grow(1, PREFILL, 1, BLOCKS * TOKENS_PER_BLOCK)
        .expect("lender arena has room");
    assert_eq!(placed.len(), BLOCKS as usize);
    for (_, pos, pages) in &placed {
        let bytes = encode_kv_block(*pos * TOKENS_PER_BLOCK, TOKENS_PER_BLOCK, (0, HEADS));
        lender_file.write_all_at(&bytes, pages[0].offset).unwrap();
    }
    lender_sched.complete_batches(0, 1);
    assert_eq!(
        lender_sched.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 60_000_000_000,
            after: Vec::new(),
        }),
        Completion::Done
    );

    // Swap owner 1's lent blocks into host memory.
    let swap = lender_sched.submit(Request::SwapOut {
        owner: OwnerId(1),
        reservations: Vec::new(),
    });
    let (responded, response) = lender_sched.next();
    assert_eq!(responded, swap);
    let Completion::Copy { from, to, .. } = response else {
        panic!("expected SwapOut copy task, got {response:?}");
    };
    for (src, dst) in from.iter().zip(&to) {
        let bytes = read(&lender_file, src.offset, page_bytes as usize);
        host_file.write_all_at(&bytes, dst.offset).unwrap();
    }
    assert_eq!(
        lender_sched.ask(Request::Finish {
            copy: swap,
            ok: true,
            after: Vec::new(),
        }),
        Completion::Done
    );

    // Before transfer: test a standing host-swapped lend on a separate owner (`OwnerId(2)`) so
    // `Request::Borrow` reports `host_part = Some(SWITCH_HOST)` synchronously, then `give_back`
    // ends it cleanly without racing `OwnerId(1)`'s transfer below.
    attach(&mut lender_sched, 2, PREFILL);
    let placed2 = lender_sched
        .grow(2, PREFILL, 2, TOKENS_PER_BLOCK)
        .expect("lender arena has room for owner 2");
    assert_eq!(placed2.len(), 1);
    lender_sched.complete_batches(0, 2);
    assert_eq!(
        lender_sched.ask(Request::Lend {
            owner: OwnerId(2),
            lease: 60_000_000_000,
            after: Vec::new(),
        }),
        Completion::Done
    );
    let swap2 = lender_sched.submit(Request::SwapOut {
        owner: OwnerId(2),
        reservations: Vec::new(),
    });
    assert!(matches!(
        lender_sched.next(),
        (id, Completion::Copy { .. }) if id == swap2
    ));
    assert_eq!(
        lender_sched.ask(Request::Finish {
            copy: swap2,
            ok: true,
            after: Vec::new(),
        }),
        Completion::Done
    );
    let mut pre_borrower = Client::connect_peer(&server.tcp, "model", &PEER_SECRET).unwrap();
    let standing = pre_borrower
        .borrow("model".into(), opened1.session, 2)
        .expect("borrowing a standing host-swapped lend must succeed");
    assert_eq!(standing.pages.len(), 1);
    assert_eq!(standing.ranks.len(), 1);
    assert_eq!(standing.ranks[0].region, SWITCH_HOST);
    assert_eq!(standing.ranks[0].host_part.as_deref(), Some(SWITCH_HOST));
    pre_borrower
        .give_back("model".into(), opened1.session, 2)
        .unwrap();
    pre_borrower.close().unwrap();
    lender_sched.wait_returned(OwnerId(2));

    // Open epoch 2 and trigger `ReleasePlan` + `CommandDone` -> `transfer_host_lends`.
    let importer_open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 2,
        trial: false,
        regions: vec![
            region(
                &arena("importer", 2),
                Medium::Device,
                (page_bytes, page_bytes),
                0,
                ARENA_UNITS,
            ),
            region("importer rows 2", Medium::Device, (8, 8), 1, 2),
            region(
                SWITCH_HOST,
                Medium::Host,
                (page_bytes, page_bytes),
                0,
                HOST_UNITS,
            ),
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: repr_tensors,
            encoding: repr_encoding,
            context: Some(Context::Appended {
                positions: TOKENS_PER_BLOCK,
            }),
            pages: vec![(page_bytes, page_bytes)],
        }],
        trajectory: KV,
        groups: vec![Group {
            id: PREFILL,
            memory: "gpu1".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![PREFILL]],
    };
    let mut imp_head = engine_head(&server.socket, 2, claim2);
    let (opened2, descriptors2) = imp_head.open_pool(importer_open).unwrap();
    let mut imp_sched = Scheduler::all(&opened2, descriptors2).remove(0);
    imp_sched.arena(opened2.regions[0].0, u64::from(ARENA_UNITS) * page_bytes);

    lender_rank
        .reserve(GPU, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    let socket = server.socket.clone();
    let demand = std::thread::spawn(move || {
        let mut worker2 = epoch_worker(&socket, scope("importer", 1), 2, claim2);
        worker2.allocate(
            Location::Device { gpu: GPU },
            300,
            Some(Segment {
                epoch: 2,
                ordinal: 0,
            }),
        )
    });
    let next_event = |client: &mut Client| {
        let deadline = Instant::now() + Duration::from_secs(5);
        match client.wait_next_event(None, Some(deadline)).unwrap() {
            Wait::Done((event, _)) => event,
            other => panic!("expected an event, got {other:?}"),
        }
    };
    assert!(matches!(
        next_event(&mut pred_head),
        Event::DescribeRelease { gpu, need: 200 } if gpu == GPU
    ));
    let lent_req = RequestKey {
        origin: 1,
        request: 1,
    };
    pred_head
        .release_plan(
            GPU,
            vec![ReleaseStep {
                object: 7,
                bytes: 50,
                holders: Vec::new(),
                chain: None,
            }],
            true,
            vec![lent_req],
        )
        .unwrap();
    let command = match next_event(&mut pred_head) {
        Event::Hand {
            command,
            request,
            host_stage,
            ..
        } => {
            assert_eq!(request, lent_req);
            assert!(host_stage);
            command
        }
        other => panic!("expected host-stage Hand event, got {other:?}"),
    };
    pred_head.command_done(GPU, command).unwrap();
    assert!(demand.join().unwrap().is_err());

    // Epoch 1's lend was transferred to epoch 2, so epoch 1 closes and retires completely.
    lender_sched.wait_returned(OwnerId(1));
    pred_head.close_pool().unwrap();
    drop(lender_sched);
    drop(pred_head);
    drop(lender_rank);
    drop(lender_file);
    daemon.publish(vec![2]).unwrap();
    assert!(
        listed(&server.socket).groups.iter().all(|g| g.epoch != 1),
        "epoch 1 must be retired before the remote peer borrows its transferred lend"
    );

    // Cross-host peer borrows the transferred lend using epoch 1's original `(session, owner)`.
    let mut peer = Client::connect_peer(&server.tcp, "model", &PEER_SECRET).unwrap();
    let lent = peer
        .borrow("model".into(), opened1.session, 1)
        .expect("peer borrow of a transferred host lend must succeed after lender epoch retires");
    assert_eq!(lent.pages.len(), BLOCKS as usize);
    assert!(lent.pages.iter().all(|(class, _, pages)| {
        *class == KV && pages.iter().all(|(region, ..)| region == SWITCH_HOST)
    }));
    assert_eq!(lent.ranks.len(), 1);
    assert_eq!(lent.ranks[0].region, SWITCH_HOST);
    assert_eq!(lent.ranks[0].part, 0);
    assert_eq!(lent.ranks[0].host_part.as_deref(), Some(SWITCH_HOST));
    assert!(lent.ranks[0].layout.is_some());

    // Returning the borrowed transferred lend releases both the peer borrow and the transfer.
    peer.give_back("model".into(), opened1.session, 1).unwrap();
    let err = peer
        .borrow("model".into(), opened1.session, 1)
        .expect_err("a returned transferred lend must no longer be borrowable");
    assert!(matches!(
        err,
        Error::Server {
            kind: ErrorKind::Invalid,
            ..
        }
    ));

    peer.close().unwrap();
    imp_head.close_pool().unwrap();
    drop(host_file);
}

#[test]
fn worker_list_omits_buffer_pools_while_operator_and_head_listings_keep_them() {
    let server = Running::with_children(None);
    let (_daemon, claim) = claimed(&server.socket, &[0]);

    let mut rank = epoch_worker(&server.socket, scope("prefill", 0), 0, claim);
    let mut engine = engine_head(&server.socket, 0, claim);
    let storage_key = key(7);
    let storage = memfd(&[1; 16]);
    publish(
        &mut rank,
        vec![tensor(storage_key, "weight", 0, 0, Sharing::Shared)],
        &[(host(16), storage.as_fd())],
    )
    .unwrap();

    let (_opened, _descriptors) = engine.open_pool(layout(0)).unwrap();

    let worker_listing = rank.list().unwrap();
    assert!(
        worker_listing
            .tensors
            .iter()
            .any(|item| item.key == storage_key),
        "worker listing must still report retained ledger tensors"
    );
    assert!(
        worker_listing.buffer_pools.is_empty(),
        "worker Request::List must skip buffer_pools to avoid stalling the buffer-pool actor"
    );

    let head_listing = engine.list().unwrap();
    assert!(
        head_listing
            .tensors
            .iter()
            .any(|item| item.key == storage_key)
    );
    assert_eq!(head_listing.buffer_pools.len(), 1);
    assert_eq!(head_listing.buffer_pools[0].deployment, "model");

    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    let operator_listing = operator.list().unwrap();
    assert_eq!(operator_listing.buffer_pools.len(), 1);
    assert_eq!(operator_listing.buffer_pools[0].deployment, "model");

    engine.close_pool().unwrap();
}
