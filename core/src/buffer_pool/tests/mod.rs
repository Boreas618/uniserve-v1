//! The buffer pool's behaviour as its queue pairs see it: each request's
//! completions, and what the regions hold afterwards. Every step ends with
//! [`BufferPool::check`].

use crate::key::Key;
use crate::storage::{
    Cause, Completion, GROUPS, GroupId, Groups, Lender, OwnerId, Request, RequestId, Medium,
};

mod core;
mod handoffs;
mod sessions;

use super::{BufferPool, Class, Group, Memories, QueueId, Validity};

/// The KV class: one unit per block, host copies of one unit.
const KV: u8 = 0;
/// The class of stored trajectories: sized.
const TRAJECTORY: u8 = 1;
/// A media product: sized, one run on each of two ranks.
const PRODUCT: u8 = 2;
/// An encoder output: sized, in the first rank's product buffer, with host
/// copies in the host encoder pool.
const ENCODER: u8 = 3;

/// The regions: the KV units, the slot rows of the two groups, the host KV
/// pool, the host latent pool, and the product buffers of two ranks.
const UNITS: u8 = 0;
const HOST: u8 = 3;
const LATENTS: u8 = 4;
/// The host encoder pool: units of 256 bytes, a part of 128 on each of two
/// ranks.
const ENCODERS: u8 = 7;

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
    };
    let classes = vec![
        class(KV, 1, Some((HOST, 1))),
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
}

impl Fixture {
    /// A pool with four KV units (1 to 4), two slot rows per group, two host
    /// KV units, eight host latent units, the product buffers of two ranks
    /// and sixteen host encoder units, and one session of two groups over
    /// two memories, both copying with one host part.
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

    fn built(prefill: Memories, decode: Memories, units: u32, host: u32) -> Self {
        let mut pool = BufferPool::new((1_000, 1_000));
        for space in 0..8 {
            pool.grant(space, 0, 1 << 20);
        }
        assert_eq!(
            pool.open_region("units", Medium::Device, 0, (64, 64), 1, units, units + 1),
            UNITS
        );
        pool.open_region("prefill rows", Medium::Device, 1, (8, 8), 1, 2, 3);
        pool.open_region("decode rows", Medium::Device, 2, (8, 8), 1, 2, 3);
        assert_eq!(
            pool.open_region("host", Medium::Host, 3, (64, 64), 0, host, host),
            HOST
        );
        assert_eq!(
            pool.open_region("latents", Medium::Host, 4, (16, 16), 0, 8, 8),
            LATENTS
        );
        pool.open_region("products 0", Medium::Device, 5, (256, 256), 0, 4, 4);
        pool.open_region("products 1", Medium::Device, 6, (256, 256), 0, 4, 4);
        assert_eq!(
            pool.open_region("encoders", Medium::Host, 7, (256, 128), 0, 16, 16),
            ENCODERS
        );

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
        let regions = || vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
        pool.open(
            SERVING,
            1,
            false,
            classes(),
            vec![
                (PREFILL, group(0, 1, regions(), prefill)),
                (DECODE, group(1, 2, regions(), decode)),
            ],
        );
        let mut fixture = Self {
            pool,
            number: 0,
            pending: Vec::new(),
        };
        fixture.checked();
        fixture
    }

    fn checked(&mut self) {
        if let Err(inconsistency) = self.pool.check() {
            panic!("{inconsistency}");
        }
    }

    /// Submits a request on a queue pair and returns its number.
    fn submit(&mut self, queue: (u32, u16), request: Request) -> RequestId {
        self.number += 1;
        let id = RequestId(self.number);
        self.pool.take(queue, id, request);
        self.checked();
        id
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
            Some(Completion::Attached { slot }) => slot,
            other => panic!("attach responded {other:?}"),
        }
    }

    /// Allocates `count` KV blocks at `at` and returns their units.
    fn allocate(&mut self, owner: u64, at: u32, count: u32) -> Vec<u32> {
        let request = Request::Allocate {
            owner: OwnerId(owner),
            class: KV,
            at,
            count,
            units: 0,
        };
        match self.ask(request) {
            Some(Completion::Allocated { runs, .. }) => runs.into_iter().map(|run| run.1).collect(),
            other => panic!("allocate responded {other:?}"),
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

    fn free(&self, region: u8) -> u32 {
        self.pool.free_units(region)
    }

    fn listing(&mut self) -> Vec<(Key, u8, u16, u8, Groups, Groups)> {
        match self.ask(Request::List) {
            Some(Completion::Listing { keys }) => keys,
            other => panic!("list responded {other:?}"),
        }
    }
}

fn drain_completions(pool: &mut BufferPool) -> Vec<(QueueId, RequestId, Completion)> {
    let mut out = Vec::new();
    while let Some(item) = pool.next_completion() {
        out.push(item);
    }
    out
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

/// An import into owner `owner`'s positions `at .. at + count` from the lend of `lent`.
fn import(owner: u64, at: u32, count: u32, lent: u64) -> Request {
    Request::Import {
        owner: OwnerId(owner),
        tables: vec![(KV, at, count)],
        lender: lender(SERVING, lent),
        push: false,
        transport: crate::storage::TransportCode(0),
        trace: 0,
    }
}
