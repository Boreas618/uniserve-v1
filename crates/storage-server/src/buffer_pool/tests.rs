//! The buffer pool's behaviour as its queue pairs see it: each request's
//! completions, and what the regions hold afterwards. Every step ends with
//! [`BufferPool::check`].

use storage::protocol::Key;
use storage::runtime::{
    Cause, Completion, GROUPS, GroupId, Groups, Lender, OwnerId, Request, RequestId, Tier,
};

use super::{BufferPool, Class, Group, Memories, Validity};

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
            pool.open_region("units", Tier::Device, 0, (64, 64), 1, units, units + 1),
            UNITS
        );
        pool.open_region("prefill rows", Tier::Device, 1, (8, 8), 1, 2, 3);
        pool.open_region("decode rows", Tier::Device, 2, (8, 8), 1, 2, 3);
        assert_eq!(
            pool.open_region("host", Tier::Host, 3, (64, 64), 0, host, host),
            HOST
        );
        assert_eq!(
            pool.open_region("latents", Tier::Host, 4, (16, 16), 0, 8, 8),
            LATENTS
        );
        pool.open_region("products 0", Tier::Device, 5, (256, 256), 0, 4, 4);
        pool.open_region("products 1", Tier::Device, 6, (256, 256), 0, 4, 4);
        assert_eq!(
            pool.open_region("encoders", Tier::Host, 7, (256, 128), 0, 16, 16),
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
        let mut fixture = Self { pool, number: 0 };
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
        let mut found = None;
        for (queue, request, completion) in self.pool.completions() {
            if request == id {
                found = Some(completion);
            } else {
                self.pool.completions.push((queue, request, completion));
            }
        }
        found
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
        self.pool.regions[usize::from(region)].free_units()
    }

    fn listing(&mut self) -> Vec<(Key, u8, u16, u8, Groups, Groups)> {
        match self.ask(Request::List) {
            Some(Completion::Listing { keys }) => keys,
            other => panic!("list responded {other:?}"),
        }
    }
}

#[test]
fn an_owner_gets_the_lowest_slot_row_and_then_the_one_given_up_last() {
    let mut fixture = Fixture::new();
    assert_eq!(fixture.attach(1, PREFILL), 1);
    assert_eq!(fixture.attach(2, PREFILL), 2);
    let full = fixture.ask(Request::Attach {
        owner: OwnerId(3),
        group: PREFILL,
    });
    assert_eq!(full, Some(Completion::Full { region: 1 }));

    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.attach(4, PREFILL), 1);
    assert_eq!(fixture.attach(5, DECODE), 1);
}

/// A `Listing` states first the keys an installed eviction order names, as
/// that order names them (least recently used first), and the others after
/// them by key: a scheduler that starts beside a warm cache, as an epoch's
/// target of the same layout does, takes its eviction order from it.
#[test]
fn a_listing_states_the_installed_eviction_order_first() {
    let mut fixture = Fixture::new();
    for name in [1, 2, 3] {
        fixture.cached(u64::from(name), name);
    }
    let order = Request::Victims {
        region: UNITS,
        keys: vec![key(3), key(1)],
    };
    assert_eq!(fixture.ask(order), Some(Completion::Done));

    let listed: Vec<Key> = fixture
        .listing()
        .into_iter()
        .map(|listed| listed.0)
        .collect();
    assert_eq!(listed, [key(3), key(1), key(2)]);
}

#[test]
fn a_request_that_names_what_does_not_fit_is_refused_and_changes_nothing() {
    let mut fixture = Fixture::new();
    fixture.attach(5, PREFILL);
    let refused = |cause| Some(Completion::Refused { cause });

    // R1: an owner number is taken once, and names an owner of the session.
    assert_eq!(
        fixture.ask(Request::Attach {
            owner: OwnerId(5),
            group: PREFILL
        }),
        refused(Cause::Owner)
    );
    assert_eq!(
        fixture.ask(Request::Attach {
            owner: OwnerId(4),
            group: PREFILL
        }),
        refused(Cause::Owner)
    );
    assert_eq!(
        fixture.ask(Request::Attach {
            owner: OwnerId(6),
            group: GroupId(9)
        }),
        refused(Cause::Group)
    );
    assert_eq!(fixture.detach(9, Vec::new()), refused(Cause::Owner));

    // A position is occupied from the request that fills it.
    fixture.allocate(5, 0, 2);
    let again = Request::Allocate {
        owner: OwnerId(5),
        class: KV,
        at: 1,
        count: 1,
        units: 0,
    };
    assert_eq!(fixture.ask(again), refused(Cause::Position));
    assert_eq!(
        fixture.release(5, 1, 2, Vec::new()),
        refused(Cause::Position)
    );
    assert_eq!(
        fixture.commit(5, 3, 1, Vec::new()),
        refused(Cause::Position)
    );

    // A class, a size, a group of a stamp and a copy that do not fit.
    let class = Request::Allocate {
        owner: OwnerId(5),
        class: 9,
        at: 5,
        count: 1,
        units: 0,
    };
    assert_eq!(fixture.ask(class), refused(Cause::Class));
    let sized = Request::Allocate {
        owner: OwnerId(5),
        class: KV,
        at: 5,
        count: 1,
        units: 3,
    };
    assert_eq!(fixture.ask(sized), refused(Cause::Size));
    assert_eq!(
        fixture.release(5, 0, 1, vec![(GroupId(9), 1)]),
        refused(Cause::Group)
    );
    assert_eq!(fixture.finish(RequestId(99), true), refused(Cause::Copy));

    // A request number is taken once.
    fixture.pool.take(QUEUE, RequestId(1), Request::List);
    assert_eq!(fixture.response(RequestId(1)), refused(Cause::Request));
    assert_eq!(fixture.free(UNITS), 2);
}

#[test]
fn an_allocation_is_all_or_none() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 3), [1, 2, 3]);

    let request = Request::Allocate {
        owner: OwnerId(1),
        class: KV,
        at: 3,
        count: 2,
        units: 0,
    };
    assert_eq!(
        fixture.ask(request),
        Some(Completion::Full { region: UNITS })
    );
    assert_eq!(fixture.free(UNITS), 1);
    assert_eq!(fixture.allocate(1, 3, 1), [4]);
}

#[test]
fn a_released_block_is_reclaimed_when_completed_reaches_every_stamp() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);

    // R3: both groups' workers stamped the release.
    let after = vec![(PREFILL, 3), (DECODE, 2)];
    assert_eq!(fixture.release(1, 0, 2, after), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 2);
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (2, 2, 0));

    fixture.pool.advance(SERVING, PREFILL, 3);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 2);
    fixture.pool.advance(SERVING, DECODE, 1);
    assert_eq!(fixture.free(UNITS), 2);
    fixture.pool.advance(SERVING, DECODE, 2);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 4);
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (4, 0, 0));

    // The positions were free from the moment the release was taken.
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
}

#[test]
fn a_commit_takes_effect_at_its_stamp_and_shares_the_block() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.attach(2, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];

    // R3: until the stamp is reached the block is private and no key names it.
    let id = fixture.submit(
        QUEUE,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(7),
            tokens: 40,
            after: vec![(PREFILL, 5)],
        },
    );
    assert_eq!(fixture.response(id), None);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 0
        })
    );
    assert_eq!(
        fixture.commit(1, 0, 8, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );

    fixture.pool.advance(SERVING, PREFILL, 5);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Committed));
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, unit, 1)]],
            host: 0
        })
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 40, 0b001, 0b01, 0)]);

    // R5: a shared block is not committed again.
    assert_eq!(
        fixture.commit(1, 0, 9, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
}

#[test]
fn a_key_that_is_cached_keeps_its_block() {
    let mut fixture = Fixture::new();
    let first = fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    let second = fixture.allocate(2, 0, 1)[0];

    // R4: the second block stays private to its owner.
    assert_eq!(
        fixture.commit(2, 0, 7, Vec::new()),
        Some(Completion::Duplicate)
    );
    fixture.attach(3, PREFILL);
    assert_eq!(
        fixture.pin(3, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, first, 1)]],
            host: 0
        })
    );
    assert_eq!(fixture.release(2, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.allocate(2, 0, 1), [second]);
}

#[test]
fn a_commit_outlives_the_release_of_its_block() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];
    let id = fixture.submit(
        QUEUE,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(7),
            tokens: 64,
            after: vec![(PREFILL, 2)],
        },
    );

    // R6: the detach does not cancel the commit; the block becomes shared without a pin.
    assert_eq!(
        fixture.detach(1, vec![(PREFILL, 2)]),
        Some(Completion::Done)
    );
    fixture.pool.advance(SERVING, PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Committed));
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (3, 0, 1));

    fixture.attach(2, PREFILL);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, unit, 1)]],
            host: 0
        })
    );
}

#[test]
fn an_allocation_evicts_unpinned_blocks_in_the_installed_order() {
    let mut fixture = Fixture::new();
    let units: Vec<u32> = (1..=4)
        .map(|name| fixture.cached(u64::from(name), name))
        .collect();
    fixture.attach(5, PREFILL);
    assert_eq!(
        fixture.pin(5, 0, &[2]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, units[1], 1)]],
            host: 0
        })
    );

    // Without an order nothing is evicted.
    let request = Request::Allocate {
        owner: OwnerId(5),
        class: KV,
        at: 1,
        count: 2,
        units: 0,
    };
    assert_eq!(
        fixture.ask(request.clone()),
        Some(Completion::Full { region: UNITS })
    );

    // R7: the pinned block is skipped; the order decides among the others.
    let order = vec![key(2), key(4), key(9), key(1), key(3)];
    assert_eq!(
        fixture.ask(Request::Victims {
            region: UNITS,
            keys: order
        }),
        Some(Completion::Done)
    );
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (3, 0, 3));
    let Some(Completion::Allocated { runs, evicted }) = fixture.ask(request) else {
        panic!("not allocated")
    };
    assert_eq!(evicted, [key(4), key(1)]);
    assert_eq!(runs, [(UNITS, units[0], 1), (UNITS, units[3], 1)]);
    assert_eq!(
        fixture
            .listing()
            .iter()
            .map(|listed| listed.0)
            .collect::<Vec<_>>(),
        [key(2), key(3)]
    );
}

#[test]
fn evict_reclaims_only_shared_blocks_that_nothing_else_holds() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.cached(2, 2);
    fixture.attach(3, PREFILL);
    fixture.pin(3, 0, &[2]);

    // R7: the pinned block stays; the completion lists what left.
    let keys = vec![key(1), key(2), key(9)];
    assert_eq!(
        fixture.ask(Request::Evict { keys: keys.clone() }),
        Some(Completion::Evicted { keys: vec![key(1)] })
    );
    assert_eq!(fixture.free(UNITS), 3);

    // R2: a release that waits is a holder too.
    assert_eq!(
        fixture.release(3, 0, 1, vec![(PREFILL, 4)]),
        Some(Completion::Done)
    );
    assert_eq!(
        fixture.ask(Request::Evict { keys: keys.clone() }),
        Some(Completion::Evicted { keys: Vec::new() })
    );
    fixture.pool.advance(SERVING, PREFILL, 4);
    assert_eq!(
        fixture.ask(Request::Evict { keys }),
        Some(Completion::Evicted { keys: vec![key(2)] })
    );
    assert_eq!(fixture.free(UNITS), 4);
}

#[test]
fn a_clone_is_a_new_private_block_filled_by_the_worker() {
    let mut fixture = Fixture::new();
    let cached = fixture.cached(1, 7);
    fixture.attach(2, PREFILL);

    let id = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(7),
        },
    );
    let Some(Completion::Copy {
        group,
        keys,
        from,
        to,
        evicted,
        encodings,
        ..
    }) = fixture.response(id)
    else {
        panic!("no copy")
    };
    assert_eq!(
        (group, keys, from, evicted, encodings),
        (
            PREFILL,
            vec![key(7)],
            vec![(UNITS, cached, 1)],
            Vec::new(),
            None
        )
    );
    // R5: the destination is another block than the cached one.
    assert_ne!(to, [(UNITS, cached, 1)]);

    // The position is occupied while the copy writes for it, and the source is held.
    let request = Request::Allocate {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        count: 1,
        units: 0,
    };
    assert_eq!(
        fixture.ask(request),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: Vec::new() })
    );

    assert_eq!(fixture.finish(id, true), Some(Completion::Cloned));
    assert_eq!(
        fixture.finish(id, true),
        Some(Completion::Refused { cause: Cause::Copy })
    );
    assert_eq!(
        fixture.commit(2, 0, 8, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(
        fixture.ask(Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 1,
            key: key(3)
        }),
        Some(Completion::Refused { cause: Cause::Key })
    );
}

#[test]
fn a_failed_copy_retires_its_destination_and_frees_its_position() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    let id = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(7),
        },
    );
    assert_eq!(fixture.free(UNITS), 2);

    // The give-up is stamped like any finish: the destination is released
    // only when the copy has ended.
    let finish = fixture.submit(
        QUEUE,
        Request::Finish {
            copy: id,
            ok: false,
            after: vec![(PREFILL, 1)],
        },
    );
    assert_eq!(fixture.response(finish), None);
    assert_eq!(fixture.free(UNITS), 2);
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.response(finish), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    assert_eq!(fixture.allocate(2, 0, 1).len(), 1);
}

#[test]
fn a_store_and_a_load_move_a_key_between_the_device_and_the_host() {
    let mut fixture = Fixture::new();
    let unit = fixture.cached(1, 7);

    // Store: the group's workers copy the device block into a new host block.
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7), key(9)],
            tier: Tier::Host,
        },
    );
    let Some(Completion::Copy { keys, from, to, .. }) = fixture.response(store) else {
        panic!("no copy")
    };
    assert_eq!(
        (keys, from, to),
        (vec![key(7)], vec![(UNITS, unit, 1)], vec![(HOST, 0, 1)])
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, 0b01, 0)]);
    assert_eq!(
        fixture.finish(store, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b011, 0b01, 0b11)]);

    // The device copy leaves; a pin now states the host copy.
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: vec![key(7)] })
    );
    fixture.attach(2, PREFILL);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 1
        })
    );

    // Load: a new device block, shared and pinned for the owner when its finish takes effect.
    let load = fixture.submit(
        QUEUE,
        Request::Load {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            keys: vec![key(7), key(9)],
        },
    );
    let Some(Completion::Copy { keys, from, to, .. }) = fixture.response(load) else {
        panic!("no copy")
    };
    assert_eq!((keys, from), (vec![key(7)], vec![(HOST, 0, 1)]));
    assert_eq!(fixture.finish(load, true), Some(Completion::Loaded));
    assert_eq!(
        fixture.pin(2, 1, &[7]),
        Some(Completion::Pinned {
            blocks: vec![to],
            host: 0
        })
    );
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: Vec::new() })
    );

    // Nothing to load: the request itself is responded to.
    let none = Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 2,
        keys: vec![key(9)],
    };
    assert_eq!(fixture.ask(none), Some(Completion::Loaded));
}

/// A store copies a key from a region of the group's own: an epoch of another layout holds the
/// key in its own region of the same device, valid in the same memory, which the group's workers
/// do not map, so the store leaves the key to the epoch whose region holds it.
#[test]
fn a_store_reads_no_block_of_another_layout_s_region() {
    let mut fixture = Fixture::new();
    let unit = fixture.cached(1, 7);
    let other = fixture.pool.open_region(
        "units of another layout",
        Tier::Device,
        0,
        (64, 64),
        1,
        4,
        5,
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );

    let store = |group| Request::Store {
        group,
        keys: vec![key(7)],
        tier: Tier::Host,
    };
    let across = fixture.submit((2, 0), store(GroupId(0)));
    assert_eq!(
        fixture.response(across),
        Some(Completion::Stored { keys: Vec::new() })
    );

    let same = fixture.submit(QUEUE, store(PREFILL));
    let Some(Completion::Copy { from, .. }) = fixture.response(same) else {
        panic!("no copy")
    };
    assert_eq!(from, vec![(UNITS, unit, 1)]);
}

/// A `Listing` states a group as holding a key's device copy only when the group may pin it: in
/// the group's own region, valid in the memory the group reads it in. Two epochs of different
/// layouts on one device each keep blocks in a region of their own, valid in the same memory;
/// neither session's listing states the other's block as a device copy of its groups, which
/// could neither pin it nor evict it by their orders.
#[test]
fn a_listing_states_no_group_holding_a_block_of_another_layout_s_region() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    // The other layout's KV units, over a memory space of its own on the same device.
    fixture.pool.grant(8, 0, 1 << 20);
    let other = fixture.pool.open_region(
        "units of another layout",
        Tier::Device,
        8,
        (64, 64),
        1,
        4,
        5,
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );

    // The other epoch commits a block of its own in its region, on the prefill group's memory.
    let queue = (2, 0);
    let owner = OwnerId(1);
    let asks = [
        Request::Attach {
            owner,
            group: GroupId(0),
        },
        Request::Allocate {
            owner,
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        },
        Request::Commit {
            owner,
            class: KV,
            at: 0,
            key: key(8),
            tokens: 64,
            after: Vec::new(),
        },
    ];
    let numbers: Vec<RequestId> = asks
        .into_iter()
        .map(|request| fixture.submit(queue, request))
        .collect();
    let committed = numbers.last().copied().unwrap();
    assert_eq!(fixture.response(committed), Some(Completion::Committed));

    // Each session lists its own block as held by its group and the other's as no device copy:
    // with no host copy, not at all.
    let held = |listing: Vec<(Key, u8, u16, u8, Groups, Groups)>| -> Vec<(Key, u8, Groups)> {
        let listed = listing.into_iter();
        listed
            .map(|(key, _, _, tiers, held, _)| (key, tiers, held))
            .collect()
    };
    assert_eq!(held(fixture.listing()), [(key(7), 1, PREFILL.bit())]);
    let listed = fixture.submit(queue, Request::List);
    let Some(Completion::Listing { keys }) = fixture.response(listed) else {
        panic!("no listing")
    };
    assert_eq!(held(keys), [(key(8), 1, 1)]);
}

#[test]
fn a_key_that_gained_a_copy_before_the_finish_keeps_it() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    let first = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Tier::Host,
        },
    );
    let second = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Tier::Host,
        },
    );
    assert_eq!(fixture.free(HOST), 0);

    // R4: the second host block is released.
    assert_eq!(
        fixture.finish(first, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(
        fixture.finish(second, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(fixture.free(HOST), 1);

    // R4 for a load: two owners load the key at once; the second block stays private.
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: vec![key(7)] })
    );
    fixture.attach(2, PREFILL);
    fixture.attach(3, PREFILL);
    let load = |owner| Request::Load {
        owner: OwnerId(owner),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let (one, two) = (
        fixture.submit(QUEUE, load(2)),
        fixture.submit(QUEUE, load(3)),
    );
    assert_eq!(fixture.finish(one, true), Some(Completion::Loaded));
    assert_eq!(fixture.finish(two, true), Some(Completion::Duplicate));
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (2, 0, 0));
    assert_eq!(fixture.detach(3, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
}

#[test]
fn a_trajectory_is_saved_from_the_slot_and_restored_into_it() {
    let mut fixture = Fixture::new();
    let slot = fixture.attach(1, PREFILL);
    let save = fixture.submit(
        QUEUE,
        Request::Save {
            owner: OwnerId(1),
            key: key(5),
            units: 3,
        },
    );
    let Some(Completion::Copy { from, to, .. }) = fixture.response(save) else {
        panic!("no copy")
    };
    assert_eq!(
        (from, to.clone()),
        (vec![(1, slot, 1)], vec![(LATENTS, 0, 3)])
    );

    // R1: one save or restore of a slot at a time. The owner may leave meanwhile.
    assert_eq!(
        fixture.ask(Request::Restore {
            owner: OwnerId(1),
            key: key(5)
        }),
        Some(Completion::Refused { cause: Cause::Copy })
    );
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(1), 1);
    assert_eq!(fixture.finish(save, true), Some(Completion::Saved));
    assert_eq!(fixture.free(1), 2);

    let slot = fixture.attach(2, DECODE);
    let restore = fixture.submit(
        QUEUE,
        Request::Restore {
            owner: OwnerId(2),
            key: key(5),
        },
    );
    let Some(Completion::Copy { from, to: into, .. }) = fixture.response(restore) else {
        panic!("no copy")
    };
    assert_eq!((from, into), (to, vec![(2, slot, 1)]));
    assert_eq!(fixture.finish(restore, true), Some(Completion::Restored));
    assert_eq!(
        fixture.ask(Request::Restore {
            owner: OwnerId(2),
            key: key(6)
        }),
        Some(Completion::Refused { cause: Cause::Key })
    );
}

#[test]
fn a_product_is_one_run_on_every_backing_rank() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let request = Request::Allocate {
        owner: OwnerId(1),
        class: PRODUCT,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(5, 0, 3), (6, 0, 3)],
        evicted: Vec::new(),
    };
    assert_eq!(fixture.ask(request), Some(allocated));

    // All or none across the ranks.
    let more = Request::Allocate {
        owner: OwnerId(1),
        class: PRODUCT,
        at: 1,
        count: 1,
        units: 2,
    };
    assert_eq!(fixture.ask(more), Some(Completion::Full { region: 5 }));
    assert_eq!((fixture.free(5), fixture.free(6)), (1, 1));
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!((fixture.free(5), fixture.free(6)), (4, 4));
}

#[test]
fn an_encoder_output_is_stored_whole_onto_one_rank_s_part() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);

    // An output of three units of the first rank's product buffer: 768 bytes, committed.
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: ENCODER,
        at: 0,
        count: 1,
        units: 3,
    };
    assert!(matches!(
        fixture.ask(allocate),
        Some(Completion::Allocated { runs, .. }) if runs == [(5, 0, 3)]
    ));
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: ENCODER,
        at: 0,
        key: key(8),
        tokens: 0,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(commit), Some(Completion::Committed));

    // Its host copy takes the six host units whose part on the rank holds 768 bytes, not the
    // three whose bytes over both ranks do.
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(8)],
            tier: Tier::Host,
        },
    );
    let Some(Completion::Copy { from, to, .. }) = fixture.response(store) else {
        panic!("no copy")
    };
    assert_eq!((from, to), (vec![(5, 0, 3)], vec![(ENCODERS, 0, 6)]));
    assert_eq!(
        fixture.finish(store, true),
        Some(Completion::Stored { keys: Vec::new() })
    );

    // Loaded back, the device block holds what the rank's part holds: three product units.
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(8)] }),
        Some(Completion::Evicted { keys: vec![key(8)] })
    );
    fixture.attach(2, PREFILL);
    let load = Request::Load {
        owner: OwnerId(2),
        class: ENCODER,
        at: 0,
        keys: vec![key(8)],
    };
    let Some(Completion::Copy { from, to, .. }) = fixture.ask(load) else {
        panic!("no copy")
    };
    assert_eq!((from, to), (vec![(ENCODERS, 0, 6)], vec![(5, 0, 3)]));
}

#[test]
fn a_trajectory_saved_under_one_layout_is_restored_under_another_through_the_manifest() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let save = fixture.submit(
        QUEUE,
        Request::Save {
            owner: OwnerId(1),
            key: key(5),
            units: 3,
        },
    );
    assert_eq!(fixture.finish(save, true), Some(Completion::Saved));

    // A session of another parallel configuration, the same tensors in another encoding, and
    // one whose trajectories are other tensors; each group's slot rows are the decode group's.
    let group = || {
        let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
        (GroupId(0), group(0, 2, regions, PART))
    };
    let (other, unlike) = ((2, 0), (3, 0));
    fixture
        .pool
        .open(2, 2, false, laid_out([9; 32]), vec![group()]);
    let (mut classes, trajectory) = laid_out([9; 32]);
    classes[usize::from(TRAJECTORY)].tensors = [7; 32];
    fixture
        .pool
        .open(3, 3, false, (classes, trajectory), vec![group()]);

    let restore = |owner| Request::Restore {
        owner: OwnerId(owner),
        key: key(5),
    };
    for queue in [QUEUE, other, unlike] {
        fixture.submit(
            queue,
            Request::Attach {
                owner: OwnerId(4),
                group: GroupId(0),
            },
        );
    }

    // The layout that saved it copies its bytes as they are; the other names both encodings.
    let same = fixture.submit(QUEUE, restore(4));
    assert!(matches!(
        fixture.response(same),
        Some(Completion::Copy {
            encodings: None,
            ..
        })
    ));
    let across = fixture.submit(other, restore(4));
    let Some(Completion::Copy {
        from, encodings, ..
    }) = fixture.response(across)
    else {
        panic!("no copy")
    };
    assert_eq!(
        (from, encodings),
        (vec![(LATENTS, 0, 3)], Some(([0; 32], [9; 32])))
    );
    let id = fixture.submit(
        other,
        Request::Finish {
            copy: across,
            ok: true,
            after: Vec::new(),
        },
    );
    assert_eq!(fixture.response(id), Some(Completion::Restored));

    // R1: other tensors are refused, and the scheduler takes the refusal as a miss.
    let refused = fixture.submit(unlike, restore(4));
    assert_eq!(
        fixture.response(refused),
        Some(Completion::Refused {
            cause: Cause::Class
        })
    );
}

#[test]
fn a_load_names_the_encoding_of_the_host_copies_it_reads() {
    let mut fixture = Fixture::new();
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        laid_out([9; 32]),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let other = (2, 0);

    // Key 7 stored by the serving layout, key 8 by the other one, each from a block it committed.
    fixture.cached(1, 7);
    for request in [
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        },
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(8),
            tokens: 64,
            after: Vec::new(),
        },
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    ] {
        fixture.submit(other, request);
    }
    for (queue, name, group) in [(QUEUE, 7, PREFILL), (other, 8, GroupId(0))] {
        let store = fixture.submit(
            queue,
            Request::Store {
                group,
                keys: vec![key(name)],
                tier: Tier::Host,
            },
        );
        fixture.response(store);
        let id = fixture.submit(
            queue,
            Request::Finish {
                copy: store,
                ok: true,
                after: Vec::new(),
            },
        );
        fixture.response(id);
    }
    assert_eq!(
        fixture.ask(Request::Evict {
            keys: vec![key(7), key(8)]
        }),
        Some(Completion::Evicted {
            keys: vec![key(7), key(8)]
        })
    );

    // One copy names one pair of encodings: the leading keys written in the first one's.
    fixture.attach(2, PREFILL);
    let load = |keys: Vec<Key>| Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys,
    };
    let Some(Completion::Copy {
        keys, encodings, ..
    }) = fixture.ask(load(vec![key(7), key(8)]))
    else {
        panic!("no copy")
    };
    assert_eq!((keys, encodings), (vec![key(7)], None));

    let Some(Completion::Copy {
        keys, encodings, ..
    }) = fixture.ask(Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 1,
        keys: vec![key(8)],
    })
    else {
        panic!("no copy")
    };
    assert_eq!((keys, encodings), (vec![key(8)], Some(([9; 32], [0; 32]))));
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
        transport: scheduling::kv::Transport::Nixl,
        trace: 0,
    }
}

#[test]
fn a_lend_takes_effect_at_its_stamps_and_its_return_releases_the_owner() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);

    // R3: the lend waits for the batches that may still write the owner's blocks.
    let lend = fixture.submit(
        QUEUE,
        Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: vec![(PREFILL, 2)],
        },
    );
    assert_eq!(fixture.response(lend), None);
    // A lent owner takes no other request.
    assert_eq!(
        fixture.release(1, 0, 1, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Owner
        })
    );
    fixture.pool.advance(SERVING, PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(lend), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before - 2, "the lent blocks stay");

    // The importer's return releases the owner as a detach does.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
    assert!(
        !fixture.pool.give_back(SERVING, OwnerId(1)),
        "a lend ends once"
    );
}

#[test]
fn a_lend_whose_lease_passes_releases_its_owner() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    fixture.pool.tick(100);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 50,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert_eq!(fixture.pool.next_deadline(), Some(150));

    fixture.pool.tick(149);
    assert_eq!(fixture.free(UNITS), before - 1);
    fixture.pool.tick(150);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
    assert_eq!(fixture.pool.next_deadline(), None);
}

#[test]
fn an_import_fills_blocks_of_its_own_from_the_lent_ones_which_it_holds_until_its_task_ends() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    let lent = fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);

    // The import takes two blocks and a task fills them from the lent ones.
    let id = fixture.submit(QUEUE, import(2, 0, 2, 1));
    assert_eq!(fixture.pool.started(), [(QUEUE, id)]);
    assert_eq!(fixture.free(UNITS), before - 4);
    let work = fixture.pool.import_work((QUEUE, id)).unwrap();
    let region = fixture.pool.region_name(UNITS).to_owned();
    let name = |unit: u32| vec![(region.clone(), unit, 1)];
    let written: Vec<u32> = work.pages.iter().map(|(.., to, _)| to[0].1).collect();
    assert_eq!(
        work.pages,
        [
            (KV, 0, name(written[0]), name(lent[0])),
            (KV, 1, name(written[1]), name(lent[1])),
        ]
    );
    assert_eq!(work.lender_memory.as_deref(), Some("prefill"));
    assert_eq!(work.memory, "decode");
    // The importing owner takes no other request meanwhile.
    assert_eq!(
        fixture.release(2, 0, 1, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Owner
        })
    );

    // R9: the lend ends with the task, and the lent blocks outlive it until the task ends.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 4);
    fixture.pool.ended((QUEUE, id), true);
    fixture.checked();
    let runs = written.iter().map(|unit| (UNITS, *unit, 1)).collect();
    assert_eq!(
        fixture.response(id),
        Some(Completion::Imported {
            runs,
            evicted: Vec::new()
        })
    );
    assert_eq!(fixture.free(UNITS), before - 2);
    assert_eq!(fixture.release(2, 0, 2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before);
}

/// An import naming two classes of different block sizes in the same region (such as 1-unit KV
/// blocks and multi-unit recurrent state blocks) must verify contiguous room for every size and
/// allocate larger blocks first so small blocks never fragment a multi-unit run or produce empty
/// runs.
#[test]
fn an_import_with_multiple_block_sizes_in_one_region_checks_and_packs_all_sizes() {
    const STATE: u8 = 4;
    let mut pool = BufferPool::new((1_000, 1_000));
    for space in 0..8 {
        pool.grant(space, 0, 1 << 20);
    }
    // 10 units total: lender uses 1 KV (1 unit) + 1 state (4 units) = 5 units, leaving 5 free
    // units for the importer (exact fit: 1 unit + 4 contiguous units).
    assert_eq!(
        pool.open_region("units", Tier::Device, 0, (64, 64), 1, 10, 11),
        UNITS
    );
    pool.open_region("prefill rows", Tier::Device, 1, (8, 8), 1, 2, 3);
    pool.open_region("decode rows", Tier::Device, 2, (8, 8), 1, 2, 3);
    let mut reserved = Memories::NONE;
    for memory in [("prefill".to_owned(), None), ("decode".to_owned(), None)] {
        pool.number_memory(memory, &mut reserved);
    }
    let (mut cls, traj) = classes();
    cls.push(Class {
        units: 4,
        host: None,
        tensors: [STATE + 1; 32],
        encoding: [0; 32],
    });
    let regions = || vec![vec![UNITS], Vec::new(), Vec::new(), Vec::new(), vec![UNITS]];
    pool.open(
        SERVING,
        1,
        false,
        (cls, traj),
        vec![
            (PREFILL, Group::new(0, 1, regions())),
            (DECODE, Group::new(1, 2, regions())),
        ],
    );

    let mut number = 0_u64;
    let mut ask = |pool: &mut BufferPool, request| {
        number += 1;
        let id = RequestId(number);
        pool.take(QUEUE, id, request);
        pool.check().unwrap();
        let completion = pool
            .completions()
            .into_iter()
            .find(|(queue, done, _)| *queue == QUEUE && *done == id)
            .map(|(.., completion)| completion);
        (id, completion)
    };

    assert!(matches!(
        ask(
            &mut pool,
            Request::Attach {
                owner: OwnerId(1),
                group: PREFILL
            }
        )
        .1,
        Some(Completion::Attached { .. })
    ));
    assert!(matches!(
        ask(
            &mut pool,
            Request::Allocate {
                owner: OwnerId(1),
                class: KV,
                at: 0,
                count: 1,
                units: 0,
            }
        )
        .1,
        Some(Completion::Allocated { .. })
    ));
    assert!(matches!(
        ask(
            &mut pool,
            Request::Allocate {
                owner: OwnerId(1),
                class: STATE,
                at: 0,
                count: 1,
                units: 0,
            }
        )
        .1,
        Some(Completion::Allocated { .. })
    ));
    assert_eq!(
        ask(
            &mut pool,
            Request::Lend {
                owner: OwnerId(1),
                lease: 1_000,
                after: Vec::new(),
            }
        )
        .1,
        Some(Completion::Done)
    );
    assert!(matches!(
        ask(
            &mut pool,
            Request::Attach {
                owner: OwnerId(2),
                group: DECODE
            }
        )
        .1,
        Some(Completion::Attached { .. })
    ));

    // Import 1-unit KV class FIRST and 4-unit STATE class SECOND into the remaining 5 units.
    // A naive single-size room check or small-first allocation would fail or emit empty runs.
    let (id, immediate) = ask(
        &mut pool,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 1), (STATE, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: SERVING,
                owner: OwnerId(1),
            },
            push: false,
            transport: scheduling::kv::Transport::Nixl,
            trace: 0,
        },
    );
    assert_eq!(immediate, None);
    assert_eq!(pool.started(), [(QUEUE, id)]);
    let work = pool.import_work((QUEUE, id)).unwrap();
    assert_eq!(work.pages.len(), 2);
    assert_eq!(work.pages[0].0, KV);
    assert_eq!(work.pages[0].2.len(), 1);
    assert_eq!(work.pages[0].2[0].2, 1);
    assert_eq!(work.pages[1].0, STATE);
    assert_eq!(work.pages[1].2.len(), 1);
    assert_eq!(work.pages[1].2[0].2, 4);

    // A second import with only 0 free units left returns `Full` rather than emitting empty runs.
    assert!(matches!(
        ask(
            &mut pool,
            Request::Attach {
                owner: OwnerId(3),
                group: DECODE
            }
        )
        .1,
        Some(Completion::Attached { .. })
    ));
    let (_, full) = ask(
        &mut pool,
        Request::Import {
            owner: OwnerId(3),
            tables: vec![(KV, 0, 1), (STATE, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: SERVING,
                owner: OwnerId(1),
            },
            push: false,
            transport: scheduling::kv::Transport::Nixl,
            trace: 0,
        },
    );
    assert_eq!(full, Some(Completion::Full { region: UNITS }));
}

/// A handoff's span is its import's task's: it begins as the task starts and ends as it ends,
/// naming the request's trace id and the bytes the task writes into the importer's memory.
#[test]
fn an_import_spans_its_handoff_with_the_bytes_it_writes() {
    // A trace id no other test of the process names: the rings are the process's.
    const TRACE: u64 = 0x5eed_1e9d;
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);

    let traced = Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 0, 2)],
        lender: lender(SERVING, 1),
        push: false,
        transport: scheduling::kv::Transport::Nixl,
        trace: TRACE,
    };
    let id = fixture.submit(QUEUE, traced);
    fixture.pool.ended((QUEUE, id), true);

    let spans: Vec<service::span::Span> = service::span::spans(&service::span::records())
        .into_iter()
        .filter(|span| span.request == Some(TRACE))
        .collect();
    assert_eq!(spans.len(), 1);
    assert_eq!(
        spans[0].name,
        service::span::Name::Stage("handoff".to_owned())
    );
    assert_eq!(spans[0].process, service::span::Process::Storage);
    // Two blocks of one 64-byte unit each.
    assert_eq!(spans[0].bytes, Some(128));
    assert!(spans[0].start <= spans[0].end);
}

#[test]
fn an_import_without_a_standing_lend_or_of_taken_positions_changes_nothing() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    fixture.attach(2, DECODE);
    fixture.allocate(2, 0, 1);

    // No lend stands: the import fails at once, taking nothing.
    assert_eq!(fixture.ask(import(2, 1, 1, 1)), Some(Completion::Failed));
    assert_eq!(fixture.pool.started(), Vec::new());
    // R1: a position the owner holds already.
    assert_eq!(
        fixture.ask(import(2, 0, 1, 1)),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );

    // A lend that holds no page at a position is no source for it.
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    assert_eq!(fixture.ask(import(2, 1, 1, 1)), Some(Completion::Failed));

    // A failed task of a lend of another host releases the blocks it took.
    let id = fixture.submit(
        QUEUE,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 1, 1)],
            lender: Lender {
                endpoint: Some("lender:1".into()),
                session: SERVING,
                owner: OwnerId(1),
            },
            push: true,
            transport: scheduling::kv::Transport::Nixl,
            trace: 0,
        },
    );
    assert_eq!(fixture.free(UNITS), before - 3);
    fixture.pool.ended((QUEUE, id), false);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Failed));
    assert_eq!(fixture.free(UNITS), before - 2);
}

#[test]
fn a_borrow_holds_the_lent_blocks_until_its_peer_releases_them() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    let lent = fixture.allocate(1, 0, 2);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));

    let (memory, blocks) = fixture.pool.borrow(7, SERVING, OwnerId(1)).unwrap();
    assert_eq!(memory, "prefill");
    let region = fixture.pool.region_name(UNITS).to_owned();
    assert_eq!(
        blocks,
        [
            (KV, 0, vec![(region.clone(), lent[0], 1)]),
            (KV, 1, vec![(region, lent[1], 1)])
        ]
    );
    assert_eq!(fixture.pool.borrow(7, SERVING, OwnerId(9)), None);

    // The lend's end leaves the borrowed blocks held, until the peer lets them go.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 2);
    assert!(fixture.pool.release_borrows(7, None));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before);
}

/// Two replicas that each take prefills and decodes, one KV unit each, and two requests passed
/// off across them (D8 of `specs/kv-data-plane.md` §2): each prefill's lend holds its replica's
/// only unit, so each continuation's import, which reserves the decode's blocks only once the
/// lend it reads stands, finds no room on its replica, and asked again it still finds none: a
/// wait across the two replicas that neither replica's admission sees. The lends' leases end
/// it: once they pass, both units are free, each import fails for want of a standing lend, and
/// each continuation's own admission takes its replica's unit to compute its prompt.
#[test]
fn imports_across_two_replicas_that_wait_on_each_other_s_lends_end_with_the_leases() {
    /// Submits `request` on `queue` and returns its completion.
    fn asked(fixture: &mut Fixture, queue: (u32, u16), request: Request) -> Option<Completion> {
        let id = fixture.submit(queue, request);
        fixture.response(id)
    }

    /// The import, by the continuation of a request whose prefill ran on the replica of session
    /// `from`, of the one page that replica's prefill lent, pushed into a block of its own.
    fn crossing(from: u32) -> Request {
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 1)],
            lender: lender(from, 1),
            push: true,
            transport: scheduling::kv::Transport::Nixl,
            trace: 0,
        }
    }

    // Each replica is a session of its own: one group over a memory of its own, whose KV blocks
    // are taken from a region of one unit.
    let mut fixture = Fixture::new();
    let mut replicas = Vec::new();
    for (session, space, memory, slots) in [(2, 8, 0, 1), (3, 9, 1, 2)] {
        fixture.pool.grant(space, 0, 1 << 20);
        let name = format!("units of replica {session}");
        let units = fixture
            .pool
            .open_region(&name, Tier::Device, space, (64, 64), 1, 1, 2);
        let regions = vec![vec![units], Vec::new(), vec![5, 6], vec![5]];
        fixture.pool.open(
            session,
            u64::from(session),
            false,
            classes(),
            vec![(GroupId(0), group(memory, slots, regions, PART))],
        );
        replicas.push(((session, 0), units));
    }
    fixture.checked();
    let [(one, units_one), (two, units_two)] = replicas[..] else {
        unreachable!("two replicas")
    };

    // Each replica's prefill (owner 1) computes its request's prompt into the replica's only
    // unit and lends it for 50; owner 2 is the continuation of the other replica's request.
    fixture.pool.tick(100);
    for queue in [one, two] {
        let attach = |owner| Request::Attach {
            owner: OwnerId(owner),
            group: GroupId(0),
        };
        assert!(matches!(
            asked(&mut fixture, queue, attach(1)),
            Some(Completion::Attached { .. })
        ));
        let allocate = Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        };
        assert!(matches!(
            asked(&mut fixture, queue, allocate),
            Some(Completion::Allocated { .. })
        ));
        let lend = Request::Lend {
            owner: OwnerId(1),
            lease: 50,
            after: Vec::new(),
        };
        assert_eq!(asked(&mut fixture, queue, lend), Some(Completion::Done));
        assert!(matches!(
            asked(&mut fixture, queue, attach(2)),
            Some(Completion::Attached { .. })
        ));
    }

    // Each continuation's import finds its replica's only unit lent to the other's: it takes
    // nothing and starts no task, and its admission returns it to the queue. Asked again before
    // the leases pass, it finds no room still.
    for now in [100, 149] {
        fixture.pool.tick(now);
        fixture.checked();
        let full = |region| Some(Completion::Full { region });
        assert_eq!(asked(&mut fixture, one, crossing(3)), full(units_one));
        assert_eq!(asked(&mut fixture, two, crossing(2)), full(units_two));
        assert_eq!(fixture.pool.started(), Vec::new());
        assert_eq!((fixture.free(units_one), fixture.free(units_two)), (0, 0));
    }

    // The leases pass: each lend releases its owner, as a `Detach` would, and frees its unit.
    fixture.pool.tick(150);
    fixture.checked();
    assert_eq!((fixture.free(units_one), fixture.free(units_two)), (1, 1));

    // No lend stands: each import fails at once, taking nothing, and the continuation's own
    // admission takes its replica's unit, into which it computes its prompt.
    for (queue, from, units) in [(one, 3, units_one), (two, 2, units_two)] {
        assert_eq!(
            asked(&mut fixture, queue, crossing(from)),
            Some(Completion::Failed)
        );
        let allocate = Request::Allocate {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        };
        assert!(matches!(
            asked(&mut fixture, queue, allocate),
            Some(Completion::Allocated { .. })
        ));
        assert_eq!(fixture.free(units), 0);
    }
}

#[test]
fn a_prefetch_brings_the_leading_keys_into_the_host_tier_by_its_deadline() {
    let mut fixture = Fixture::new();
    let keys = vec![key(1), key(2), key(3)];
    let request = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys,
        deadline: 50,
    };
    let id = fixture.submit(QUEUE, request);

    // The host pool has two units: the task is for the first two keys.
    assert_eq!(fixture.pool.started(), [(QUEUE, id)]);
    assert_eq!(fixture.pool.work((QUEUE, id)).len(), 2);
    fixture.pool.done((QUEUE, id), 64);
    fixture.checked();
    assert_eq!(fixture.listing(), [(key(1), KV, 64, 0b010, 0, 0b11)]);

    // At the deadline the request is responded to with what was found; R9: the
    // block of the second key stays held until the task has ended.
    fixture.pool.tick(50);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Prefetched {
            found: 1,
            evicted: Vec::new()
        })
    );
    assert_eq!(fixture.pool.stopped(), [(QUEUE, id)]);
    assert_eq!(fixture.free(HOST), 0);
    fixture.pool.done((QUEUE, id), 64);
    fixture.checked();
    assert_eq!((fixture.free(HOST), fixture.listing().len()), (1, 1));

    // A key that is on the host counts as found without a task.
    let again = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys: vec![key(1)],
        deadline: 90,
    };
    assert_eq!(
        fixture.ask(again),
        Some(Completion::Prefetched {
            found: 1,
            evicted: Vec::new()
        })
    );
}

/// M1 of the data plane's model (`tools/verification/data-plane`): a get by key from the remote
/// store returns the object's content or fails, and a key whose get failed (its object evicted by
/// the master, or the connector lost) is not cached: the prefetch is responded to without it and its
/// host unit is free again, so the decode computes the page.
#[test]
fn a_prefetch_whose_remote_get_failed_caches_nothing_and_frees_its_unit() {
    let mut fixture = Fixture::new();
    let request = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys: vec![key(1), key(2)],
        deadline: 50,
    };
    let id = fixture.submit(QUEUE, request);
    assert_eq!(fixture.pool.work((QUEUE, id)).len(), 2);

    // The first key's get succeeds; the task then ends failed before the second's.
    fixture.pool.done((QUEUE, id), 64);
    fixture.pool.ended((QUEUE, id), false);
    fixture.checked();

    assert_eq!(
        fixture.response(id),
        Some(Completion::Prefetched {
            found: 1,
            evicted: Vec::new()
        })
    );
    assert_eq!(fixture.listing(), [(key(1), KV, 64, 0b010, 0, 0b11)]);
    assert_eq!(fixture.free(HOST), 1);
}

#[test]
fn tasks_past_their_deadlines_at_one_tick_are_responded_to_in_the_order_of_their_deadlines() {
    // Eight prefetches of one key each, the later submitted with the earlier
    // deadline, all past their deadlines at one tick: the pool responds and
    // stops them in the order of their deadlines, whatever order its tables
    // keep them in, so a replay of its inputs produces the same completions.
    let mut fixture = Fixture::with_host_units(8);
    let ids: Vec<RequestId> = (0..8u64)
        .map(|index| {
            fixture.submit(
                QUEUE,
                Request::Prefetch {
                    group: PREFILL,
                    class: KV,
                    units: 0,
                    keys: vec![key(10 + index as u8)],
                    deadline: 80 - 10 * index,
                },
            )
        })
        .collect();
    assert_eq!(fixture.pool.started().len(), 8);

    fixture.pool.tick(100);
    fixture.checked();
    let responded: Vec<RequestId> = fixture
        .pool
        .completions()
        .into_iter()
        .map(|(_, request, completion)| {
            assert_eq!(
                completion,
                Completion::Prefetched {
                    found: 0,
                    evicted: Vec::new()
                }
            );
            request
        })
        .collect();
    let by_deadline: Vec<RequestId> = ids.iter().rev().copied().collect();
    assert_eq!(responded, by_deadline);
    let stopped: Vec<RequestId> = fixture
        .pool
        .stopped()
        .into_iter()
        .map(|(_, request)| request)
        .collect();
    assert_eq!(stopped, by_deadline);
}

#[test]
fn a_prefetch_into_a_full_host_tier_evicts_in_the_order_and_names_what_it_evicted() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.cached(2, 2);
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(1), key(2)],
            tier: Tier::Host,
        },
    );
    assert_eq!(
        fixture.finish(store, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(fixture.free(HOST), 0);

    // The host pool's two units hold the two copies; the queue pair's order
    // there names one of them.
    fixture.ask(Request::Victims {
        region: HOST,
        keys: vec![key(2)],
    });
    let prefetch = Request::Prefetch {
        group: PREFILL,
        class: KV,
        units: 0,
        keys: vec![key(5), key(6)],
        deadline: 50,
    };
    let id = fixture.submit(QUEUE, prefetch);

    // The order makes room for the first key only.
    assert_eq!(fixture.pool.started(), [(QUEUE, id)]);
    assert_eq!(fixture.pool.work((QUEUE, id)).len(), 1);
    fixture.pool.done((QUEUE, id), 64);
    fixture.checked();
    assert_eq!(
        fixture.response(id),
        Some(Completion::Prefetched {
            found: 1,
            evicted: vec![key(2)]
        })
    );
    // The listing states the installed order's key first; the tiers are read by key.
    let mut host: Vec<(Key, u8)> = fixture
        .listing()
        .into_iter()
        .map(|(key, _, _, tiers, _, _)| (key, tiers & 0b010))
        .collect();
    host.sort_unstable();
    assert_eq!(host, [(key(1), 0b010), (key(2), 0), (key(5), 0b010)]);
}

#[test]
fn a_store_to_the_remote_store_is_responded_to_when_the_connector_has_put_the_keys() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Tier::Host,
        },
    );
    fixture.finish(store, true);

    let put = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7), key(9)],
            tier: Tier::Remote,
        },
    );
    assert_eq!(fixture.response(put), None);
    assert_eq!(
        fixture.pool.work((QUEUE, put)),
        [(
            Some(key(7)),
            vec![(HOST, 0, 1)],
            vec![(HOST, 0, 1)],
            Validity::In(PART),
            Memories::NONE
        )]
    );
    fixture.pool.done((QUEUE, put), 0);
    fixture.checked();
    assert_eq!(
        fixture.response(put),
        Some(Completion::Stored { keys: vec![key(7)] })
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b111, 0b01, 0b11)]);

    // Nothing left to put: responded at once.
    let again = Request::Store {
        group: PREFILL,
        keys: vec![key(7)],
        tier: Tier::Remote,
    };
    assert_eq!(
        fixture.ask(again),
        Some(Completion::Stored { keys: Vec::new() })
    );
}

#[test]
fn a_copy_made_on_trial_is_visible_to_its_epoch_alone_until_the_update_is_committed() {
    let mut fixture = Fixture::new();
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let trial = (2, 0);

    // The epoch on trial commits a block.
    fixture.submit(
        trial,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    fixture.submit(
        trial,
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        },
    );
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    let id = fixture.submit(trial, commit);
    assert_eq!(fixture.response(id), Some(Completion::Committed));

    // R8: the serving epoch neither lists nor pins it.
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.listing(), []);
    assert_eq!(
        fixture.pin(1, 0, &[7]),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 0
        })
    );

    fixture.pool.commit_update(2);
    assert_eq!(fixture.listing().len(), 1);
    assert!(
        matches!(fixture.pin(1, 0, &[7]), Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1)
    );
}

/// The replay's state of the pool names each owner and group under its
/// session's epoch, since sessions number their owners alike (an epoch's
/// target numbers its owners from 1 as the serving epoch does), states the
/// owners of open sessions alone, each epoch with its trial, and the epoch
/// on trial a cached copy is visible to alone (R8).
#[test]
fn a_state_names_each_owner_under_its_session_and_each_epoch_with_its_trial() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let trial = (2, 0);
    fixture.submit(
        trial,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    fixture.submit(
        trial,
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        },
    );
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    let id = fixture.submit(trial, commit);
    assert_eq!(fixture.response(id), Some(Completion::Committed));

    // Owner 1 of each open session, and of a session not open.
    let owners = [
        (QUEUE, OwnerId(1)),
        (trial, OwnerId(1)),
        ((3, 0), OwnerId(1)),
    ];
    let mut names = super::replay::SessionNames::default();
    names.update(&fixture.pool);
    let state = super::replay::stated(&fixture.pool, &names, &owners, 0);
    let named: Vec<&str> = state
        .lines()
        .filter(|line| line.starts_with("owner "))
        .collect();
    assert_eq!(named.len(), 2, "{state}");
    assert!(
        named[0].starts_with("owner e1.1 live e1.g0 slot="),
        "{state}"
    );
    assert!(
        named[1].starts_with("owner e2.1 live e2.g0 slot="),
        "{state}"
    );
    assert!(
        state.lines().any(|line| line == "epoch e1 open trial=no"),
        "{state}"
    );
    assert!(
        state.lines().any(|line| line == "epoch e2 open trial=yes"),
        "{state}"
    );
    let cached: Vec<&str> = state
        .lines()
        .filter(|line| line.starts_with("key "))
        .collect();
    assert_eq!(cached.len(), 1, "{state}");
    assert!(cached[0].ends_with(" vd=e2 vh=-"), "{state}");
}

/// A state in the model's terms states an owner's table of the class 0;
/// the units it holds in another class, as a draft model's cache pages
/// taken from the region of the class 0, are stated beside them (`# held`),
/// so that no unit of that region is neither free nor held in the record.
#[test]
fn a_state_marks_the_units_an_owner_holds_in_another_class() {
    let mut fixture = Fixture::new();
    // A session whose class 1 takes its blocks from the KV region.
    let class = |index: u8, units, host| Class {
        units,
        host,
        tensors: [index + 1; 32],
        encoding: [0; 32],
    };
    let classes = vec![
        class(KV, 1, Some((HOST, 1))),
        class(1, 1, None),
        class(2, 0, Some((LATENTS, 0))),
    ];
    let regions = vec![vec![UNITS], vec![UNITS], Vec::new()];
    fixture.pool.open(
        2,
        2,
        false,
        (classes, 2),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let queue = (2, 0);
    fixture.submit(
        queue,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let mut taken = Vec::new();
    for class in [KV, 1] {
        let id = fixture.submit(
            queue,
            Request::Allocate {
                owner: OwnerId(1),
                class,
                at: 0,
                count: 1,
                units: 0,
            },
        );
        let Some(Completion::Allocated { runs, .. }) = fixture.response(id) else {
            panic!("the allocation of the class {class} was refused");
        };
        taken.push(format!("{}:{}", runs[0].0, runs[0].1));
    }

    let mut names = super::replay::SessionNames::default();
    names.update(&fixture.pool);
    let state = super::replay::stated(&fixture.pool, &names, &[(queue, OwnerId(1))], 0);
    let marked = super::replay::classes(&fixture.pool, &names);
    let owner = state
        .lines()
        .find(|line| line.starts_with("owner e2.1 "))
        .unwrap();
    assert!(
        owner.ends_with(&format!(" p0=private:{}", taken[0])),
        "{state}"
    );
    assert!(!state.contains(&taken[1]), "{state}");
    assert_eq!(
        marked
            .lines()
            .filter(|line| line.starts_with("# held "))
            .collect::<Vec<_>>(),
        [format!("# held e2.1 class=1 {}", taken[1])],
        "{marked}"
    );
}

/// Two sessions of one engine epoch, as an engine and its parked standby
/// open, are two of the model's epochs: the second is named `e<epoch>-2`,
/// with its groups and owners under that name, and keeps the name when the
/// first closes, so that the standby's takeover reads as the end of the
/// first session alone.
#[test]
fn a_standby_session_of_one_epoch_keeps_a_name_of_its_own() {
    let mut fixture = Fixture::new();
    let mut names = super::replay::SessionNames::default();
    names.update(&fixture.pool);
    // The standby: the serving session's epoch, one group over the same
    // memory and KV region, with the decode group's slot rows.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        1,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, PART))],
    );
    names.update(&fixture.pool);
    let standby = (2, 0);
    fixture.submit(
        standby,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let owners = [(QUEUE, OwnerId(1)), (standby, OwnerId(1))];

    let layout = super::replay::layout(&fixture.pool, &names);
    assert!(layout.contains("layout group e1.g0 "), "{layout}");
    assert!(layout.contains("layout group e1-2.g0 "), "{layout}");
    let state = super::replay::stated(&fixture.pool, &names, &owners, 0);
    let standby_owner = |state: &str| {
        state
            .lines()
            .any(|line| line.starts_with("owner e1-2.1 live e1-2.g0 slot="))
    };
    assert!(standby_owner(&state), "{state}");
    assert!(
        state.lines().any(|line| line == "epoch e1 open trial=no"),
        "{state}"
    );
    assert!(
        state.lines().any(|line| line == "epoch e1-2 open trial=no"),
        "{state}"
    );

    // The serving engine's session ends; the standby's keeps its name.
    fixture.pool.end(SERVING);
    fixture.checked();
    names.update(&fixture.pool);
    let state = super::replay::stated(&fixture.pool, &names, &owners, 0);
    assert!(standby_owner(&state), "{state}");
    let epochs: Vec<&str> = state
        .lines()
        .filter(|line| line.starts_with("epoch "))
        .collect();
    assert_eq!(epochs, ["epoch e1-2 open trial=no"], "{state}");
}

#[test]
fn what_a_rolled_back_epoch_made_is_evicted() {
    let mut fixture = Fixture::new();
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let trial = (2, 0);
    fixture.submit(
        trial,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    fixture.submit(
        trial,
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 2,
            units: 0,
        },
    );
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    fixture.submit(trial, commit);
    assert_eq!(fixture.free(UNITS), 2);

    // The engine is gone: its owners are detached, what it committed stays.
    fixture.pool.close(2);
    fixture.checked();
    assert_eq!((fixture.free(UNITS), fixture.free(1)), (3, 2));
    fixture.pool.roll_back(2);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 4);
}

#[test]
fn a_lost_engine_s_stamps_count_as_reached_and_its_waiting_commits_are_dropped() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 2);
    fixture.commit(2, 0, 7, vec![(PREFILL, 9)]);
    fixture.release(2, 1, 1, vec![(PREFILL, 9)]);
    let clone = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 2,
            key: key(1),
        },
    );
    assert_eq!(fixture.free(UNITS), 0);

    fixture.pool.close(SERVING);
    fixture.checked();
    // Only what was committed before stays; a block whose last batch may
    // not have ended is never shared.
    assert_eq!(fixture.free(UNITS), 3);
    assert_eq!(fixture.pool.completions(), Vec::new());
    fixture
        .pool
        .take(QUEUE, RequestId(clone.0 + 1), Request::List);
    assert_eq!(fixture.pool.completions().len(), 1);
}

#[test]
fn a_resize_moves_free_units_between_a_region_and_the_quota() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 1);

    // A shrink never takes a private block, and a shared one only in the order.
    let shrink = Request::Resize {
        region: UNITS,
        units: 0,
    };
    assert_eq!(
        fixture.ask(shrink.clone()),
        Some(Completion::Resized {
            units: 2,
            evicted: Vec::new()
        })
    );
    fixture.ask(Request::Victims {
        region: UNITS,
        keys: vec![key(1)],
    });
    assert_eq!(
        fixture.ask(shrink),
        Some(Completion::Resized {
            units: 1,
            evicted: vec![key(1)]
        })
    );

    // Memory is released only where no region holds it: the shrunk units'
    // bytes can be withdrawn, the private block's cannot.
    assert!(!fixture.pool.withdraw(0, 128, 64));
    assert!(fixture.pool.withdraw(0, 192, 128));
    fixture.pool.grant(0, 192, 128);

    // R10: a region of another layout over the same memory grows only by
    // bytes that left this one.
    let other = fixture
        .pool
        .open_region("other layout", Tier::Device, 0, (128, 128), 0, 0, 2);
    let grow = Request::Resize {
        region: other,
        units: 2,
    };
    assert_eq!(
        fixture.ask(grow.clone()),
        Some(Completion::Resized {
            units: 1,
            evicted: Vec::new()
        })
    );
    // The first region gets back the two units whose bytes the other does not hold.
    let back = Request::Resize {
        region: UNITS,
        units: 4,
    };
    assert_eq!(
        fixture.ask(back),
        Some(Completion::Resized {
            units: 3,
            evicted: Vec::new()
        })
    );
    assert_eq!(
        fixture.ask(grow),
        Some(Completion::Resized {
            units: 1,
            evicted: Vec::new()
        })
    );
}

/// A shrink gives back the region's tail past the units it keeps, as the release of its tail
/// segments needs: a cached block of the order that lies there is evicted though units below it
/// are free, which stay, and `Tail` names the cached blocks there beforehand.
#[test]
fn a_shrink_gives_back_the_tail_where_a_cached_block_lies() {
    let mut fixture = Fixture::new();
    // Unit 1 and unit 4 hold cached blocks; units 2 and 3 are free.
    assert_eq!(fixture.cached(1, 1), 1);
    fixture.attach(2, PREFILL);
    assert_eq!(fixture.allocate(2, 0, 2), [2, 3]);
    assert_eq!(fixture.cached(3, 3), 4);
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    fixture.ask(Request::Victims {
        region: UNITS,
        keys: vec![key(1), key(3)],
    });

    // The two units kept are units 1 and 2: the tail from unit 3 on holds the block of key 3.
    let tail = Request::Tail {
        region: UNITS,
        units: 2,
    };
    assert_eq!(
        fixture.ask(tail.clone()),
        Some(Completion::Tail { keys: vec![key(3)] })
    );
    assert_eq!(
        fixture.ask(Request::Resize {
            region: UNITS,
            units: 2,
        }),
        Some(Completion::Resized {
            units: 2,
            evicted: vec![key(3)]
        })
    );
    assert_eq!(fixture.free(UNITS), 1);
    assert_eq!(
        fixture.ask(tail),
        Some(Completion::Tail { keys: Vec::new() })
    );

    // The tail's bytes left every region and can be withdrawn; unit 2's stay in the region.
    assert!(!fixture.pool.withdraw(0, 2 * 64, 64));
    assert!(fixture.pool.withdraw(0, 3 * 64, 2 * 64));
}

#[test]
fn a_move_s_hold_keeps_a_host_copy_until_it_is_released() {
    let mut fixture = Fixture::new();
    // Both host units hold a copy: of key 7, then of key 8.
    for (owner, name) in [(1, 7), (2, 8)] {
        fixture.cached(owner, name);
        let store = fixture.submit(
            QUEUE,
            Request::Store {
                group: PREFILL,
                keys: vec![key(name)],
                tier: Tier::Host,
            },
        );
        fixture.finish(store, true);
    }
    assert_eq!(fixture.pool.capacity(QUEUE, HOST), (0, 0, 2));

    // A key without a host copy is not held; one with a copy is, and a
    // hold is a holder: the copy is no longer evictable.
    let held = fixture.pool.hold(9, &[key(7), key(9)]);
    fixture.checked();
    assert_eq!(held, [(key(7), (HOST, 0, 1))]);
    assert_eq!(fixture.pool.capacity(QUEUE, HOST), (0, 0, 1));

    // A store that needs room evicts in the installed order and skips it.
    fixture.ask(Request::Victims {
        region: HOST,
        keys: vec![key(7), key(8)],
    });
    fixture.cached(3, 9);
    let store = Request::Store {
        group: PREFILL,
        keys: vec![key(9)],
        tier: Tier::Host,
    };
    let Some(Completion::Copy { evicted, .. }) = fixture.ask(store) else {
        panic!("no copy")
    };
    assert_eq!(evicted, [key(8)]);

    // The release ends every hold of the holder; a second finds none.
    assert!(fixture.pool.release_holds(9));
    fixture.checked();
    assert!(!fixture.pool.release_holds(9));
    assert_eq!(fixture.pool.capacity(QUEUE, HOST), (1, 0, 1));
}

/// A `Replicate` of the block at `at` of an owner's table of a class, read
/// from its run in region `from`, into the memories `group` reads it in.
fn replicate(
    owner: u64,
    class: u8,
    at: u32,
    from: u8,
    group: GroupId,
    after: Vec<(GroupId, u64)>,
) -> Request {
    Request::Replicate {
        owner: OwnerId(owner),
        class,
        at,
        from,
        group,
        after,
    }
}

#[test]
fn a_crossing_waits_for_its_stamps_and_its_task_and_makes_the_block_valid_where_the_group_reads_it()
{
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];

    // R3: nothing is copied while a batch that may write the block has not ended, and the
    // owner is not lent meanwhile.
    let crossing = fixture.submit(
        QUEUE,
        replicate(1, KV, 0, UNITS, DECODE, vec![(PREFILL, 1)]),
    );
    assert_eq!(fixture.response(crossing), None);
    assert_eq!(fixture.pool.started(), Vec::new());
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    let refused = Some(Completion::Refused { cause: Cause::Copy });
    assert_eq!(fixture.ask(lend.clone()), refused);

    // R1: one crossing of a position into a group at a time.
    let again = replicate(1, KV, 0, UNITS, DECODE, Vec::new());
    let position = Some(Completion::Refused {
        cause: Cause::Position,
    });
    assert_eq!(fixture.ask(again), position);

    // Due, a task copies the block from the prefill group's memory into the decode group's.
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.pool.started(), [(QUEUE, crossing)]);
    let run = vec![(UNITS, unit, 1)];
    assert_eq!(
        fixture.pool.work((QUEUE, crossing)),
        [(
            None,
            run.clone(),
            run.clone(),
            Validity::In(Memories::one(0)),
            Memories::one(1)
        )]
    );
    assert_eq!(fixture.ask(lend), refused);
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let replicated = Some(Completion::Replicated {
        runs: run.clone(),
        evicted: Vec::new(),
    });
    assert_eq!(fixture.response(crossing), replicated);

    // R5: a crossing into memory that holds the block is responded to at once.
    for group in [DECODE, PREFILL] {
        let again = replicate(1, KV, 0, UNITS, group, vec![(PREFILL, 2)]);
        assert_eq!(fixture.ask(again), replicated);
    }
    assert!(!fixture.pool.deferred());

    // Both groups' memories hold the block: shared, its device copy is listed for both.
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, 0b11, 0)]);
}

#[test]
fn a_crossing_that_names_what_does_not_fit_is_refused_and_changes_nothing() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 1);
    let refused = |cause| Some(Completion::Refused { cause });

    let cases = [
        (replicate(9, KV, 0, UNITS, DECODE, Vec::new()), Cause::Owner),
        (
            replicate(2, KV, 1, UNITS, DECODE, Vec::new()),
            Cause::Position,
        ),
        (replicate(2, 9, 0, UNITS, DECODE, Vec::new()), Cause::Class),
        // A region the block has no run in.
        (replicate(2, KV, 0, 5, DECODE, Vec::new()), Cause::Class),
        (
            replicate(2, KV, 0, UNITS, GroupId(9), Vec::new()),
            Cause::Group,
        ),
        (
            replicate(2, KV, 0, UNITS, DECODE, vec![(GroupId(9), 1)]),
            Cause::Group,
        ),
    ];
    for (request, cause) in cases {
        assert_eq!(fixture.ask(request), refused(cause));
    }

    // An owner whose lend waits.
    let lend = Request::Lend {
        owner: OwnerId(2),
        lease: 1_000,
        after: vec![(PREFILL, 1)],
    };
    fixture.submit(QUEUE, lend);
    let crossing = replicate(2, KV, 0, UNITS, DECODE, Vec::new());
    assert_eq!(fixture.ask(crossing), refused(Cause::Owner));

    // R8: an epoch on trial replicates no shared block another epoch may use.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![
            (GroupId(0), group(0, 1, regions.clone(), PART)),
            (GroupId(1), group(1, 2, regions, PART)),
        ],
    );
    let trial = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(trial, attach);
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let pinned = fixture.submit(trial, pin);
    assert!(
        matches!(fixture.response(pinned), Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1)
    );
    let crossing = fixture.submit(trial, replicate(1, KV, 0, UNITS, GroupId(1), Vec::new()));
    assert_eq!(fixture.response(crossing), refused(Cause::Key));
    assert_eq!(fixture.pool.started(), Vec::new());
}

#[test]
fn a_detached_owner_s_crossing_holds_its_block_until_its_task_ends() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let crossing = fixture.submit(QUEUE, replicate(1, KV, 0, UNITS, DECODE, Vec::new()));
    assert_eq!(fixture.pool.started(), [(QUEUE, crossing)]);

    // R9: the detach lets go of the owner's entry; the task still holds the block.
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    assert_eq!(fixture.response(crossing), Some(Completion::Failed));
    assert_eq!(fixture.free(UNITS), 4);

    // A crossing that waits for its stamps holds the block too, and is responded to when due.
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 1);
    let waiting = fixture.submit(
        QUEUE,
        replicate(2, KV, 0, UNITS, DECODE, vec![(PREFILL, 1)]),
    );
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.response(waiting), Some(Completion::Failed));
    assert_eq!(
        (fixture.free(UNITS), fixture.pool.started()),
        (4, Vec::new())
    );
}

/// A pool with one session over the processes of two hosts: KV units (region 0), the slot rows
/// of two groups (1, 2), a product buffer in each process (3 in `process a`, 4 in
/// `process b`), and a host KV region (5). The classes are KV blocks with host copies and
/// products; the groups are `groups`. Admitted as the Storage Server admits an engine's layout.
fn processes(groups: Vec<storage::runtime::Group>) -> BufferPool {
    let mut pool = BufferPool::new((1_000, 1_000));
    pool.admit(SERVING, &processes_layout(groups)).unwrap();
    pool
}

/// The layout [`processes`] admits.
fn processes_layout(groups: Vec<storage::runtime::Group>) -> storage::runtime::Open {
    use storage::runtime::{Open, Region};

    let region = |name: &str, tier, unit_bytes, reserved, units, memory: &str| Region {
        name: name.into(),
        tier,
        space: name.into(),
        unit_bytes,
        part_bytes: unit_bytes,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: memory.into(),
    };
    let class = |units, host| Class {
        units,
        host,
        tensors: [units as u8; 32],
        encoding: [0; 32],
    };
    let schedulers = vec![groups.iter().map(|group| group.id).collect()];
    Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("units", Tier::Device, 64, 1, 4, ""),
            region("rows a", Tier::Device, 8, 1, 2, ""),
            region("rows b", Tier::Device, 8, 1, 2, ""),
            region("products a", Tier::Device, 256, 0, 4, "process a"),
            region("products b", Tier::Device, 256, 0, 4, "process b"),
            region("host", Tier::Host, 64, 0, 2, ""),
        ],
        classes: vec![class(1, Some((5, 1))), class(0, None)],
        trajectory: 1,
        groups,
        schedulers,
    }
}

/// A group of [`processes`]' layout.
fn stated(id: u8, memory: &str, slots: u8, regions: Vec<Vec<u8>>) -> storage::runtime::Group {
    storage::runtime::Group {
        id: GroupId(id),
        memory: memory.into(),
        slots,
        regions,
        receives: Vec::new(),
        parts: Vec::new(),
    }
}

#[test]
fn a_crossing_takes_a_run_in_the_receiving_region_of_a_memory_where_the_block_has_none() {
    // The writer backs products in process a; the reader reads them in process b, where it
    // receives them in that process's product buffer.
    let writer = stated(0, "process a", 1, vec![vec![0], vec![3]]);
    let reader = storage::runtime::Group {
        receives: vec![Vec::new(), vec![4]],
        ..stated(1, "process b", 2, vec![vec![0], Vec::new()])
    };
    let mut fixture = Fixture {
        pool: processes(vec![writer, reader]),
        number: 0,
    };
    fixture.attach(1, GroupId(0));
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(3, 0, 3)],
        evicted: Vec::new(),
    };
    assert_eq!(fixture.ask(allocate), Some(allocated));

    // All or none: without room in the receiving region nothing changes.
    let shrink = |units| Request::Resize { region: 4, units };
    fixture.ask(shrink(2));
    let crossing = replicate(1, 1, 0, 3, GroupId(1), vec![(GroupId(0), 1)]);
    assert_eq!(
        fixture.ask(crossing.clone()),
        Some(Completion::Full { region: 4 })
    );
    assert_eq!((fixture.free(4), fixture.pool.deferred()), (2, false));
    fixture.ask(shrink(4));

    // A run of the source run's bytes is taken in process b; the task fills it from process a.
    let crossing = fixture.submit(QUEUE, crossing);
    assert_eq!((fixture.response(crossing), fixture.free(4)), (None, 1));
    // R11: the run just taken holds nothing yet, and no crossing reads it.
    let unwritten = replicate(1, 1, 0, 4, GroupId(0), Vec::new());
    let refused = Some(Completion::Refused {
        cause: Cause::Class,
    });
    assert_eq!(fixture.ask(unwritten), refused);
    fixture.pool.advance(SERVING, GroupId(0), 1);
    fixture.checked();
    assert_eq!(
        fixture.pool.work((QUEUE, crossing)),
        [(
            None,
            vec![(3, 0, 3)],
            vec![(4, 0, 3)],
            Validity::In(Memories::one(0)),
            Memories::one(1)
        )]
    );
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let runs = vec![(4, 0, 3)];
    let evicted = Vec::new();
    assert_eq!(
        fixture.response(crossing),
        Some(Completion::Replicated { runs, evicted })
    );

    // The runs leave with the block.
    let release = Request::Release {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(release), Some(Completion::Done));
    assert_eq!((fixture.free(3), fixture.free(4)), (4, 4));
}

/// A committed block a crossing copied into another process holds a run in each memory: a pin
/// of it states the one block with both of its runs, and the key after it, which nothing caches,
/// is not counted as pinned. The runs of one block are never counted against another's key.
#[test]
fn a_pin_states_a_block_held_in_two_memories_with_both_of_its_runs() {
    // The writer caches products in process a; the reader receives them in process b.
    let writer = stated(0, "process a", 2, vec![vec![0], vec![3]]);
    let reader = storage::runtime::Group {
        receives: vec![Vec::new(), vec![4]],
        ..stated(1, "process b", 2, vec![vec![0], Vec::new()])
    };
    let mut fixture = Fixture {
        pool: processes(vec![writer, reader]),
        number: 0,
    };
    fixture.attach(1, GroupId(0));
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(3, 0, 3)],
        evicted: Vec::new(),
    };
    assert_eq!(fixture.ask(allocate), Some(allocated));
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        key: key(8),
        tokens: 0,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(commit), Some(Completion::Committed));

    let crossing = fixture.submit(QUEUE, replicate(1, 1, 0, 3, GroupId(1), Vec::new()));
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    assert_eq!(
        fixture.response(crossing),
        Some(Completion::Replicated {
            runs: vec![(4, 0, 3)],
            evicted: Vec::new(),
        })
    );

    fixture.attach(2, GroupId(0));
    let pin = Request::Pin {
        owner: OwnerId(2),
        class: 1,
        at: 0,
        keys: vec![key(8), key(9)],
    };
    assert_eq!(
        fixture.ask(pin),
        Some(Completion::Pinned {
            blocks: vec![vec![(3, 0, 3), (4, 0, 3)]],
            host: 0,
        })
    );
}

#[test]
fn a_crossing_names_the_keys_taking_its_receiving_run_evicted() {
    // The writer backs products in process a; the reader receives them in process b's buffer,
    // which a third group's committed block, given up and first in the queue pair's order, fills.
    let writer = stated(0, "process a", 1, vec![vec![0], vec![3]]);
    let reader = storage::runtime::Group {
        receives: vec![Vec::new(), vec![4]],
        ..stated(1, "process b", 2, vec![vec![0], Vec::new()])
    };
    let cacher = stated(2, "process b", 2, vec![vec![0], vec![4]]);
    let mut fixture = Fixture {
        pool: processes(vec![writer, reader, cacher]),
        number: 0,
    };
    let product = |owner, units| Request::Allocate {
        owner: OwnerId(owner),
        class: 1,
        at: 0,
        count: 1,
        units,
    };
    fixture.attach(1, GroupId(2));
    fixture.ask(product(1, 4));
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        key: key(9),
        tokens: 1,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(commit), Some(Completion::Committed));
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    let victims = Request::Victims {
        region: 4,
        keys: vec![key(9)],
    };
    assert_eq!(fixture.ask(victims), Some(Completion::Done));
    assert_eq!(fixture.free(4), 0);

    // The receiving run evicts the cached block, and the crossing's response names its key, once
    // its task ended.
    fixture.attach(2, GroupId(0));
    fixture.ask(product(2, 3));
    let crossing = fixture.submit(QUEUE, replicate(2, 1, 0, 3, GroupId(1), Vec::new()));
    assert_eq!(fixture.response(crossing), None);
    assert!(fixture.listing().is_empty());
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let replicated = Completion::Replicated {
        runs: vec![(4, 0, 3)],
        evicted: vec![key(9)],
    };
    assert_eq!(fixture.response(crossing), Some(replicated));
}

#[test]
fn a_product_backed_in_two_processes_is_valid_where_the_crossing_names_its_written_run() {
    // The decoder's ranks back products in both processes; the muxer reads them in process a.
    let decoder = stated(0, "process a", 1, vec![vec![0], vec![3, 4]]);
    let muxer = stated(1, "process a", 2, vec![vec![0], vec![3]]);
    let mut fixture = Fixture {
        pool: processes(vec![decoder, muxer]),
        number: 0,
    };
    fixture.attach(1, GroupId(0));
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        units: 2,
    };
    fixture.ask(allocate);

    // A9: the block's content is in process b, where the rank that decoded it wrote it; the
    // task copies it into the muxer's process.
    let crossing = fixture.submit(QUEUE, replicate(1, 1, 0, 4, GroupId(1), Vec::new()));
    assert_eq!(
        fixture.pool.work((QUEUE, crossing)),
        [(
            None,
            vec![(4, 0, 2)],
            vec![(3, 0, 2)],
            Validity::In(Memories::one(1)),
            Memories::one(0)
        )]
    );
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let replicated = Some(Completion::Replicated {
        runs: vec![(3, 0, 2)],
        evicted: Vec::new(),
    });
    assert_eq!(fixture.response(crossing), replicated);

    // Both processes hold it now: another crossing is responded to at once.
    let again = replicate(1, 1, 0, 3, GroupId(1), Vec::new());
    assert_eq!(fixture.ask(again), replicated);
}

#[test]
fn a_store_fills_the_host_parts_a_host_copy_lacks() {
    // The decode group's ranks lie on two hosts: it copies with the part of each.
    let mut fixture = Fixture::with_parts(PART, PART | OTHER_PART);
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];
    fixture.commit(1, 0, 7, Vec::new());
    let crossing = fixture.submit(QUEUE, replicate(1, KV, 0, UNITS, DECODE, Vec::new()));
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();

    let store = |group| Request::Store {
        group,
        keys: vec![key(7)],
        tier: Tier::Host,
    };
    // The parts each copy writes, a bit per part of the storing group in the order it states
    // them.
    let copy = |group, parts| Completion::Copy {
        group,
        keys: vec![key(7)],
        from: vec![(UNITS, unit, 1)],
        to: vec![(HOST, 0, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: vec![parts],
    };
    let stored = fixture.submit(QUEUE, store(PREFILL));
    assert_eq!(fixture.response(stored), Some(copy(PREFILL, 0b1)));
    fixture.finish(stored, true);
    // The host copy holds the prefill group's part alone: the decode group cannot load it.
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b011, 0b11, 0b01)]);

    // The decode group's store fills the part the copy lacks, in the same host block, and its
    // rank whose part holds the copy writes nothing; one copy fills a host block at a time.
    let filled = fixture.submit(QUEUE, store(DECODE));
    assert_eq!(fixture.response(filled), Some(copy(DECODE, 0b10)));
    assert_eq!(fixture.free(HOST), 1);
    let nothing = Some(Completion::Stored { keys: Vec::new() });
    assert_eq!(fixture.ask(store(DECODE)), nothing);
    fixture.finish(filled, true);
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b011, 0b11, 0b11)]);

    // Every part of each group holds it: nothing is left to store.
    for group in [PREFILL, DECODE] {
        assert_eq!(fixture.ask(store(group)), nothing);
    }
}

#[test]
fn a_host_copy_on_other_host_parts_is_neither_offered_nor_loaded_nor_restored() {
    // The groups' ranks lie on two hosts, each copying with its own host's part.
    let mut fixture = Fixture::with_parts(PART, OTHER_PART);
    fixture.cached(1, 7);
    let stored = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Tier::Host,
        },
    );
    fixture.finish(stored, true);
    fixture.ask(Request::Evict { keys: vec![key(7)] });

    // R11: the host copy is a hit for the group whose part holds it and a miss for the other.
    fixture.attach(2, PREFILL);
    fixture.attach(3, DECODE);
    let offered = |host| {
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host,
        })
    };
    assert_eq!(fixture.pin(2, 0, &[7]), offered(1));
    assert_eq!(fixture.pin(3, 0, &[7]), offered(0));
    let load = |owner| Request::Load {
        owner: OwnerId(owner),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    assert_eq!(fixture.ask(load(3)), Some(Completion::Loaded));
    assert!(matches!(
        fixture.ask(load(2)),
        Some(Completion::Copy { .. })
    ));

    // A trajectory saved on one host is not restored on the other.
    fixture.attach(4, PREFILL);
    let save = fixture.submit(
        QUEUE,
        Request::Save {
            owner: OwnerId(4),
            key: key(9),
            units: 2,
        },
    );
    assert_eq!(fixture.finish(save, true), Some(Completion::Saved));
    let restore = |owner| Request::Restore {
        owner: OwnerId(owner),
        key: key(9),
    };
    let refused = Some(Completion::Refused { cause: Cause::Key });
    assert_eq!(fixture.ask(restore(3)), refused);
    assert!(matches!(
        fixture.ask(restore(4)),
        Some(Completion::Copy { .. })
    ));
}

#[test]
fn a_pool_made_again_from_its_image_carries_a_waiting_crossing() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let crossing = fixture.submit(
        QUEUE,
        replicate(1, KV, 0, UNITS, DECODE, vec![(PREFILL, 1)]),
    );

    let image = rmp_serde::to_vec(&fixture.pool).unwrap();
    fixture.pool = rmp_serde::from_slice(&image).unwrap();
    fixture.checked();
    // The crossing still holds the block after its owner let go of it, and comes due.
    assert_eq!(fixture.release(1, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.response(crossing), Some(Completion::Failed));
    assert_eq!(fixture.free(UNITS), 4);
}

/// A pool's image carries an import under way and a borrow of a lend: the pool made again
/// puts the imported blocks in the owner's table when the task ends, and keeps the borrowed
/// blocks held after the lend ends, until the peer lets them go.
#[test]
fn a_pool_made_again_from_its_image_carries_an_import_and_a_borrow() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);
    let id = fixture.submit(QUEUE, import(2, 0, 1, 1));
    assert_eq!(fixture.pool.started(), [(QUEUE, id)]);
    assert!(fixture.pool.borrow(7, SERVING, OwnerId(1)).is_some());

    let image = rmp_serde::to_vec(&fixture.pool).unwrap();
    fixture.pool = rmp_serde::from_slice(&image).unwrap();
    fixture.checked();

    // The lend ends; the import's task and the borrow still hold the lent block.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 2);
    fixture.pool.ended((QUEUE, id), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Imported { .. })
    ));
    assert_eq!(fixture.free(UNITS), before - 2);
    assert!(fixture.pool.release_borrows(7, None));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 1);
    assert_eq!(fixture.release(2, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before);
}

/// Each region an admission states takes a number of its own, a region stated with no unit yet
/// (a KV region stated before its memory exists) among them; a region's number goes to a new
/// region only once the region closed with the last session that named it, and a closed region
/// a later session states again by its name opens again under its number.
#[test]
fn a_region_number_is_reused_only_once_its_region_closed() {
    use storage::runtime::Region;

    let empty = |name: &str| Region {
        name: name.into(),
        tier: Tier::Device,
        space: "units".into(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved: 0,
        units: 0,
        limit: 8,
        segments: Vec::new(),
        memory: String::new(),
    };
    // The group takes class 0's blocks from the layout's "units" region and from both new KV
    // regions (stated sixth and seventh).
    let mut first = processes_layout(vec![stated(
        0,
        "process a",
        1,
        vec![vec![0, 6, 7], vec![3]],
    )]);
    first.regions.push(empty("kv a"));
    first.regions.push(empty("kv b"));
    let mut pool = BufferPool::new((1_000, 1_000));
    pool.admit(SERVING, &first).unwrap();
    let a = pool.region_number("kv a").unwrap();
    let b = pool.region_number("kv b").unwrap();
    assert_ne!(a, b);
    let numbers: std::collections::BTreeSet<u8> = first
        .regions
        .iter()
        .map(|region| pool.region_number(&region.name).unwrap())
        .collect();
    assert_eq!(numbers.len(), first.regions.len());
    let units = pool.region_number("units").unwrap();

    // The session ends: its device regions close, and their numbers go to the next new regions.
    pool.end(SERVING);
    let mut second = processes_layout(vec![stated(0, "process a", 1, vec![vec![0, 6], vec![3]])]);
    second.epoch = 2;
    second.regions.push(empty("kv c"));
    pool.admit(2, &second).unwrap();
    assert!(numbers.contains(&pool.region_number("kv c").unwrap()));
    // A region the second session states again by its name keeps its number.
    assert_eq!(pool.region_number("units"), Some(units));
}

/// A deployment's sessions state at most 64 memories in use at once, not over the pool's life:
/// a session whose memories no session states any more and no block is valid in leaves their
/// numbers to the memories of the sessions that come after it, while a layout that would state
/// more than 64 at once is refused.
#[test]
fn memories_no_session_uses_any_more_leave_their_numbers_to_later_sessions() {
    let mut pool = processes(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    pool.end(SERVING);
    for epoch in 2..70 {
        let client = epoch as u32;
        let open = storage::runtime::Open {
            epoch,
            ..processes_layout(vec![stated(0, &format!("gpu {epoch}"), 1, vec![vec![0]])])
        };
        pool.admit(client, &open).unwrap();
        pool.end(client);
    }

    let mut many = processes_layout(vec![stated(0, "gpu 0", 1, vec![vec![0]])]);
    many.groups[0].parts = vec![(0..64).map(|part| ("host".to_owned(), part)).collect()];
    assert!(pool.admit(100, &many).is_err());
}

/// A session states up to `GROUPS` worker groups, as many as a set of `Groups` has bits: a
/// layout of a text group and eight replicas over their own devices opens, and the listing
/// states a block the ninth group committed in its own memory as held by that group alone.
#[test]
fn a_listing_states_a_group_numbered_past_eight() {
    let groups = (0..9)
        .map(|id| stated(id, &format!("gpu {id}"), 1, vec![vec![0]]))
        .collect();
    let mut fixture = Fixture {
        pool: processes(groups),
        number: 0,
    };
    let ninth = GroupId(8);
    fixture.attach(1, ninth);
    fixture.allocate(1, 0, 1);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );

    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, ninth.bit(), 0)]);
}

/// Every group number below `GROUPS` is a bit of a listing's sets, so a layout of `GROUPS` groups
/// over one device memory lists a block of that memory as held by each of them; a group numbered
/// `GROUPS` is refused.
#[test]
fn a_session_states_groups_numbered_below_the_bits_of_a_set() {
    let over_one_memory = |ids: std::ops::Range<u8>| -> Vec<storage::runtime::Group> {
        ids.map(|id| stated(id, "gpu", 1, vec![vec![0]])).collect()
    };
    let mut fixture = Fixture {
        pool: processes(over_one_memory(0..GROUPS)),
        number: 0,
    };
    let last = GroupId(GROUPS - 1);
    fixture.attach(1, last);
    fixture.allocate(1, 0, 1);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, Groups::MAX, 0)]);

    let mut pool = BufferPool::new((1_000, 1_000));
    let refused = pool.admit(SERVING, &processes_layout(over_one_memory(1..GROUPS + 1)));
    assert_eq!(
        refused,
        Err(format!(
            "group {GROUPS} is numbered past the {GROUPS} groups a session states"
        ))
    );
}
