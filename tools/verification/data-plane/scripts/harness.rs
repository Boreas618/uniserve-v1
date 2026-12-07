//! Standalone Rust safety harness for the KV data plane (`KvPlane.tla`) guards
//! implemented in `hlse_core::key` and `hlse_core::buffer_pool`.
//!
//! Driven by `tools/verification/data-plane/scripts/rust_hazards.py` against both
//! the unmutated shipped source (exiting 0) and single-guard mutations (printing
//! `VIOLATED:<PropertyName>` and exiting non-zero).

use std::collections::{BTreeMap, BTreeSet};

use hlse_core::buffer_pool::{BufferPool, Output};
use hlse_core::key::{Key, page_key, page_root, page_seed, page_seed_with_writer};
use hlse_core::machine::Machine;
use hlse_core::replay::violate;
use hlse_core::storage::{
    Class, Completion, Context, Group, GroupId, Lender, Location, Medium, Open, OwnerId, Page,
    Region as OpenRegion, Request, RequestId, TransportCode, VERSIONS,
};

const PAGE: u64 = 64;
const CLIENT: u32 = 1;
const QUEUE: (u32, u16) = (CLIENT, 0);

/// D1 / K1: distinct seeds, isolation keys, and writing-code digests must yield
/// distinct content keys so pages from incompatible epochs/tenants/kernels never
/// alias (`SeedlessKey`, `IsolationBlind`, `WriterBlind`).
fn check_content_keys() {
    let id_a = Key([1u8; 32]);
    let id_b = Key([2u8; 32]);
    let seed_a = page_seed(&id_a);
    let seed_b = page_seed(&id_b);

    let root_a = page_root(&seed_a, None);
    let root_b = page_root(&seed_b, None);
    let key_a = page_key(&root_a, 0, 0, &[10, 20, 30]);
    let key_b = page_key(&root_b, 0, 0, &[10, 20, 30]);
    if key_a == key_b {
        violate(
            "D1",
            "SeedlessKey: distinct page seeds produced identical page_key",
        );
    }

    let iso_1 = page_root(&seed_a, Some(101));
    let iso_2 = page_root(&seed_a, Some(202));
    if page_key(&iso_1, 0, 0, &[10, 20, 30]) == page_key(&iso_2, 0, 0, &[10, 20, 30]) {
        violate(
            "D1",
            "IsolationBlind: distinct isolation keys produced identical page_key",
        );
    }

    let w_a = page_seed_with_writer(&id_a, b"kernel-v1");
    let w_b = page_seed_with_writer(&id_a, b"kernel-v2");
    let kw_a = page_key(&page_root(&w_a, None), 0, 0, &[10, 20, 30]);
    let kw_b = page_key(&page_root(&w_b, None), 0, 0, &[10, 20, 30]);
    if kw_a == kw_b {
        violate(
            "D1",
            "WriterBlind: distinct writer digests produced identical page_key",
        );
    }
}

struct MiniPool {
    pool: BufferPool,
    seq: u64,
    free: BTreeMap<u32, BTreeSet<u64>>,
    kv_region: u8,
}

impl MiniPool {
    fn new(pages: u32) -> Self {
        let mut pool = BufferPool::new((1_000, 1_000));
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: "kv-1".to_owned(),
                    tier: Medium::Device,
                    space: "dev-1".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: pages + 1,
                    limit: pages + 1,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "slots-1".to_owned(),
                    tier: Medium::Device,
                    space: "slot-1".to_owned(),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0u8; 32],
                encoding: [0u8; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(PAGE, PAGE)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![Vec::new()],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let nums = pool.admit(CLIENT, &open).expect("admit session");
        let kv_region = nums[0].0;
        let mut free = BTreeMap::new();
        let offsets: BTreeSet<u64> = (1..=u64::from(pages)).map(|p| p * PAGE).collect();
        free.insert(u32::from(kv_region), offsets);
        Self {
            pool,
            seq: 0,
            free,
            kv_region,
        }
    }

    fn answer(&mut self) {
        while let Some(output) = self.pool.next_asked() {
            let input = match output {
                Output::Allocate(question) => {
                    let demands = question.demands();
                    let free = self.free.entry(demands[0].arena).or_default();
                    let mut offsets = Vec::with_capacity(demands.len());
                    for _ in demands {
                        if let Some(&first) = free.iter().next() {
                            free.remove(&first);
                            offsets.push(Some(first));
                        } else {
                            offsets.push(None);
                        }
                    }
                    question.answer(offsets)
                }
                Output::Migrate(question) => question.answer(Vec::new()),
                Output::Move(moved) => moved.finished(true, Vec::new()),
                Output::Freed { pages, .. } => {
                    for page in pages {
                        self.free.entry(page.arena).or_default().insert(page.offset);
                    }
                    continue;
                }
                Output::Refused { .. } | Output::Fixed { .. } | Output::RegionCapLifted { .. } => {
                    continue;
                }
                other => panic!("unexpected allocator output: {other:?}"),
            };
            Machine::take(&mut self.pool, input);
        }
    }

    fn ask(&mut self, request: Request) -> Completion {
        self.seq += 1;
        let id = RequestId(self.seq);
        self.pool.take(QUEUE, id, request);
        self.answer();
        let mut found = None;
        while let Some((q, rid, comp)) = self.pool.next_completion() {
            if q == QUEUE && rid == id {
                found = Some(comp);
            }
        }
        found.expect("request should complete")
    }

    fn free_units(&self) -> usize {
        self.free
            .get(&u32::from(self.kv_region))
            .map_or(0, BTreeSet::len)
    }

    fn attach_and_grow(&mut self, owner: u64) {
        match self.ask(Request::Attach {
            owner: OwnerId(owner),
            group: GroupId(0),
        }) {
            Completion::Attached { .. } => {}
            other => panic!("unexpected attach completion: {other:?}"),
        }
        let stamp = self.pool.group_completed(CLIENT, GroupId(0)).unwrap() + 1;
        match self.ask(Request::Grow {
            group: GroupId(0),
            stamp,
            items: vec![(OwnerId(owner), vec![(0, 1)])],
        }) {
            Completion::Place { .. } => {}
            other => panic!("unexpected grow completion: {other:?}"),
        }
    }
}

/// D1 / D4 (`Unfenced`): when a borrowing peer's connection closes (`borrower_gone`),
/// its borrowed blocks must remain pinned under revocation (NOT freed) even after
/// the lend ends via `give_back`, until `revoked()` confirms remote reads stopped.
fn check_unfenced_borrow_revocation() {
    let mut mp = MiniPool::new(2);
    let before = mp.free_units();
    mp.attach_and_grow(1);
    assert_eq!(
        mp.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: Vec::new(),
        }),
        Completion::Done
    );

    let borrowed = mp.pool.borrow(42, CLIENT, OwnerId(1));
    assert!(borrowed.is_some(), "standing lend must be borrowable");

    let revokes = mp.pool.borrower_gone(42);
    assert_eq!(
        revokes.len(),
        1,
        "closing borrowing peer must request revocation"
    );

    // End the lend while revocation is still unanswered: the block MUST stay held!
    assert!(mp.pool.give_back(CLIENT, OwnerId(1)));
    mp.answer();
    if mp.free_units() == before {
        violate(
            "D1",
            "Unfenced: borrowed block freed before revocation was answered",
        );
    }

    // Answering the revocation releases the block cleanly.
    let revoke = revokes.into_iter().next().unwrap();
    assert!(mp.pool.revoked(revoke.revoked()));
    mp.answer();
    assert_eq!(mp.free_units(), before);
}

/// D8 (`UnleasedHold`): a lend's finite lease must expire when `tick` reaches its
/// deadline, returning its blocks to free capacity so handoffs cannot deadlock.
fn check_lend_lease_expiry() {
    let mut mp = MiniPool::new(2);
    let before = mp.free_units();
    mp.attach_and_grow(1);
    mp.pool.tick(100);
    assert_eq!(
        mp.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 50,
            after: Vec::new(),
        }),
        Completion::Done
    );
    mp.answer();
    assert_eq!(mp.free_units(), before - 1);

    mp.pool.tick(150);
    mp.answer();
    if mp.free_units() != before {
        violate(
            "D8",
            "UnleasedHold: expired lend did not release its blocks",
        );
    }
}

/// D4 (`EarlyRelease`): a borrow against an ended (or unlent) owner must be refused
/// rather than handing out blocks whose lend is no longer standing.
fn check_borrow_requires_standing_lend() {
    let mut mp = MiniPool::new(2);
    mp.attach_and_grow(1);
    if mp.pool.borrow(7, CLIENT, OwnerId(1)).is_some() {
        violate(
            "D4",
            "EarlyRelease: borrow succeeded for an owner with no standing lend",
        );
    }
}

/// `NoStaleCarryReuse` (`StaleCarriedAfterLease`): after a lease handoff while a
/// move is in flight, retiring the moved-from source must emit `Output::Freed` to
/// the still-open previous mover strictly before the new lessee.
fn check_stale_carried_after_lease() {
    let mut pool = BufferPool::new((1_000, 1_000));
    let make_open = |epoch: u64, slots: &str, space: &str| Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-shared".to_owned(),
                tier: Medium::Device,
                space: "dev-shared".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 5,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: slots.to_owned(),
                tier: Medium::Device,
                space: space.to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: [0u8; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "m0".to_owned(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![Vec::new()],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let nums = pool
        .admit(1, &make_open(1, "slots-1", "slot-1"))
        .expect("admit 1");
    let kv = nums[0].0;
    let _ = pool
        .admit(2, &make_open(2, "slots-2", "slot-2"))
        .expect("admit 2");
    let q1 = (1u32, 0u16);
    let q2 = (2u32, 0u16);

    pool.take(
        q1,
        RequestId(1),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(2),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let Some(Output::Allocate(alloc_q)) = pool.next_asked() else {
        panic!("expected Allocate");
    };
    Machine::take(&mut pool, alloc_q.answer(vec![Some(PAGE)]));
    let _ = pool.next_completion();

    pool.advance(1, GroupId(0), 1);
    let Some(Output::Migrate(mig_q)) = pool.next_asked() else {
        panic!("expected Migrate");
    };
    let src = Page {
        arena: u32::from(kv),
        offset: PAGE,
        bytes: PAGE,
    };
    let dst = Page {
        arena: u32::from(kv),
        offset: 2 * PAGE,
        bytes: PAGE,
    };
    Machine::take(&mut pool, mig_q.answer(vec![(src, Location::Page(dst))]));
    let mut mv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(token) = out {
            mv = Some(token);
        }
    }
    let mv = mv.expect("expected accepted Move");

    pool.take(
        q2,
        RequestId(1),
        Request::Lease {
            arena: u32::from(kv),
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    Machine::take(&mut pool, mv.finished(true, vec![(GroupId(0), 2)]));
    while pool.next_asked().is_some() {}
    pool.advance(1, GroupId(0), 2);
    let mut freed_queues = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Freed { queue, pages } = out {
            if pages == vec![src] {
                freed_queues.push(queue);
            }
        }
    }
    if freed_queues != vec![q1, q2] {
        violate(
            "NoStaleCarryReuse",
            "StaleCarriedAfterLease: moved source freed without notifying open previous mover first",
        );
    }
}

/// D1 (`SessionScopedImportDedup`): cross-session cross-layout dedup import reuses
/// the destination block zero-copy for subsequent owners in the same destination
/// session while NEVER polluting the destination epoch's `cache` (`listing()` empty).
fn check_cross_layout_import_dedup_no_cache_pollution() {
    let mut mp = MiniPool::new(4);
    // Admit a second epoch/session (`client = 2`) with its own KV arena.
    let open2 = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 2,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-2".to_owned(),
                tier: Medium::Device,
                space: "dev-2".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 5,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "slots-2".to_owned(),
                tier: Medium::Device,
                space: "slot-2".to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: [2u8; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "m1".to_owned(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![Vec::new()],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let nums2 = mp.pool.admit(2, &open2).expect("admit session 2");
    let kv2 = nums2[0].0;
    let offsets2: BTreeSet<u64> = (1..=4u64).map(|p| p * PAGE).collect();
    mp.free.insert(u32::from(kv2), offsets2);

    // Session 1 commits and lends owner 1.
    mp.attach_and_grow(1);
    assert_eq!(
        mp.ask(Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([9u8; 32]),
            tokens: 1,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    assert_eq!(
        mp.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: Vec::new(),
        }),
        Completion::Done
    );

    // Session 2 attaches owners 10 and 11 and imports owner 1's committed block twice.
    let q2 = (2u32, 0u16);
    for ow in [10u64, 11u64] {
        mp.seq += 1;
        let rid = RequestId(mp.seq);
        mp.pool.take(
            q2,
            rid,
            Request::Attach {
                owner: OwnerId(ow),
                group: GroupId(0),
            },
        );
        mp.answer();
        while mp.pool.next_completion().is_some() {}
    }

    mp.seq += 1;
    let imp1 = RequestId(mp.seq);
    mp.pool.take(
        q2,
        imp1,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: CLIENT,
                owner: OwnerId(1),
            },
            push: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    mp.answer();
    assert_eq!(mp.pool.next_started(), Some((q2, imp1)));
    mp.pool.ended((q2, imp1), true);
    mp.answer();
    let mut pages10 = Vec::new();
    while let Some((_, rid, comp)) = mp.pool.next_completion() {
        if rid == imp1 {
            if let Completion::Imported { pages } = comp {
                pages10 = pages;
            }
        }
    }
    assert_eq!(pages10.len(), 1);

    // Second owner in session 2 hits `imported_sources` with 0 copy work and shares the exact page.
    mp.seq += 1;
    let imp2 = RequestId(mp.seq);
    mp.pool.take(
        q2,
        imp2,
        Request::Import {
            owner: OwnerId(11),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: CLIENT,
                owner: OwnerId(1),
            },
            push: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    mp.answer();
    assert!(
        mp.pool.next_started().is_none(),
        "2nd owner must be 0-copy dedup hit"
    );
    let mut pages11 = Vec::new();
    while let Some((_, rid, comp)) = mp.pool.next_completion() {
        if rid == imp2 {
            if let Completion::Imported { pages } = comp {
                pages11 = pages;
            }
        }
    }
    assert_eq!(
        pages11, pages10,
        "same-session dedup must share the destination page"
    );
    assert_eq!(mp.pool.imported_sources_for(2), 1);

    // D1: Session 2's prefix cache (`Request::List`) MUST remain completely empty!
    mp.seq += 1;
    let list_id = RequestId(mp.seq);
    mp.pool.take(q2, list_id, Request::List);
    mp.answer();
    while let Some((_, rid, comp)) = mp.pool.next_completion() {
        if rid == list_id {
            if let Completion::Listing { keys } = comp {
                if !keys.is_empty() {
                    violate(
                        "D1",
                        "cross-layout import polluted destination epoch prefix cache",
                    );
                }
            }
        }
    }
    assert!(mp.pool.check().is_ok());
}

/// `SameReprImportCommit`: same-representation cross-session P/D import (identical `(tensors,
/// encoding)`, distinct device arenas) must mount copied full blocks `Held::Private` (not in
/// `imported_sources`) so `Request::Commit` succeeds without `Cause::Position` and without
/// leaking un-evictable entries in `imported_sources`.
fn check_same_representation_pd_import_commits_private() {
    let mut mp = MiniPool::new(4);
    let open2 = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            OpenRegion {
                name: "kv-decode".to_owned(),
                tier: Medium::Device,
                space: "dev-decode".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units: 5,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
            OpenRegion {
                name: "slots-decode".to_owned(),
                tier: Medium::Device,
                space: "slot-decode".to_owned(),
                unit_bytes: 8,
                part_bytes: 8,
                reserved: 1,
                units: 4,
                limit: 5,
                segments: Vec::new(),
                memory: String::new(),
            },
        ],
        // Identical `(tensors, encoding)` to session 1 (`[0u8; 32]`, `[0u8; 32]`).
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0u8; 32],
            encoding: [0u8; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE, PAGE)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "m1".to_owned(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: vec![Vec::new()],
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let nums2 = mp.pool.admit(2, &open2).expect("admit decode replica");
    let kv2 = nums2[0].0;
    let offsets2: BTreeSet<u64> = (1..=4u64).map(|p| p * PAGE).collect();
    mp.free.insert(u32::from(kv2), offsets2);

    // Prefill replica (session 1) commits and lends owner 1.
    mp.attach_and_grow(1);
    assert_eq!(
        mp.ask(Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([9u8; 32]),
            tokens: 1,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    assert_eq!(
        mp.ask(Request::Lend {
            owner: OwnerId(1),
            lease: 1_000,
            after: Vec::new(),
        }),
        Completion::Done
    );

    // Decode replica (session 2) attaches owner 10 and imports owner 1's committed block.
    let q2 = (2u32, 0u16);
    mp.seq += 1;
    mp.pool.take(
        q2,
        RequestId(mp.seq),
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    mp.answer();
    while mp.pool.next_completion().is_some() {}

    mp.seq += 1;
    let imp_id = RequestId(mp.seq);
    mp.pool.take(
        q2,
        imp_id,
        Request::Import {
            owner: OwnerId(10),
            tables: vec![(0, 0, 1)],
            lender: Lender {
                endpoint: None,
                session: CLIENT,
                owner: OwnerId(1),
            },
            push: false,
            transport: TransportCode(0),
            trace: 0,
        },
    );
    mp.answer();
    assert_eq!(mp.pool.next_started(), Some((q2, imp_id)));
    mp.pool.ended((q2, imp_id), true);
    mp.answer();
    while mp.pool.next_completion().is_some() {}

    if mp.pool.imported_sources_for(2) != 0 {
        violate(
            "SameReprImportCommit",
            "same-representation P/D import entered imported_sources",
        );
    }

    mp.seq += 1;
    let commit_id = RequestId(mp.seq);
    mp.pool.take(
        q2,
        commit_id,
        Request::Commit {
            owner: OwnerId(10),
            class: 0,
            at: 0,
            key: Key([9u8; 32]),
            tokens: 1,
            after: Vec::new(),
        },
    );
    mp.answer();
    let mut committed = false;
    while let Some((_, rid, comp)) = mp.pool.next_completion() {
        if rid == commit_id {
            if comp == Completion::Committed {
                committed = true;
            } else {
                violate(
                    "SameReprImportCommit",
                    &format!("same-representation P/D commit failed: {comp:?}"),
                );
            }
        }
    }
    if !committed {
        violate(
            "SameReprImportCommit",
            "same-representation P/D commit produced no completion",
        );
    }
    assert!(mp.pool.check().is_ok());
}

fn main() {
    check_content_keys();
    check_unfenced_borrow_revocation();
    check_lend_lease_expiry();
    check_borrow_requires_standing_lend();
    check_stale_carried_after_lease();
    check_cross_layout_import_dedup_no_cache_pollution();
    check_same_representation_pd_import_commits_private();
}
