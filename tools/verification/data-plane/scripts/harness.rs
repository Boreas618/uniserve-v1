//! Standalone Rust safety harness for the KV data plane (`KvPlane.tla`) guards
//! implemented in `evoserve_core::key` and `evoserve_core::buffer_pool`.
//!
//! Driven by `tools/verification/data-plane/scripts/rust_hazards.py` against both
//! the unmutated shipped source (exiting 0) and single-guard mutations (printing
//! `VIOLATED:<PropertyName>` and exiting non-zero).

use std::collections::{BTreeMap, BTreeSet};

use evoserve_core::buffer_pool::{BufferPool, Output};
use evoserve_core::key::{Key, page_key, page_root, page_seed, page_seed_with_writer};
use evoserve_core::machine::Machine;
use evoserve_core::storage::{
    Class, Completion, Context, Group, GroupId, Medium, Open, OwnerId, Region as OpenRegion,
    Request, RequestId, VERSIONS,
};

const PAGE: u64 = 64;
const CLIENT: u32 = 1;
const QUEUE: (u32, u16) = (CLIENT, 0);

fn violate(prop: &str, detail: &str) -> ! {
    eprintln!("VIOLATED:{prop} ({detail})");
    std::process::exit(1);
}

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
                Output::Refused { .. } => continue,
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

fn main() {
    check_content_keys();
    check_unfenced_borrow_revocation();
    check_lend_lease_expiry();
    check_borrow_requires_standing_lend();
}
