use std::collections::{BTreeMap, BTreeSet};

use hlse_core::Machine;
use hlse_core::buffer_pool::{
    BufferPool, Class, Output, TailReclaimEntry, allows_switch_reclaim_bound,
    reclaimable_tail_order, safe_reclaim_bound,
};
use hlse_core::key::Key;
use hlse_core::replay::violate as fail;
use hlse_core::storage::{
    Cause, Completion, Context, GroupId, Lender, Location, Medium, Open, OwnerId, Page,
    Region as OpenRegion, Request, RequestId, Segment, TransportCode, VERSIONS,
};

/// The bytes of a KV page: one page a block of the paged KV class.
const PAGE: u64 = 64;

fn k1() -> Key {
    Key([1u8; 32])
}

/// The KV class: an appended context of one position and one page a block, with a host copy of
/// one unit when the session has a host region.
fn kv_class(host: Option<(u8, u32)>) -> Class {
    kv_class_with_encoding(host, [0u8; 32])
}

/// The KV class with an explicit representation digest `encoding` for cross-layout tests.
fn kv_class_with_encoding(host: Option<(u8, u32)>, encoding: [u8; 32]) -> Class {
    Class {
        units: 1,
        host,
        tensors: [0u8; 32],
        encoding,
        context: Some(Context::Appended { positions: 1 }),
        pages: vec![(PAGE, PAGE)],
    }
}

/// An arena region of `pages` KV pages and its unit 0, which the rig's allocator never gives out.
fn arena(name: String, space: String, pages: u32) -> OpenRegion {
    OpenRegion {
        name,
        tier: Medium::Device,
        space,
        unit_bytes: PAGE,
        part_bytes: PAGE,
        reserved: 0,
        units: pages + 1,
        limit: pages + 1,
        segments: Vec::new(),
        memory: String::new(),
    }
}

fn rows(name: String, space: String, units: u32) -> OpenRegion {
    OpenRegion {
        name,
        tier: Medium::Device,
        space,
        unit_bytes: 8,
        part_bytes: 8,
        reserved: 1,
        units,
        limit: units + 1,
        segments: Vec::new(),
        memory: String::new(),
    }
}

/// A pool and the scheduler side that drives it: the allocator of every arena (the lowest free
/// pages, a page set whole or not at all, no move) and the completions not yet looked at.
struct Rig {
    pool: BufferPool,
    seq: u64,
    pending: Vec<((u32, u16), RequestId, Completion)>,
    /// The offsets of each arena the allocator has not given out.
    free: BTreeMap<u32, BTreeSet<u64>>,
    /// The region numbers admission gave each session, in the order of its layout's regions.
    numbers: BTreeMap<u32, Vec<u8>>,
}

impl Rig {
    fn new(limits: (u64, u64)) -> Self {
        Self {
            pool: BufferPool::new(limits),
            seq: 0,
            pending: Vec::new(),
            free: BTreeMap::new(),
            numbers: BTreeMap::new(),
        }
    }

    /// Admits session `client` of epoch `epoch` with one group of one memory: its KV arena of
    /// `pages` pages, its slot rows and, with `host_units`, a host region. Returns the region
    /// numbers of the arena, the slot rows and the host region.
    fn open(
        &mut self,
        client: u32,
        epoch: u64,
        trial: bool,
        pages: u32,
        slot_units: u32,
        host_units: Option<u32>,
    ) -> (u8, u8, Option<u8>) {
        self.open_with_encoding(
            client, epoch, trial, pages, slot_units, host_units, [0u8; 32],
        )
    }

    fn open_with_encoding(
        &mut self,
        client: u32,
        epoch: u64,
        trial: bool,
        pages: u32,
        slot_units: u32,
        host_units: Option<u32>,
        encoding: [u8; 32],
    ) -> (u8, u8, Option<u8>) {
        let mut regions = vec![
            arena(format!("kv-{client}"), format!("dev-{client}"), pages),
            rows(
                format!("slots-{client}"),
                format!("slot-space-{client}"),
                slot_units,
            ),
        ];
        if let Some(units) = host_units {
            regions.push(OpenRegion {
                name: "host".to_owned(),
                tier: Medium::Host,
                space: "host-space".to_owned(),
                unit_bytes: PAGE,
                part_bytes: PAGE,
                reserved: 0,
                units,
                limit: units,
                segments: Vec::new(),
                memory: String::new(),
            });
        }
        let host = host_units.map(|_| (2u8, 1u32));
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial,
            regions,
            classes: vec![kv_class_with_encoding(host, encoding)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        self.admit(client, &open, &[pages]);
        let nums = self.numbers(client);
        (nums[0], nums[1], host_units.map(|_| nums[2]))
    }

    /// Admits `open` for `client`; its arenas are its first regions, of `pages` pages each.
    fn admit(&mut self, client: u32, open: &Open, pages: &[u32]) {
        let nums = self.pool.admit(client, open).expect("admit session");
        for (i, &count) in pages.iter().enumerate() {
            let offsets = (1..=u64::from(count)).map(|page| page * PAGE).collect();
            self.free.insert(u32::from(nums[i].0), offsets);
        }
        self.numbers
            .insert(client, nums.iter().map(|(number, _)| *number).collect());
    }

    fn numbers(&self, client: u32) -> Vec<u8> {
        self.numbers[&client].clone()
    }

    /// Answers what the allocators ask until they ask nothing more, and takes freed pages back.
    fn answer(&mut self) {
        while let Some(output) = self.pool.next_asked() {
            let input = match output {
                Output::Allocate(question) => {
                    let demands = question.demands();
                    let mut offsets = Vec::new();
                    let mut d = 0;
                    while d < demands.len() {
                        let block = demands[d].block;
                        let size = demands[d..].iter().take_while(|x| x.block == block).count();
                        let free = self.free.entry(demands[d].arena).or_default();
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
                    for page in pages {
                        let free = self.free.entry(page.arena).or_default();
                        assert!(free.insert(page.offset), "a page is freed once");
                    }
                    continue;
                }
                Output::Refused { .. } | Output::Fixed { .. } | Output::RegionCapLifted { .. } => {
                    continue;
                }
                other => panic!("the rig's allocator carries out no {other:?}"),
            };
            Machine::take(&mut self.pool, input);
        }
    }

    /// Answers the allocators. The pool returns the pages an input gave up with no batch reading
    /// them itself, as it does under a Storage Server, which delivers a `completed` word only when
    /// it moves.
    fn settle(&mut self) {
        self.answer();
    }

    fn next_id(&self) -> RequestId {
        RequestId(self.seq + 1)
    }

    /// Submits `request` on queue pair `q` and returns its completion, if it has one now.
    fn take(&mut self, q: (u32, u16), request: Request) -> Option<Completion> {
        self.seq += 1;
        let id = RequestId(self.seq);
        self.pool.take(q, id, request);
        self.settle();
        self.completion(q, id)
    }

    /// The completion of request `id` of `q`, once produced.
    fn completion(&mut self, q: (u32, u16), id: RequestId) -> Option<Completion> {
        while let Some(item) = self.pool.next_completion() {
            self.pending.push(item);
        }
        let at = self
            .pending
            .iter()
            .position(|(queue, of, _)| *queue == q && *of == id)?;
        Some(self.pending.remove(at).2)
    }

    /// `completed` of `group` of `client` reaches `completed`.
    fn advance(&mut self, client: u32, group: GroupId, completed: u64) {
        self.pool.advance(client, group, completed);
        self.settle();
    }

    /// The `Grow` of the next batch of group 0 of `q`'s session that gives `owner` its first
    /// KV block.
    fn grow(&mut self, q: (u32, u16), owner: u64) -> Option<Completion> {
        let stamp = self.pool.group_completed(q.0, GroupId(0)).unwrap() + 1;
        self.take(
            q,
            Request::Grow {
                group: GroupId(0),
                stamp,
                items: vec![(OwnerId(owner), vec![(0, 1)])],
            },
        )
    }

    /// The pages of arena `arena` its allocator has not given out.
    fn free_pages(&self, arena: u8) -> usize {
        self.free.get(&u32::from(arena)).map_or(0, BTreeSet::len)
    }

    fn attach(&mut self, q: (u32, u16), owner: u64, group: GroupId) {
        let attached = self.take(
            q,
            Request::Attach {
                owner: OwnerId(owner),
                group,
            },
        );
        assert!(
            matches!(attached, Some(Completion::Attached { .. })),
            "attach: {attached:?}"
        );
    }

    fn placed(&mut self, q: (u32, u16), owner: u64) {
        let grown = self.grow(q, owner);
        assert!(
            matches!(grown, Some(Completion::Place { .. })),
            "grow: {grown:?}"
        );
    }

    fn commit(
        &mut self,
        q: (u32, u16),
        owner: u64,
        after: Vec<(GroupId, u64)>,
    ) -> Option<Completion> {
        self.take(
            q,
            Request::Commit {
                owner: OwnerId(owner),
                class: 0,
                at: 0,
                key: k1(),
                tokens: 64,
                after,
            },
        )
    }

    fn release(
        &mut self,
        q: (u32, u16),
        owner: u64,
        after: Vec<(GroupId, u64)>,
    ) -> Option<Completion> {
        self.take(
            q,
            Request::Release {
                owner: OwnerId(owner),
                class: 0,
                at: 0,
                count: 1,
                after,
            },
        )
    }

    fn has_device_key(&self, key: &Key) -> bool {
        self.pool
            .holdings()
            .into_iter()
            .any(|(tier, keys, _)| tier == Medium::Device && keys.contains(key))
    }

    fn has_host_key(&self, key: &Key) -> bool {
        self.pool
            .holdings()
            .into_iter()
            .any(|(tier, keys, _)| tier == Medium::Host && keys.contains(key))
    }
}

fn main() {
    // =========================================================================
    // 1. H1 (`TaskIsolation`): Detach while Import is in flight must keep the
    //    import task's write block held until `ended()`, never freeing it early.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let (kv, _, _) = rig.open(1, 1, false, 1, 2, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.attach(q, 2, GroupId(0));

        // A remote import into owner 2 takes the arena's sole page.
        let import = rig.next_id();
        let comp = rig.take(
            q,
            Request::Import {
                owner: OwnerId(2),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: Some("peer:1".to_owned()),
                    session: 9,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert!(
            comp.is_none(),
            "import should start asynchronously: {comp:?}"
        );
        assert_eq!(rig.pool.next_started(), Some((q, import)));
        assert_eq!(rig.free_pages(kv), 0, "the page is the import's");

        // Detach owner 2 while the Transfer Server's import task is still writing its block.
        let det = rig.take(
            q,
            Request::Detach {
                owner: OwnerId(2),
                after: Vec::new(),
            },
        );
        assert_eq!(det, Some(Completion::Done));

        // Under R9 (no H1), the import task still holds its write block: `check()` holds, the
        // page is not given back, and owner 1's grow finds no room.
        if rig.pool.check().is_err() || rig.free_pages(kv) != 0 {
            fail(
                "TaskIsolation",
                "Detach released import task's write block while import remained in flight (H1)",
            );
        }
        let steal = rig.grow(q, 1);
        if !matches!(steal, Some(Completion::Shortage { .. })) {
            fail(
                "TaskIsolation",
                "another owner was placed on a page still being written by an in-flight import (H1)",
            );
        }
        rig.pool.ended((q, import), false);
        rig.settle();
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 2. H7 (`WriteIsolation|ReadIsolation`): Session e2 must NOT detach or
    //    release an owner belonging to session e1.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let (kv, _, _) = rig.open(1, 1, false, 1, 1, None);
        rig.open(2, 2, true, 1, 1, None);
        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        rig.attach(q1, 1, GroupId(0));
        rig.placed(q1, 1);
        // Batch 1 of e1's group 0 wrote owner 1's sole KV block and ended.
        rig.advance(1, GroupId(0), 1);

        // Session e2 tries to detach owner 1 of session e1 with no stamps.
        let cross = rig.take(
            q2,
            Request::Detach {
                owner: OwnerId(1),
                after: Vec::new(),
            },
        );
        if cross
            != Some(Completion::Refused {
                cause: Cause::Owner,
            })
            || rig.free_pages(kv) != 0
        {
            fail(
                "WriteIsolation",
                "session e2 detached session e1's live owner and freed its block (H7)",
            );
        }
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 3. H8 (`WriteIsolation|ReadIsolation`): Release must wait until the
    //    group's `completed` reaches `after` before giving the block up.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let (kv, _, _) = rig.open(1, 1, false, 1, 2, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.attach(q, 2, GroupId(0));
        rig.placed(q, 1);
        // Batch 1 wrote owner 1's block; batch 2, still in flight, reads it.
        rig.advance(1, GroupId(0), 1);
        let rel = rig.release(q, 1, vec![(GroupId(0), 2)]);
        assert_eq!(rel, Some(Completion::Done));

        // The block stays held (its release waits) until `completed` reaches 2.
        if !rig.pool.deferred() || rig.free_pages(kv) != 0 {
            fail(
                "WriteIsolation",
                "Release gave up a block before group completed reached its stamp (H8)",
            );
        }
        let steal = rig.grow(q, 2);
        if !matches!(steal, Some(Completion::Shortage { .. })) {
            fail(
                "WriteIsolation",
                "owner 2 was placed on a page a batch in flight still reads (H8)",
            );
        }
        rig.advance(1, GroupId(0), 2);
        assert_eq!(rig.free_pages(kv), 1);
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 4. H10 (`WriteIsolation|SharedUnwritten`): Commit must wait until `completed`
    //    reaches `after` before publishing a block as Shared.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        rig.open(1, 1, false, 2, 2, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.attach(q, 2, GroupId(0));
        rig.placed(q, 1);

        // Batch 1 is still writing owner 1's block (`completed == 0`).
        let commit_comp = rig.commit(q, 1, vec![(GroupId(0), 1)]);
        if commit_comp.is_some() || !rig.pool.deferred() || rig.has_device_key(&k1()) {
            fail(
                "SharedUnwritten",
                "Commit published block as Shared while writer batch was still in flight (H10)",
            );
        }
        // Owner 2 pinning k1 before stamp 1 must see a miss (0 blocks pinned).
        let pin = rig.take(
            q,
            Request::Pin {
                owner: OwnerId(2),
                class: 0,
                at: 0,
                keys: vec![k1()],
            },
        );
        if !matches!(pin, Some(Completion::Pinned { ref blocks, .. }) if blocks.is_empty()) {
            fail(
                "SharedUnwritten",
                "owner 2 pinned a block whose Commit stamp was not yet reached (H10)",
            );
        }
        let commit = RequestId(rig.seq - 1);
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.completion(q, commit), Some(Completion::Committed));
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 5. H11 (`Exactness`) and H12 (`NoLeak`): Evict must actually remove k1
    //    from the cache AND give its page back to the arena's allocator.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let (kv, _, _) = rig.open(1, 1, false, 1, 1, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.placed(q, 1);
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.commit(q, 1, Vec::new()), Some(Completion::Committed));
        assert_eq!(rig.release(q, 1, Vec::new()), Some(Completion::Done));
        // k1 is now cached and unpinned (evictable).
        let ev = rig.take(q, Request::Evict { keys: vec![k1()] });
        assert_eq!(ev, Some(Completion::Evicted { keys: vec![k1()] }));

        // H11 Exactness: a key stated evicted is no longer cached.
        if rig.has_device_key(&k1()) {
            fail(
                "Exactness",
                "Evict answered Evicted([k1]) while k1 remained in device cache (H11)",
            );
        }
        // H12 NoLeak: the evicted block's page returns to the allocator.
        if rig.pool.check().is_err() || rig.free_pages(kv) != 1 {
            fail(
                "NoLeak",
                "Evict dropped k1 from cache without giving its page back (H12)",
            );
        }
    }

    // =========================================================================
    // 6. H13 (`CopyFinality`): Scheduler give-up (`Finish { ok: false }`) must
    //    terminate a stalled copy and release its blocks.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        rig.open(1, 1, false, 2, 1, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.placed(q, 1);
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.commit(q, 1, Vec::new()), Some(Completion::Committed));
        assert_eq!(rig.release(q, 1, Vec::new()), Some(Completion::Done));

        let clone = rig.next_id();
        let copy = rig.take(
            q,
            Request::Clone {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k1(),
            },
        );
        assert!(
            matches!(copy, Some(Completion::Copy { .. })),
            "clone: {copy:?}"
        );
        // Scheduler gives up the stalled copy (`ok: false`, empty `after` so H3 does not trigger here).
        let give_up = rig.take(
            q,
            Request::Finish {
                copy: clone,
                ok: false,
                after: Vec::new(),
            },
        );
        if give_up != Some(Completion::Done) || !rig.pool.listing("d").copies.is_empty() {
            fail(
                "CopyFinality",
                "Finish(ok=false) give-up failed to terminate stalled copy and release its blocks (H13)",
            );
        }
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 7. H3 (`CopyIsolation`): Failed copy Finish must wait until `completed`
    //    reaches `after` before dropping the copy and freeing its write block.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        rig.open(1, 1, false, 2, 1, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.placed(q, 1);
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.commit(q, 1, Vec::new()), Some(Completion::Committed));
        assert_eq!(rig.release(q, 1, Vec::new()), Some(Completion::Done));

        let clone = rig.next_id();
        let copy = rig.take(
            q,
            Request::Clone {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k1(),
            },
        );
        assert!(
            matches!(copy, Some(Completion::Copy { .. })),
            "clone: {copy:?}"
        );
        // Batch 2 runs the copy (`completed == 1`); Finish(ok=false) carries stamp 2.
        let finish = rig.next_id();
        let fin = rig.take(
            q,
            Request::Finish {
                copy: clone,
                ok: false,
                after: vec![(GroupId(0), 2)],
            },
        );
        if fin.is_some() || !rig.pool.deferred() || rig.pool.listing("d").copies.is_empty() {
            fail(
                "CopyIsolation",
                "failed copy Finish took effect before group completed reached its stamp (H3)",
            );
        }
        rig.advance(1, GroupId(0), 2);
        assert_eq!(rig.completion(q, finish), Some(Completion::Done));
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 8. H5 (`CopyIsolation|FreeUnheld`): Detach must NOT drop in-flight worker
    //    copies of the owner while their batch is still running.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let (kv, _, _) = rig.open(1, 1, false, 2, 2, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.placed(q, 1);
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.commit(q, 1, Vec::new()), Some(Completion::Committed));
        assert_eq!(rig.release(q, 1, Vec::new()), Some(Completion::Done));

        let clone = rig.next_id();
        let copy = rig.take(
            q,
            Request::Clone {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k1(),
            },
        );
        assert!(
            matches!(copy, Some(Completion::Copy { .. })),
            "clone: {copy:?}"
        );
        assert_eq!(rig.free_pages(kv), 0);

        // Detach owner 1 while the clone copy is still in flight on the worker.
        let det = rig.take(
            q,
            Request::Detach {
                owner: OwnerId(1),
                after: Vec::new(),
            },
        );
        assert_eq!(det, Some(Completion::Done));
        if rig.pool.listing("d").copies.is_empty()
            || rig.free_pages(kv) != 0
            || rig.pool.check().is_err()
        {
            fail(
                "CopyIsolation",
                "Detach dropped owner's in-flight worker copy and freed its write block (H5)",
            );
        }
        let fin = rig.take(
            q,
            Request::Finish {
                copy: clone,
                ok: false,
                after: Vec::new(),
            },
        );
        assert_eq!(fin, Some(Completion::Done));
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 9. H4 (`Exactness`): Store to the host tier must ask the worker to copy
    //    (`Completion::Copy`), NEVER claiming `Completion::Stored` before the copy ran.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        rig.open(1, 1, false, 1, 1, Some(1));
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.placed(q, 1);
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.commit(q, 1, Vec::new()), Some(Completion::Committed));

        let st = rig.take(
            q,
            Request::Store {
                group: GroupId(0),
                keys: vec![k1()],
                tier: Medium::Host,
            },
        );
        match st {
            Some(Completion::Stored { ref keys })
                if !keys.is_empty() && !rig.has_host_key(&k1()) =>
            {
                fail(
                    "Exactness",
                    "Store answered Stored([k1]) before any host copy ran (H4)",
                );
            }
            Some(Completion::Copy { .. }) => {}
            other => fail(
                "Exactness",
                &format!("unexpected Store completion {other:?}"),
            ),
        }
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 10. H6 (`TaskFinality`): A tier task (Prefetch) must pass its deadline
    //     on `tick()`, emitting `next_stopped()` and completing the request.
    // =========================================================================
    {
        let mut rig = Rig::new((100, 100));
        rig.open(1, 1, false, 1, 1, Some(1));
        let q = (1u32, 0u16);

        let prefetch = rig.next_id();
        let comp = rig.take(
            q,
            Request::Prefetch {
                group: GroupId(0),
                class: 0,
                units: 0,
                keys: vec![k1()],
                deadline: 100,
            },
        );
        assert!(comp.is_none(), "prefetch: {comp:?}");
        assert_eq!(rig.pool.next_started(), Some((q, prefetch)));

        // Advance the host clock past the deadline (200 >= 100).
        let changed = rig.pool.tick(200);
        let stopped = rig.pool.next_stopped();
        let done = rig.completion(q, prefetch);
        if !changed
            || stopped != Some((q, prefetch))
            || !matches!(done, Some(Completion::Prefetched { found: 0 }))
        {
            fail(
                "TaskFinality",
                "Prefetch task did not expire and complete when clock passed its deadline (H6)",
            );
        }
        rig.pool.ended((q, prefetch), false);
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 11. H14 (`ReadIsolation`): A reading group in another memory must NOT be
    //     handed pages (`Completion::Replicated`) before a crossing makes the
    //     block valid in that memory.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                arena("kv".to_owned(), "dev0".to_owned(), 2),
                rows("slots-a".to_owned(), "slot-a".to_owned(), 1),
                rows("slots-b".to_owned(), "slot-b".to_owned(), 1),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![
                hlse_core::storage::Group {
                    id: GroupId(0),
                    memory: "ga".to_owned(),
                    slots: 1,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                },
                hlse_core::storage::Group {
                    id: GroupId(1),
                    memory: "gb".to_owned(),
                    slots: 2,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                },
            ],
            schedulers: vec![vec![GroupId(0), GroupId(1)]],
        };
        rig.admit(1, &open, &[2]);
        let kv = rig.numbers(1)[0];
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.placed(q, 1);

        // Replicate owner 1's block (valid only in `ga`) into `gb`.
        let replicate = rig.next_id();
        let rep = rig.take(
            q,
            Request::Replicate {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                from: kv,
                group: GroupId(1),
                after: vec![(GroupId(0), 1)],
            },
        );
        if matches!(rep, Some(Completion::Replicated { .. })) || !rig.pool.deferred() {
            fail(
                "ReadIsolation",
                "Replicate handed pages to reading group gb before crossing made block valid in gb (H14)",
            );
        }
        rig.advance(1, GroupId(0), 1);
        assert_eq!(rig.pool.next_started(), Some((q, replicate)));
        // The work reads from `ga` only (not yet valid in `gb`).
        let work = rig.pool.work((q, replicate));
        assert_eq!(work.len(), 1);
        let (valid_mems, _) = rig.pool.memory_names(work[0].3);
        assert_eq!(valid_mems, vec!["ga"]);
        rig.pool.ended((q, replicate), true);
        rig.settle();
        assert!(matches!(
            rig.completion(q, replicate),
            Some(Completion::Replicated { .. })
        ));
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 12. `StaleCarriedAfterLease` (`NoStaleCarryReuse`): after a lease handoff
    //     while a move is in flight, completing the move and advancing readers
    //     must emit `Output::Freed` to the still-open previous mover strictly
    //     before the new lessee's `Output::Freed`.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let make_open = |epoch: u64, slot_name: &str, slot_space: &str| Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                arena("kv-shared".to_owned(), "dev-shared".to_owned(), 4),
                rows(slot_name.to_owned(), slot_space.to_owned(), 2),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let nums = pool
            .admit(1, &make_open(1, "slots-1", "slot-space-1"))
            .expect("admit 1");
        let kv = nums[0].0;
        let _ = pool
            .admit(2, &make_open(2, "slots-2", "slot-space-2"))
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

        // Batch 1 finishes on session 1; allocator proposes moving PAGE -> 2*PAGE.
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

        // Session 2 takes the lease while session 1's move is still in flight.
        pool.take(
            q2,
            RequestId(1),
            Request::Lease {
                arena: u32::from(kv),
            },
        );
        let _ = pool.next_completion();
        while pool.next_asked().is_some() {}

        // Session 1 completes the move with reader stamp 2, then advances past stamp 2.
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
            fail(
                "NoStaleCarryReuse",
                &format!(
                    "expected Freed for moved source to notify previous mover {q1:?} before lessee {q2:?}, got {freed_queues:?}"
                ),
            );
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 13 & 14. `UncappedSharedResizePastPeerMapped` (`ActiveWriterCapExact`)
    //          and `DeadlockedDrainedLenderCap` (`DrainedLenderUnblocksSuccessor`):
    //          active-writer peer caps Resize; lending its last live owner
    //          lifts the cap immediately so the successor grows uncapped.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let make_seg_open = |epoch: u64, slot_name: &str, slot_space: &str| Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: "kv-seg".to_owned(),
                    tier: Medium::Device,
                    space: "dev-seg".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows(slot_name.to_owned(), slot_space.to_owned(), 2),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let nums = pool
            .admit(1, &make_seg_open(1, "slots-s1", "slot-s1"))
            .expect("admit 1");
        let kv = nums[0].0;
        let seg1_0 = Segment {
            epoch: 1,
            ordinal: 0,
        };
        let seg1_1 = Segment {
            epoch: 1,
            ordinal: 1,
        };
        let seg2_1 = Segment {
            epoch: 2,
            ordinal: 1,
        };
        pool.grant_segments_for(kv, 0, &[(seg1_0, 4), (seg1_1, 4)], Some(1))
            .expect("grant s1");
        let _ = pool
            .admit(2, &make_seg_open(2, "slots-s2", "slot-s2"))
            .expect("admit 2");
        pool.withdraw_segment_for(kv, seg1_1, Some(1))
            .expect("withdraw s1");
        pool.grant_segments_for(kv, 4, &[(seg2_1, 4)], Some(2))
            .expect("grant s2");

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
            q2,
            RequestId(1),
            Request::Lease {
                arena: u32::from(kv),
            },
        );
        let _ = pool.next_completion();
        while pool.next_asked().is_some() {}

        // Session 1 has an active unlent owner and maps 4 units -> Resize(8*PAGE) must cap at 4*PAGE.
        pool.take(
            q2,
            RequestId(2),
            Request::Resize {
                arena: u32::from(kv),
                bytes: 8 * PAGE,
            },
        );
        match pool.next_completion() {
            Some((q, RequestId(2), Completion::Resized { bytes }))
                if q == q2 && bytes <= 4 * PAGE => {}
            other => fail(
                "ActiveWriterCapExact",
                &format!("shared Resize exceeded active-writer peer's 4 mapped units: {other:?}"),
            ),
        }

        // Session 1 lends its sole owner -> cap lifts immediately and Resize(8*PAGE) reaches 8*PAGE.
        pool.take(
            q1,
            RequestId(2),
            Request::Lend {
                owner: OwnerId(1),
                lease: 100,
                after: Vec::new(),
            },
        );
        let _ = pool.next_completion();
        while pool.next_asked().is_some() {}
        pool.take(
            q2,
            RequestId(3),
            Request::Resize {
                arena: u32::from(kv),
                bytes: 8 * PAGE,
            },
        );
        match pool.next_completion() {
            Some((q, RequestId(3), Completion::Resized { bytes }))
                if q == q2 && bytes == 8 * PAGE => {}
            other => fail(
                "DrainedLenderUnblocksSuccessor",
                &format!("drained predecessor still capped successor Resize: {other:?}"),
            ),
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 15 & 16. `ReclaimBelowReach` and `ReclaimRwBeforeRoUnpinned`
    //          (`TailReclaimSafe`): safe_reclaim_bound never cuts below
    //          running_reach, and reclaimable_tail_order prioritizes unpinned
    //          retained RO cache strictly ahead of RW workspace.
    // =========================================================================
    {
        let bound = safe_reclaim_bound(4 * PAGE, 2 * PAGE);
        if bound < 4 * PAGE {
            fail(
                "TailReclaimSafe",
                &format!(
                    "safe_reclaim_bound cut below running_reach: got {bound} < {}",
                    4 * PAGE
                ),
            );
        }

        let rw_unpinned = TailReclaimEntry {
            region: 0,
            retained: false,
            target_bytes: PAGE,
            reach_bytes: PAGE,
            running_reach_bytes: 0,
            immediately_free_bytes: 4 * PAGE,
            unpinned_tail_bytes: 4 * PAGE,
            releasable_bytes: 4 * PAGE,
        };
        let ro_unpinned = TailReclaimEntry {
            region: 1,
            retained: true,
            target_bytes: PAGE,
            reach_bytes: 6 * PAGE,
            running_reach_bytes: 3 * PAGE,
            immediately_free_bytes: 0,
            unpinned_tail_bytes: 3 * PAGE,
            releasable_bytes: 5 * PAGE,
        };
        let ro_pinned = TailReclaimEntry {
            region: 2,
            retained: true,
            target_bytes: PAGE,
            reach_bytes: 6 * PAGE,
            running_reach_bytes: 6 * PAGE,
            immediately_free_bytes: 0,
            unpinned_tail_bytes: 0,
            releasable_bytes: 5 * PAGE,
        };
        let ordered = reclaimable_tail_order(&vec![rw_unpinned, ro_pinned, ro_unpinned]);
        if ordered.iter().map(|e| e.region).collect::<Vec<_>>() != vec![1, 2, 0] {
            fail(
                "TailReclaimSafe",
                &format!(
                    "reclaimable_tail_order placed RW before retained releasable RO: {:?}",
                    ordered.iter().map(|e| e.region).collect::<Vec<_>>()
                ),
            );
        }
        if allows_switch_reclaim_bound(false, true, 0, 2 * PAGE)
            || allows_switch_reclaim_bound(false, false, 4 * PAGE, 4 * PAGE)
            || allows_switch_reclaim_bound(false, false, 4 * PAGE, PAGE)
        {
            fail(
                "TailReclaimSafe",
                "allows_switch_reclaim_bound permitted starving or out-of-order writable RW bound",
            );
        }
    }

    // =========================================================================
    // 12. `UpcallBeforeResized` (`ResizeBeforeUpcall`): On a growing dual-arena
    //     `Resize` with a pending unpublished publish demand, `Machine::next()`
    //     must deliver `Completion::Resized` strictly ahead of the retried
    //     `Output::Allocate` upcall.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "dev-rw".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "dev-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows("slots".to_owned(), "slot-space".to_owned(), 2),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let nums = pool.admit(1, &open).expect("admit dual arena");
        let rw = nums[0].0;
        let ro = nums[1].0;
        // Dual-arena `kv-rw` is epoch-private and unsegmented: its `[0, 4 * PAGE)` quota is seeded
        // at `admit` with 0 entries in `BufferPool::segments`.
        let q = (1u32, 0u16);
        pool.take(
            q,
            RequestId(1),
            Request::Resize {
                arena: u32::from(rw),
                bytes: 2 * PAGE,
            },
        );
        if pool.next_completion()
            != Some((q, RequestId(1), Completion::Resized { bytes: 2 * PAGE }))
        {
            fail(
                "DualMutableUnsegmented",
                "DualMutableQuotaIgnored: unsegmented dual kv_rw failed to resize without grant_segments",
            );
        }
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}
        pool.take(
            q,
            RequestId(2),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q,
            RequestId(3),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 1)])],
            },
        );
        if let Some(Output::Allocate(a)) = pool.next_asked() {
            Machine::take(&mut pool, a.answer(vec![Some(0)]));
        }
        while pool.next_completion().is_some() {}
        pool.take(
            q,
            RequestId(4),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k1(),
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        while let Some(out) = pool.next_asked() {
            if let Output::Allocate(pub0) = out {
                Machine::take(&mut pool, pub0.answer(vec![None]));
                break;
            }
        }
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}

        // Grow `ro` to 1 page: `Completion::Resized` MUST come out of `Machine::next()`
        // strictly ahead of the retried `Output::Allocate` upcall!
        pool.take(
            q,
            RequestId(5),
            Request::Resize {
                arena: u32::from(ro),
                bytes: PAGE,
            },
        );
        let mut saw_resized = false;
        let mut saw_retry = false;
        while let Some(out) = Machine::next(&mut pool) {
            match out {
                Output::Completion {
                    completion: Completion::Resized { bytes },
                    ..
                } if bytes == PAGE => {
                    saw_resized = true;
                }
                Output::Allocate(_) => {
                    if !saw_resized {
                        fail(
                            "ResizeBeforeUpcall",
                            "Machine::next delivered Output::Allocate before Completion::Resized",
                        );
                    }
                    saw_retry = true;
                }
                _ => {}
            }
        }
        assert!(
            saw_resized && saw_retry,
            "expected Resized followed by retry Allocate (saw_resized={saw_resized}, saw_retry={saw_retry})"
        );
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 13. `CrossSessionDedupLeak` (`SessionScopedImportDedup`),
    //     `UnfinishedImportDedup` (`CompletedOnly`), and
    //     `LeakedImportDedupOnClose` (`NoLeakOnClose`):
    // =========================================================================
    {
        // (a) Failed import MUST NOT populate `imported_sources` (`CompletedOnly`).
        let mut rig = Rig::new((1_000_000, 1_000_000));
        rig.open_with_encoding(1, 1, false, 4, 4, None, [1u8; 32]);
        rig.open_with_encoding(2, 2, false, 4, 4, None, [2u8; 32]);
        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        rig.attach(q1, 1, GroupId(0));
        rig.placed(q1, 1);
        assert_eq!(rig.commit(q1, 1, Vec::new()), Some(Completion::Committed));
        assert_eq!(
            rig.take(
                q1,
                Request::Lend {
                    owner: OwnerId(1),
                    lease: 1_000,
                    after: Vec::new()
                }
            ),
            Some(Completion::Done)
        );

        rig.attach(q2, 10, GroupId(0));
        let fail_id = rig.next_id();
        let comp = rig.take(
            q2,
            Request::Import {
                owner: OwnerId(10),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert!(comp.is_none());
        assert_eq!(rig.pool.next_started(), Some((q2, fail_id)));
        rig.pool.ended((q2, fail_id), false);
        rig.settle();
        let fail_comp = rig.completion(q2, fail_id);
        if rig.pool.imported_source_count() != 0 || fail_comp != Some(Completion::Failed) {
            fail(
                "CompletedOnly",
                &format!(
                    "failed import polluted imported_sources (count={}) or returned {fail_comp:?}",
                    rig.pool.imported_source_count()
                ),
            );
        }
        assert!(rig.pool.check().is_ok());

        // (b) Successful import into session 2 deduplicates within session 2,
        //     NEVER pollutes session 2's cache, and NEVER leaks into session 3
        //     (`SessionScopedImportDedup`).
        rig.open_with_encoding(3, 3, false, 4, 4, None, [3u8; 32]);
        let q3 = (3u32, 0u16);
        let ok_id = rig.next_id();
        let comp = rig.take(
            q2,
            Request::Import {
                owner: OwnerId(10),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert!(comp.is_none());
        assert_eq!(rig.pool.next_started(), Some((q2, ok_id)));
        rig.pool.ended((q2, ok_id), true);
        rig.settle();
        assert!(matches!(
            rig.completion(q2, ok_id),
            Some(Completion::Imported { .. })
        ));
        assert_eq!(rig.pool.imported_sources_for(2), 1);

        // Session 3 importing the exact same predecessor source block MUST NOT reuse session 2's entry!
        rig.attach(q3, 20, GroupId(0));
        let s3_id = rig.next_id();
        let s3_comp = rig.take(
            q3,
            Request::Import {
                owner: OwnerId(20),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        if s3_comp.is_some() || rig.pool.next_started() != Some((q3, s3_id)) {
            fail(
                "SessionScopedImportDedup",
                "CrossSessionDedupLeak: session 3 zero-copy reused session 2's imported_sources entry",
            );
        }
        if rig.pool.check().is_err() {
            fail(
                "SessionScopedImportDedup",
                "CrossSessionDedupLeak: pool invariant broken across sessions",
            );
        }
        rig.pool.ended((q3, s3_id), true);
        rig.settle();
        let _ = rig.completion(q3, s3_id);

        // (c) Closing session 2 MUST remove all of session 2's `imported_sources` entries
        //     (`NoLeakOnClose`).
        rig.pool.close(2);
        rig.settle();
        if rig.pool.imported_sources_for(2) != 0 {
            fail(
                "NoLeakOnClose",
                &format!(
                    "LeakedImportDedupOnClose: session 2 retained {} imported_sources after close",
                    rig.pool.imported_sources_for(2)
                ),
            );
        }
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 14. `DualMutableQuotaIgnored` (`DualMutableUnsegmented`),
    //     `ForeignDualMutablePin` (`DualMutablePrivate`),
    //     `StaleDualMutableTakeover` (`DualMutableTakeoverPurge`),
    //     `DualMutableSameRegionAdmit` (`DualMutableRegionPrivate`),
    //     `DualMutableSharedLedger` (`DualMutableLedgerIsolation`), and
    //     `DualMutablePublishedEvictedOnRwClose` (`DualMutablePublishedSurvivesRwClose`):
    //     In dual-arena mode (`[kv_rw_e, kv_ro]`), each epoch's `kv_rw_e` is
    //     epoch-private, unsegmented, and owns its own `LEDGER_MUTABLE` ledger
    //     while sharing `kv_ro` (`LEDGER_SHARED`); duplicate admission of a live
    //     `kv_rw` is rejected; Epoch 2 resizes `kv_rw_2` below Epoch 1's live
    //     `kv_rw_1` reach and allocates at offset 0 with `held == Some([])`;
    //     cross-session `Pin`/`Take` never hits foreign unpublished `kv_rw`
    //     blocks; cross-session `Lease` takeover purges stale unpublished
    //     retries; and closing Epoch 1's `kv_rw_1` preserves published `kv_ro`
    //     blocks across 2-hop same-layout succession.
    // =========================================================================
    {
        let next_alloc = |pool: &mut BufferPool| -> Option<hlse_core::buffer_pool::Allocate> {
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    return Some(a);
                }
            }
            None
        };
        let make_dual_open = |epoch: u64| Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: format!("kv-rw-{epoch}"),
                    tier: Medium::Device,
                    space: format!("dev-rw-{epoch}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 6,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "dev-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 6,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows("slots".to_owned(), "slot-space".to_owned(), 2),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };

        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let nums1 = pool.admit(1, &make_dual_open(1)).expect("admit epoch 1");
        let rw1 = nums1[0].0;
        let ro = nums1[1].0;
        if !pool.segments_of(rw1).is_empty() {
            fail(
                "DualMutableUnsegmented",
                "dual-arena kv_rw entered BufferPool::segments at admit",
            );
        }
        // Reject a second live session attempting to open Epoch 1's private `kv-rw-1`.
        if pool.admit(99, &make_dual_open(1)).is_ok() {
            fail(
                "DualMutableRegionPrivate",
                "DualMutableSameRegionAdmit: two live sessions opened the same dual-mutable kv_rw region",
            );
        }
        pool.grant_segments_for(
            ro,
            0,
            &[(
                Segment {
                    epoch: 1,
                    ordinal: 0,
                },
                1,
            )],
            Some(1),
        )
        .expect("grant ro 1/0");

        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        let q3 = (3u32, 0u16);
        // Unsegmented dual `kv_rw_1` must grow without any `grant_segments(rw1, ...)`.
        pool.take(
            q1,
            RequestId(1),
            Request::Resize {
                arena: u32::from(rw1),
                bytes: 3 * PAGE,
            },
        );
        if pool.next_completion()
            != Some((q1, RequestId(1), Completion::Resized { bytes: 3 * PAGE }))
        {
            fail(
                "DualMutableUnsegmented",
                "DualMutableQuotaIgnored: unsegmented dual kv_rw failed to resize up to limit without grant_segments",
            );
        }
        pool.take(
            q1,
            RequestId(2),
            Request::Resize {
                arena: u32::from(ro),
                bytes: PAGE,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(2), Completion::Resized { bytes: PAGE }))
        );

        let k_pub = Key([10u8; 32]);
        let k_unheld = Key([11u8; 32]);
        let k_lent = Key([12u8; 32]);

        // Epoch 1 attaches owner 1, writes 3 blocks in kv_rw_1:
        // - k_pub publishes into kv_ro[0],
        // - k_unheld fails publish (ro full) and is released on detach (unheld + queued unpublished),
        // - k_lent fails publish (ro full) and stays held at offset 2*PAGE (reach=3*PAGE) on Epoch 1.
        pool.take(
            q1,
            RequestId(3),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(4),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 2)])],
            },
        );
        if let Some(a) = next_alloc(&mut pool) {
            Machine::take(&mut pool, a.answer(vec![Some(0), Some(PAGE)]));
        }
        while pool.next_completion().is_some() {}

        pool.take(
            q1,
            RequestId(5),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k_pub,
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        if let Some(pub_a) = next_alloc(&mut pool) {
            Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
            if let Some(Output::Move(mv)) = pool.next_asked() {
                Machine::take(&mut pool, mv.finished(true, Vec::new()));
            }
        }
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}

        pool.take(
            q1,
            RequestId(6),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 1,
                key: k_unheld,
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        if let Some(pub_b) = next_alloc(&mut pool) {
            Machine::take(&mut pool, pub_b.answer(vec![None]));
        }
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}
        pool.take(
            q1,
            RequestId(7),
            Request::Detach {
                owner: OwnerId(1),
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}

        // Lent owner 2 holds unpublished k_lent at offset 2*PAGE (reach = 3*PAGE) in Epoch 1's kv_rw_1.
        pool.take(
            q1,
            RequestId(8),
            Request::Attach {
                owner: OwnerId(2),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(9),
            Request::Grow {
                group: GroupId(0),
                stamp: 2,
                items: vec![(OwnerId(2), vec![(0, 1)])],
            },
        );
        if let Some(a) = next_alloc(&mut pool) {
            Machine::take(&mut pool, a.answer(vec![Some(2 * PAGE)]));
        }
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(10),
            Request::Commit {
                owner: OwnerId(2),
                class: 0,
                at: 0,
                key: k_lent,
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        if let Some(pub_c) = next_alloc(&mut pool) {
            Machine::take(&mut pool, pub_c.answer(vec![None]));
        }
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}
        pool.take(
            q1,
            RequestId(11),
            Request::Lend {
                owner: OwnerId(2),
                lease: 1_000,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}

        // --- Hop 1: Epoch 2 opens same layout (private kv_rw_2 + shared kv_ro) & takes Lease(ro) ---
        let nums2 = match pool.admit(2, &make_dual_open(2)) {
            Ok(nums) => nums,
            Err(err) => fail(
                "DualMutableLedgerIsolation",
                &format!("DualMutableSharedLedger: admit epoch 2 failed: {err}"),
            ),
        };
        let rw2 = nums2[0].0;
        assert_ne!(rw2, rw1);
        assert_eq!(nums2[1].0, ro);
        pool.take(
            q2,
            RequestId(20),
            Request::Lease {
                arena: u32::from(ro),
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q2, RequestId(20), Completion::Done))
        );
        while pool.next_asked().is_some() {}

        // Epoch 2's private `kv_rw_2` must own its own isolated ledger and resize to `PAGE`
        // (strictly below Epoch 1's live `3*PAGE` reach in `kv_rw_1`), then place at offset 0.
        pool.take(
            q2,
            RequestId(21),
            Request::Resize {
                arena: u32::from(rw2),
                bytes: PAGE,
            },
        );
        let got = pool.next_completion();
        if got != Some((q2, RequestId(21), Completion::Resized { bytes: PAGE })) {
            fail(
                "DualMutableLedgerIsolation",
                &format!(
                    "DualMutableSharedLedger: Epoch 2 private kv_rw_2 failed isolated Resize while Epoch 1 kv_rw_1 was live (got {got:?})"
                ),
            );
        }

        // Epoch 2 attaches owner 10: k_pub hits in kv_ro, k_lent & k_unheld MUST miss!
        pool.take(
            q2,
            RequestId(22),
            Request::Attach {
                owner: OwnerId(10),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q2,
            RequestId(23),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(10), vec![(0, 1)])],
            },
        );
        match next_alloc(&mut pool) {
            Some(a) if a.arena() == Some(u32::from(rw2)) && a.held() == Some(&[][..]) => {
                Machine::take(&mut pool, a.answer(vec![Some(0)]));
            }
            other => fail(
                "DualMutableLedgerIsolation",
                &format!("DualMutableSharedLedger: unexpected Epoch 2 kv_rw_2 Allocate: {other:?}"),
            ),
        }
        while pool.next_completion().is_some() {}
        pool.take(
            q2,
            RequestId(24),
            Request::Pin {
                owner: OwnerId(10),
                class: 0,
                at: 1,
                keys: vec![k_pub],
            },
        );
        match pool.next_completion() {
            Some((_, RequestId(24), Completion::Pinned { blocks, .. }))
                if blocks.len() == 1 && blocks[0][0].arena == u32::from(ro) => {}
            other => fail(
                "DualMutableUnsegmented",
                &format!("Epoch 2 failed to pin published kv_ro block: {other:?}"),
            ),
        }
        pool.take(
            q2,
            RequestId(25),
            Request::Pin {
                owner: OwnerId(10),
                class: 0,
                at: 2,
                keys: vec![k_lent],
            },
        );
        match pool.next_completion() {
            Some((_, RequestId(25), Completion::Pinned { blocks, .. })) if blocks.is_empty() => {}
            other => fail(
                "DualMutablePrivate",
                &format!(
                    "ForeignDualMutablePin: Epoch 2 pinned foreign Epoch 1 kv_rw block: {other:?}"
                ),
            ),
        }

        // Detach OwnerId(10) so `k_pub` has refs == 1 (cache-only in `kv_ro`).
        pool.take(
            q2,
            RequestId(26),
            Request::Detach {
                owner: OwnerId(10),
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}

        // While Epoch 1 is still alive (holding unpublished `k_lent` in `kv_rw_1`), Epoch 2 grants
        // ro segment 2/1 and grows ro -> ZERO stale publish retries from Epoch 1!
        pool.grant_segments_for(
            ro,
            1,
            &[(
                Segment {
                    epoch: 2,
                    ordinal: 1,
                },
                1,
            )],
            Some(2),
        )
        .expect("grant ro 2/1");
        pool.take(
            q2,
            RequestId(27),
            Request::Resize {
                arena: u32::from(ro),
                bytes: 2 * PAGE,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q2, RequestId(27), Completion::Resized { bytes: 2 * PAGE }))
        );
        while let Some(out) = pool.next_asked() {
            if matches!(out, Output::Allocate(_)) {
                fail(
                    "DualMutableTakeoverPurge",
                    "StaleDualMutableTakeover: growing kv_ro after takeover emitted stale Epoch 1 publish Allocate",
                );
            }
        }

        // Now Epoch 1 ends (`close_region(rw1)` runs while `k_pub` is cache-only in `kv_ro`).
        pool.end(1);
        while let Some(out) = pool.next_asked() {
            if matches!(out, Output::Allocate(_)) {
                fail(
                    "DualMutableTakeoverPurge",
                    "StaleDualMutableTakeover: ending Epoch 1 emitted publish Allocate on Epoch 2",
                );
            }
        }

        // --- Hop 2: Epoch 3 opens same layout with zero kv_rw collisions & pins k_pub ---
        let nums3 = pool.admit(3, &make_dual_open(3)).expect("admit epoch 3");
        let rw3 = nums3[0].0;
        assert_ne!(rw3, rw2);
        assert_eq!(nums3[1].0, ro);
        pool.take(
            q3,
            RequestId(30),
            Request::Lease {
                arena: u32::from(ro),
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q3, RequestId(30), Completion::Done))
        );
        pool.end(2);
        pool.grant_segments_for(
            ro,
            2,
            &[(
                Segment {
                    epoch: 3,
                    ordinal: 2,
                },
                1,
            )],
            Some(3),
        )
        .expect("grant ro 3/2");
        pool.take(
            q3,
            RequestId(31),
            Request::Resize {
                arena: u32::from(rw3),
                bytes: 2 * PAGE,
            },
        );
        if pool.next_completion()
            != Some((q3, RequestId(31), Completion::Resized { bytes: 2 * PAGE }))
        {
            fail(
                "DualMutableUnsegmented",
                "Epoch 3 failed to resize unsegmented dual kv_rw",
            );
        }
        // Published `k_pub` in `kv_ro` must survive closing Epoch 1's `kv_rw_1` and Epoch 2's `kv_rw_2`.
        pool.take(
            q3,
            RequestId(32),
            Request::Attach {
                owner: OwnerId(20),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q3,
            RequestId(33),
            Request::Pin {
                owner: OwnerId(20),
                class: 0,
                at: 0,
                keys: vec![k_pub],
            },
        );
        match pool.next_completion() {
            Some((_, RequestId(33), Completion::Pinned { blocks, .. }))
                if blocks.len() == 1 && blocks[0][0].arena == u32::from(ro) => {}
            other => fail(
                "DualMutablePublishedSurvivesRwClose",
                &format!(
                    "DualMutablePublishedEvictedOnRwClose: published kv_ro block lost after writer kv_rw closed: {other:?}"
                ),
            ),
        }
        assert!(pool.segments_of(rw3).is_empty());
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 14b. `DuplicateCrossLedgerPublishOrphansRo` (`DualArenaCrossLedgerNoOrphan`)
    //      and `RetryUnpublishedRacesRwCompaction` (`DualArenaPublishCompactionExclusion`):
    //      In dual-arena split-ledger mode (`[kv_rw, kv_ro]`), compacting an
    //      unpublished block in `kv_rw` (`p1 -> p2`) and subsequently freeing a
    //      page in `kv_ro` (`retry_unpublished`) must never enqueue a duplicate
    //      cross-ledger `Publish` or race an in-flight `kv_rw` compaction, so
    //      `Resize(kv_ro, 0)` always shrinks cleanly to `0` with zero orphaned
    //      `Hold::Live` pages.
    // =========================================================================
    {
        let make_dual = || {
            let mut open = Open {
                oldest: VERSIONS.oldest(),
                newest: Some(VERSIONS.newest()),
                epoch: 1,
                trial: false,
                regions: vec![
                    OpenRegion {
                        name: "kv-rw-1".to_owned(),
                        tier: Medium::Device,
                        space: "dev-rw-1".to_owned(),
                        unit_bytes: PAGE,
                        part_bytes: PAGE,
                        reserved: 0,
                        units: 0,
                        limit: 4,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    OpenRegion {
                        name: "kv-ro".to_owned(),
                        tier: Medium::Device,
                        space: "kv-ro".to_owned(),
                        unit_bytes: PAGE,
                        part_bytes: PAGE,
                        reserved: 0,
                        units: 0,
                        limit: 4,
                        segments: Vec::new(),
                        memory: String::new(),
                    },
                    rows("slots".to_owned(), "slot-space".to_owned(), 2),
                ],
                classes: vec![kv_class(None)],
                trajectory: 0,
                groups: vec![hlse_core::storage::Group {
                    id: GroupId(0),
                    memory: "process a".to_owned(),
                    slots: 2,
                    regions: vec![vec![0, 1]],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                }],
                schedulers: vec![vec![GroupId(0)]],
            };
            let mut pool = BufferPool::new((1_000_000, 1_000_000));
            let nums = pool.admit(1, &open).expect("admit dual epoch");
            let rw = nums[0].0;
            let ro = nums[1].0;
            open.regions[1].units = 1;
            pool.grant_segments_for(
                ro,
                0,
                &[(Segment { epoch: 1, ordinal: 0 }, 2)],
                Some(1),
            )
            .expect("grant ro 1/0 (2 units)");
            let q1 = (1u32, 0u16);
            pool.take(q1, RequestId(1), Request::Resize { arena: u32::from(rw), bytes: 2 * PAGE });
            let _ = pool.next_completion();
            pool.take(q1, RequestId(2), Request::Resize { arena: u32::from(ro), bytes: PAGE });
            let _ = pool.next_completion();
            pool.take(q1, RequestId(3), Request::Attach { owner: OwnerId(1), group: GroupId(0) });
            let _ = pool.next_completion();
            pool.take(
                q1,
                RequestId(4),
                Request::Grow {
                    group: GroupId(0),
                    stamp: 1,
                    items: vec![(OwnerId(1), vec![(0, 2)])],
                },
            );
            let mut alloc = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    alloc = Some(a);
                }
            }
            Machine::take(&mut pool, alloc.expect("grow alloc").answer(vec![Some(0), Some(PAGE)]));
            let _ = pool.next_completion();
            // Commit A -> publishes into ro offset 0 (fills ro 1/1, frees rw offset 0).
            pool.take(
                q1,
                RequestId(5),
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: Key([11u8; 32]),
                    tokens: 16,
                    after: Vec::new(),
                },
            );
            let _ = pool.next_completion();
            let mut pub_a = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    pub_a = Some(a);
                }
            }
            Machine::take(&mut pool, pub_a.expect("pub A").answer(vec![Some(0)]));
            let mut mv_a = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Move(m) = out {
                    mv_a = Some(m);
                }
            }
            Machine::take(&mut pool, mv_a.expect("mv A").finished(true, Vec::new()));
            while pool.next_asked().is_some() {}
            // Commit B while ro is full -> parks in `unpublished` at `(rw, PAGE)`.
            pool.take(
                q1,
                RequestId(6),
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 1,
                    key: Key([12u8; 32]),
                    tokens: 16,
                    after: Vec::new(),
                },
            );
            let _ = pool.next_completion();
            let mut pub_b = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    pub_b = Some(a);
                }
            }
            Machine::take(&mut pool, pub_b.expect("pub B").answer(vec![None]));
            while pool.next_asked().is_some() {}
            pool.take(
                q1,
                RequestId(7),
                Request::Detach { owner: OwnerId(1), after: Vec::new() },
            );
            let _ = pool.next_completion();
            (pool, q1, rw, ro)
        };

        // Sub-case (a): Compaction `p1 -> p2` finishes and publishes `p2`, then `Freed` on `ro`
        // runs `retry_unpublished(ro)`. No duplicate publish may be queued and `Resize(ro, 0)`
        // must shrink directly to `0`.
        {
            let (mut pool, q1, rw, ro) = make_dual();
            let p1 = Page { arena: u32::from(rw), offset: PAGE, bytes: PAGE };
            let p2 = Page { arena: u32::from(rw), offset: 0, bytes: PAGE };
            pool.advance(1, GroupId(0), 1);
            let mut mig_rw = None;
            let mut others = Vec::new();
            while let Some(out) = pool.next_asked() {
                if let Output::Migrate(m) = out {
                    if m.arena() == Some(u32::from(rw)) {
                        mig_rw = Some(m);
                    } else {
                        others.push(m);
                    }
                }
            }
            for m in others {
                Machine::take(&mut pool, m.answer(Vec::new()));
            }
            Machine::take(&mut pool, mig_rw.expect("rw migrate").answer(vec![(p1, Location::Page(p2))]));
            let mut cmv = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Move(m) = out {
                    cmv = Some(m);
                }
            }
            Machine::take(&mut pool, cmv.expect("compact mv").finished(true, Vec::new()));
            let mut pub1 = None;
            let mut extra_allocs = Vec::new();
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    if pub1.is_none() {
                        pub1 = Some(a);
                    } else {
                        extra_allocs.push(a);
                    }
                }
            }
            // Grow `ro` to 2 pages -> triggers `retry_unpublished(ro)`, emitting Publish #1 when
            // compaction refreshed the parked unpublished entry in place (or queueing a duplicate
            // Publish #2 if compaction already emitted Publish #1 without clearing `unpublished`),
            // and evict A so both offset 0 and offset PAGE are distinct free slots in `ro`.
            pool.take(q1, RequestId(8), Request::Resize { arena: u32::from(ro), bytes: 2 * PAGE });
            let _ = pool.next_completion();
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    if pub1.is_none() {
                        pub1 = Some(a);
                    } else {
                        extra_allocs.push(a);
                    }
                }
            }
            let pub1 = pub1.expect("publish #1 after compaction or resize");
            pool.take(q1, RequestId(9), Request::Evict { keys: vec![Key([11u8; 32])] });
            let _ = pool.next_completion();
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    extra_allocs.push(a);
                }
            }
            // Complete Publish #1 at offset PAGE (distinct from offset 0!).
            Machine::take(&mut pool, pub1.answer(vec![Some(PAGE)]));
            let mut mvs = Vec::new();
            while let Some(out) = pool.next_asked() {
                match out {
                    Output::Move(m) => mvs.push(m),
                    Output::Allocate(a) => extra_allocs.push(a),
                    _ => {}
                }
            }
            for mv in mvs {
                Machine::take(&mut pool, mv.finished(true, Vec::new()));
            }
            // Drain any duplicate queued Publish #2 (if mutated) at free offset 0 to prove it
            // orphans `(ro, 0)` as `Hold::Live` forever when the guards are disabled.
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    extra_allocs.push(a);
                }
            }
            for dup in extra_allocs {
                Machine::take(&mut pool, dup.answer(vec![Some(0)]));
                let mut dup_mvs = Vec::new();
                while let Some(out) = pool.next_asked() {
                    if let Output::Move(m) = out {
                        dup_mvs.push(m);
                    }
                }
                for mv in dup_mvs {
                    Machine::take(&mut pool, mv.finished(true, Vec::new()));
                }
                while pool.next_asked().is_some() {}
            }
            // Shrink `kv_ro` to 0: must return `bytes == 0` with zero orphaned `Hold::Live` pages.
            pool.take(q1, RequestId(10), Request::Resize { arena: u32::from(ro), bytes: 0 });
            match pool.next_completion() {
                Some((_, RequestId(10), Completion::Resized { bytes: 0 })) => {}
                other => fail(
                    "DualArenaCrossLedgerNoOrphan",
                    &format!("DuplicateCrossLedgerPublishOrphansRo: Resize(ro, 0) returned {other:?}"),
                ),
            }
            assert!(pool.check().is_ok());
        }

        // Sub-case (b): `retry_unpublished(ro)` fires while `rw` compaction `p1 -> p2` is still
        // in flight: it must defer instead of submitting a competing `Publish(p1)`.
        {
            let (mut pool, q1, rw, ro) = make_dual();
            let p1 = Page { arena: u32::from(rw), offset: PAGE, bytes: PAGE };
            let p2 = Page { arena: u32::from(rw), offset: 0, bytes: PAGE };
            pool.advance(1, GroupId(0), 1);
            let mut mig_rw = None;
            let mut others = Vec::new();
            while let Some(out) = pool.next_asked() {
                if let Output::Migrate(m) = out {
                    if m.arena() == Some(u32::from(rw)) {
                        mig_rw = Some(m);
                    } else {
                        others.push(m);
                    }
                }
            }
            for m in others {
                Machine::take(&mut pool, m.answer(Vec::new()));
            }
            Machine::take(&mut pool, mig_rw.expect("rw migrate").answer(vec![(p1, Location::Page(p2))]));
            let mut cmv = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Move(m) = out {
                    cmv = Some(m);
                }
            }
            let cmv = cmv.expect("in-flight compact mv");
            pool.take(q1, RequestId(8), Request::Evict { keys: vec![Key([11u8; 32])] });
            let _ = pool.next_completion();
            while let Some(out) = pool.next_asked() {
                if matches!(out, Output::Allocate(_)) {
                    fail(
                        "DualArenaPublishCompactionExclusion",
                        "RetryUnpublishedRacesRwCompaction: emitted Publish(p1) while p1 -> p2 compaction is in flight",
                    );
                }
            }
            Machine::take(&mut pool, cmv.finished(true, Vec::new()));
            let mut pub_after = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    pub_after = Some(a);
                }
            }
            Machine::take(&mut pool, pub_after.expect("publish p2").answer(vec![Some(0)]));
            let mut mv_after = None;
            while let Some(out) = pool.next_asked() {
                if let Output::Move(m) = out {
                    mv_after = Some(m);
                }
            }
            Machine::take(&mut pool, mv_after.expect("mv p2").finished(true, Vec::new()));
            while pool.next_asked().is_some() {}
            pool.take(q1, RequestId(9), Request::Resize { arena: u32::from(ro), bytes: 0 });
            if pool.next_completion() != Some((q1, RequestId(9), Completion::Resized { bytes: 0 })) {
                fail(
                    "DualArenaPublishCompactionExclusion",
                    "Resize(ro, 0) did not reach 0 after deferred publish",
                );
            }
            assert!(pool.check().is_ok());
        }
    }

    // =========================================================================
    // 25. HardFaultPreservesRetainedImmutable:
    //     When the sole serving dual-arena session ends (`pool.end(1)`) while
    //     `kv_ro` still holds retained segments, `BufferPool` preserves `kv_ro`
    //     and its published cached blocks across the zero-session gap while
    //     draining and zero-shrinking `kv_rw`; a relaunched session lists and
    //     zero-copy pins published `kv_ro` blocks and misses dead `kv_rw`
    //     blocks; and orphaned segment reclaim (`withdraw_segment_for(..., None)`)
    //     retires both `kv_ro` and its paired `kv_rw`.
    // =========================================================================
    {
        let make_dual_open = |epoch: u64| Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "dev-rw".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 6,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "dev-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 6,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows("slots".to_owned(), "slot-space".to_owned(), 2),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };

        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let nums1 = pool.admit(1, &make_dual_open(1)).expect("admit epoch 1");
        let rw = nums1[0].0;
        let ro = nums1[1].0;
        let seg0 = Segment {
            epoch: 1,
            ordinal: 0,
        };
        pool.grant_segments_for(ro, 0, &[(seg0, 1)], Some(1))
            .expect("grant ro 1/0");

        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        pool.take(
            q1,
            RequestId(1),
            Request::Resize {
                arena: u32::from(rw),
                bytes: 2 * PAGE,
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q1,
            RequestId(2),
            Request::Resize {
                arena: u32::from(ro),
                bytes: PAGE,
            },
        );
        let _ = pool.next_completion();

        let k_pub = Key([41u8; 32]);
        let k_rw = Key([42u8; 32]);

        pool.take(
            q1,
            RequestId(3),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q1,
            RequestId(4),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 2)])],
            },
        );
        if let Some(Output::Allocate(a)) = pool.next_asked() {
            Machine::take(&mut pool, a.answer(vec![Some(0), Some(PAGE)]));
        }
        let _ = pool.next_completion();

        pool.take(
            q1,
            RequestId(5),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k_pub,
                tokens: 1,
                after: Vec::new(),
            },
        );
        let _ = pool.next_completion();
        while let Some(out) = pool.next_asked() {
            if let Output::Allocate(pub_a) = out {
                Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
                break;
            }
        }
        while let Some(out) = pool.next_asked() {
            if let Output::Move(mv) = out {
                Machine::take(&mut pool, mv.finished(true, Vec::new()));
                break;
            }
        }
        while pool.next_asked().is_some() {}

        pool.take(
            q1,
            RequestId(6),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 1,
                key: k_rw,
                tokens: 1,
                after: Vec::new(),
            },
        );
        let _ = pool.next_completion();
        while let Some(out) = pool.next_asked() {
            if let Output::Allocate(pub_b) = out {
                Machine::take(&mut pool, pub_b.answer(vec![None]));
                break;
            }
        }
        while pool.next_asked().is_some() {}

        // Sole session ends (`SIGKILL` hard fault -> zero open sessions): retained `kv_ro` stays
        // open while epoch-private `kv_rw` retires immediately without evicting published `kv_ro`
        // blocks.
        pool.end(1);
        while pool.next_asked().is_some() {}
        if pool.retired(ro) || !pool.retired(rw) {
            fail(
                "HardFaultPreservesRetainedImmutable",
                &format!(
                    "expected kv_ro open and dead kv_rw retired after sole-session end: ro_retired={} rw_retired={}",
                    pool.retired(ro),
                    pool.retired(rw),
                ),
            );
        }

        // Relaunched session re-admits same layout and must list + pin `k_pub` zero-copy.
        let nums2 = pool.admit(2, &make_dual_open(1)).expect("admit relaunch");
        if nums2[0] != (rw, 0) || nums2[1] != (ro, 1) {
            fail(
                "HardFaultPreservesRetainedImmutable",
                &format!(
                    "unexpected reopened units after sole-session end: rw={:?} ro={:?}",
                    nums2[0], nums2[1]
                ),
            );
        }
        pool.take(q2, RequestId(20), Request::List);
        match pool.next_completion() {
            Some((_, RequestId(20), Completion::Listing { keys }))
                if keys.len() == 1 && keys[0].0 == k_pub && keys[0].4 != 0 => {}
            other => fail(
                "HardFaultPreservesRetainedImmutable",
                &format!("relaunch List lost retained kv_ro block or leaked kv_rw: {other:?}"),
            ),
        }
        pool.take(
            q2,
            RequestId(21),
            Request::Attach {
                owner: OwnerId(2),
                group: GroupId(0),
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q2,
            RequestId(22),
            Request::Pin {
                owner: OwnerId(2),
                class: 0,
                at: 0,
                keys: vec![k_pub, k_rw],
            },
        );
        match pool.next_completion() {
            Some((_, RequestId(22), Completion::Pinned { blocks, .. }))
                if blocks.len() == 1 && blocks[0][0].arena == u32::from(ro) => {}
            other => fail(
                "HardFaultPreservesRetainedImmutable",
                &format!("relaunch Pin failed to hit retained kv_ro block: {other:?}"),
            ),
        }

        // End relaunch and reclaim orphaned segment -> both `ro` and `rw` must retire cleanly.
        pool.end(2);
        while pool.next_asked().is_some() {}
        if let Err(err) = pool.withdraw_segment_for(ro, seg0, None) {
            fail(
                "HardFaultPreservesRetainedImmutable",
                &format!("reclaim withdraw_segment_for refused retained kv_ro: {err}"),
            );
        }
        if !pool.retired(ro) || !pool.retired(rw) {
            fail(
                "HardFaultPreservesRetainedImmutable",
                "reclaim of final segment did not retire both kv_ro and paired kv_rw",
            );
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 17. `HostLoadRelocatesToImmutable` (LoadSkipsDualPublish):
    //     Non-trial host-tier `Request::Load` in dual-arena mode (`[kv_rw, kv_ro]`)
    //     must emit a copy-on-publish `Output::Allocate` targeting `kv_ro` once the
    //     load finishes so reloaded prefix blocks receive read-only protection and
    //     do not remain stranded in `kv_rw`.
    // =========================================================================
    {
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: "kv-rw".to_owned(),
                    tier: Medium::Device,
                    space: "dev-rw".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 6,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "dev-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 6,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows("slots".to_owned(), "slot-space".to_owned(), 2),
                OpenRegion {
                    name: "host".to_owned(),
                    tier: Medium::Host,
                    space: "host-space".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 4,
                    limit: 4,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![kv_class(Some((3u8, 1u32)))],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };

        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let nums = pool.admit(1, &open).expect("admit dual host session");
        let rw = nums[0].0;
        let ro = nums[1].0;
        pool.grant_segments_for(
            ro,
            0,
            &[(
                Segment {
                    epoch: 1,
                    ordinal: 0,
                },
                2,
            )],
            Some(1),
        )
        .expect("grant ro segments");
        let q1 = (1u32, 0u16);
        pool.take(
            q1,
            RequestId(1),
            Request::Resize {
                arena: u32::from(rw),
                bytes: 2 * PAGE,
            },
        );
        pool.take(
            q1,
            RequestId(2),
            Request::Resize {
                arena: u32::from(ro),
                bytes: 2 * PAGE,
            },
        );
        while pool.next_completion().is_some() {}

        let k_host = Key([42u8; 32]);
        pool.take(
            q1,
            RequestId(3),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        pool.take(
            q1,
            RequestId(4),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 1)])],
            },
        );
        if let Some(Output::Allocate(a)) = pool.next_asked() {
            Machine::take(&mut pool, a.answer(vec![Some(0)]));
        }
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(5),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k_host,
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        while let Some(out) = pool.next_asked() {
            match out {
                Output::Fixed { .. } => continue,
                Output::Allocate(pub_a) => {
                    Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
                    while let Some(mv_out) = pool.next_asked() {
                        match mv_out {
                            Output::Fixed { .. } => continue,
                            Output::Move(mv) => {
                                Machine::take(&mut pool, mv.finished(true, Vec::new()));
                                break;
                            }
                            _ => break,
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        while pool.next_asked().is_some() {}

        pool.take(
            q1,
            RequestId(6),
            Request::Store {
                group: GroupId(0),
                keys: vec![k_host],
                tier: Medium::Host,
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(7),
            Request::Finish {
                copy: RequestId(6),
                ok: true,
                after: Vec::new(),
            },
        );
        pool.take(
            q1,
            RequestId(8),
            Request::Detach {
                owner: OwnerId(1),
                after: Vec::new(),
            },
        );
        pool.take(q1, RequestId(9), Request::Evict { keys: vec![k_host] });
        while pool.next_completion().is_some() {}
        while pool.next_asked().is_some() {}

        pool.take(
            q1,
            RequestId(10),
            Request::Attach {
                owner: OwnerId(2),
                group: GroupId(0),
            },
        );
        pool.take(
            q1,
            RequestId(11),
            Request::Load {
                owner: OwnerId(2),
                class: 0,
                at: 0,
                keys: vec![k_host],
            },
        );
        if let Some(Output::Allocate(a)) = pool.next_asked() {
            Machine::take(&mut pool, a.answer(vec![Some(PAGE)]));
        }
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(12),
            Request::Finish {
                copy: RequestId(11),
                ok: true,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}

        let mut published_to_ro = false;
        while let Some(out) = pool.next_asked() {
            if let Output::Allocate(a) = out
                && a.demands().iter().any(|d| d.arena == u32::from(ro))
            {
                published_to_ro = true;
            }
        }
        if !published_to_ro {
            fail(
                "HostLoadRelocatesToImmutable",
                "LoadSkipsDualPublish: host-loaded block remained in kv_rw without publish Allocate to kv_ro",
            );
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 26. `StrandedUnheldImportedOnShortage` (`ShortageReclaimsUnheldImported`):
    //     When a paged region hits `Shortage` while unheld (`refs == 1`)
    //     `imported_sources` entries from detached pre-copy holders occupy it
    //     (with the lender session still open), `BufferPool::short` must emit
    //     `Completion::Shortage` strictly before `Completion::Freed`, reclaim
    //     only the short session's unheld entries in that region, and allow
    //     the immediate retry to succeed.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        rig.open_with_encoding(1, 1, false, 4, 4, None, [1u8; 32]);
        let (kv2, _, _) = rig.open_with_encoding(2, 2, false, 1, 4, None, [2u8; 32]);
        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);

        rig.attach(q1, 1, GroupId(0));
        rig.placed(q1, 1);
        assert_eq!(rig.commit(q1, 1, Vec::new()), Some(Completion::Committed));
        assert_eq!(
            rig.take(
                q1,
                Request::Lend {
                    owner: OwnerId(1),
                    lease: 100_000,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Done)
        );

        // Session 2 (1-page kv region) imports pos 0 into a pre-copy holder and detaches it.
        rig.attach(q2, 10, GroupId(0));
        let imp_id = rig.next_id();
        let comp = rig.take(
            q2,
            Request::Import {
                owner: OwnerId(10),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        assert!(comp.is_none());
        assert_eq!(rig.pool.next_started(), Some((q2, imp_id)));
        rig.pool.ended((q2, imp_id), true);
        rig.settle();
        assert!(matches!(
            rig.completion(q2, imp_id),
            Some(Completion::Imported { .. })
        ));
        let _ = rig.take(
            q2,
            Request::Detach {
                owner: OwnerId(10),
                after: Vec::new(),
            },
        );
        assert_eq!(rig.pool.imported_sources_for(2), 1);

        // Session 2's 1-page region is now 100% occupied by the unheld `imported_sources` entry.
        // Growing owner 11 hits `Shortage` and MUST reclaim the unheld entry via `Completion::Freed`.
        rig.attach(q2, 11, GroupId(0));
        let short_grow = rig.take(
            q2,
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(11), vec![(0, 1)])],
            },
        );
        assert!(matches!(short_grow, Some(Completion::Shortage { .. })));
        if rig.pool.imported_sources_for(2) != 0 {
            fail(
                "ShortageReclaimsUnheldImported",
                &format!(
                    "StrandedUnheldImportedOnShortage: {} unheld imported_sources entries remained after Shortage in region {kv2}",
                    rig.pool.imported_sources_for(2)
                ),
            );
        }
        let retry_grow = rig.take(
            q2,
            Request::Grow {
                group: GroupId(0),
                stamp: 2,
                items: vec![(OwnerId(11), vec![(0, 1)])],
            },
        );
        if !matches!(retry_grow, Some(Completion::Place { .. })) {
            fail(
                "ShortageReclaimsUnheldImported",
                &format!("retry Grow after Shortage failed: {retry_grow:?}"),
            );
        }
        assert!(rig.pool.check().is_ok());
    }

    // =========================================================================
    // 19. `MinimalCopyDualArenaPartition` (DualMutableSkippedByOwners):
    //     In same-layout dual-arena mode (`[kv_rw, kv_ro]`), `Request::Owners`
    //     must skip blocks published in shared `kv_ro` (adopted zero-copy by
    //     `Request::Take`) while listing committed blocks still in Epoch 1's
    //     epoch-private `kv_rw_1` (both unpublished shared and duplicate
    //     private), never skipping the whole group solely because `kv_ro` matches.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let make_dual_open = |epoch: u64| Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: format!("mc-kv-rw-{epoch}"),
                    tier: Medium::Device,
                    space: format!("mc-dev-rw-{epoch}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "mc-kv-ro".to_owned(),
                    tier: Medium::Device,
                    space: "mc-dev-ro".to_owned(),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 0,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows("mc-slots".to_owned(), "mc-slot-space".to_owned(), 2),
            ],
            classes: vec![kv_class(None)],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: "m0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };

        let nums1 = pool.admit(1, &make_dual_open(1)).expect("admit epoch 1");
        let rw1 = nums1[0].0;
        let ro = nums1[1].0;
        pool.grant_segments_for(
            ro,
            0,
            &[(
                Segment {
                    epoch: 1,
                    ordinal: 0,
                },
                1,
            )],
            Some(1),
        )
        .expect("grant 1 ro page");

        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        let next_alloc = |pool: &mut BufferPool| -> Option<hlse_core::buffer_pool::Allocate> {
            while let Some(out) = pool.next_asked() {
                if let Output::Allocate(a) = out {
                    return Some(a);
                }
            }
            None
        };

        pool.take(
            q1,
            RequestId(1),
            Request::Resize {
                arena: u32::from(rw1),
                bytes: 4 * PAGE,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(1), Completion::Resized { bytes: 4 * PAGE }))
        );
        pool.take(
            q1,
            RequestId(2),
            Request::Resize {
                arena: u32::from(ro),
                bytes: PAGE,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(2), Completion::Resized { bytes: PAGE }))
        );

        // Epoch 1 running owner 1 holds 4 positions:
        //   0: published in kv_ro (zero-copy Take)
        //   1: committed unpublished in kv_rw_1 (Held::Shared, LEDGER_MUTABLE)
        //   2: committed duplicate in kv_rw_1 (Held::Private, block_committed == true)
        //   3: uncommitted private tail in kv_rw_1
        pool.take(
            q1,
            RequestId(3),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(4),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 4)])],
            },
        );
        let a1 = next_alloc(&mut pool).expect("rw1 grow alloc");
        Machine::take(
            &mut pool,
            a1.answer(vec![Some(0), Some(PAGE), Some(2 * PAGE), Some(3 * PAGE)]),
        );
        while pool.next_completion().is_some() {}

        let k0 = Key([0xA0u8; 32]);
        let k1 = Key([0xA1u8; 32]);
        pool.take(
            q1,
            RequestId(5),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k0,
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        let p0 = next_alloc(&mut pool).expect("publish k0 to kv_ro");
        Machine::take(&mut pool, p0.answer(vec![Some(0)]));
        while let Some(out) = pool.next_asked() {
            if let Output::Move(mv) = out {
                Machine::take(&mut pool, mv.finished(true, Vec::new()));
            }
        }

        // Pos 1 stays unpublished in kv_rw_1 (`kv_ro` full -> None).
        pool.take(
            q1,
            RequestId(6),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 1,
                key: k1,
                tokens: 1,
                after: Vec::new(),
            },
        );
        while pool.next_completion().is_some() {}
        if let Some(p1) = next_alloc(&mut pool) {
            Machine::take(&mut pool, p1.answer(vec![None]));
        }
        while pool.next_asked().is_some() {}

        // Pos 2 commits duplicate `k0` -> committed private block in kv_rw_1.
        pool.take(
            q1,
            RequestId(7),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 2,
                key: k0,
                tokens: 1,
                after: Vec::new(),
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(7), Completion::Duplicate))
        );
        while pool.next_asked().is_some() {}

        // Epoch 2 opens same layout (`kv_rw_2 != kv_rw_1`, shared `kv_ro`).
        let nums2 = pool.admit(2, &make_dual_open(2)).expect("admit epoch 2");
        assert_ne!(nums2[0].0, rw1);
        assert_eq!(nums2[1].0, ro);
        pool.take(
            q2,
            RequestId(20),
            Request::Lease {
                arena: u32::from(ro),
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q2, RequestId(20), Completion::Done))
        );
        while pool.next_asked().is_some() {}

        pool.take(q2, RequestId(21), Request::Owners);
        let expected_runs = vec![(1u32, OwnerId(1), 0u8, 1u32, 2u32)];
        match pool.next_completion() {
            Some((_, RequestId(21), Completion::Owners { runs })) if runs == expected_runs => {}
            other => fail(
                "MinimalCopyDualArenaPartition",
                &format!(
                    "DualMutableSkippedByOwners: expected Owners runs {expected_runs:?}, got {other:?}"
                ),
            ),
        }

        // Verify complement: after Lend, `Request::Take` adopts exactly pos 0 (kv_ro) and stops at pos 1.
        pool.take(
            q1,
            RequestId(8),
            Request::Lend {
                owner: OwnerId(1),
                lease: 1_000,
                after: Vec::new(),
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(8), Completion::Done))
        );
        pool.take(
            q2,
            RequestId(22),
            Request::Attach {
                owner: OwnerId(10),
                group: GroupId(0),
            },
        );
        while pool.next_completion().is_some() {}
        pool.take(
            q2,
            RequestId(23),
            Request::Take {
                owner: OwnerId(10),
                session: 1,
                lent: OwnerId(1),
                class: 0,
                at: 0,
                count: 4,
            },
        );
        match pool.next_completion() {
            Some((_, RequestId(23), Completion::Taken { blocks }))
                if blocks.len() == 1 && blocks[0][0].arena == u32::from(ro) => {}
            other => fail(
                "MinimalCopyDualArenaPartition",
                &format!("Take complement mismatch on kv_ro/kv_rw partition: {other:?}"),
            ),
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 20. `CrossReprPrefixCommitToCache` (CrossReprCommitRefusesImported):
    //     A cross-representation imported block mounted as `Held::Shared` in
    //     `imported_sources` must promote atomically via `Request::Commit`
    //     (`after: []`) into `self.cache` and publish to dual-arena `kv_ro`,
    //     leaving co-mounted `precopy` holders valid and clearing
    //     `imported_sources` so fresh requests hit `Request::Pin` in `kv_ro`.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let make_epoch = |epoch: u64, repr_tag: u8| Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                OpenRegion {
                    name: format!("b2a-h-rw-{epoch}"),
                    tier: Medium::Device,
                    space: format!("b2a-h-dev-rw-{epoch}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 8,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: format!("b2a-h-ro-{epoch}"),
                    tier: Medium::Device,
                    space: format!("b2a-h-dev-ro-{epoch}"),
                    unit_bytes: PAGE,
                    part_bytes: PAGE,
                    reserved: 0,
                    units: 8,
                    limit: 8,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                rows(
                    format!("b2a-h-slots-{epoch}"),
                    format!("b2a-h-slot-space-{epoch}"),
                    4,
                ),
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [repr_tag; 32],
                encoding: [0x33u8; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(PAGE, PAGE)],
            }],
            trajectory: 0,
            groups: vec![hlse_core::storage::Group {
                id: GroupId(0),
                memory: format!("b2a-h-m-{epoch}"),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: vec![vec![("host".to_owned(), 0)]],
            }],
            schedulers: vec![vec![GroupId(0)]],
        };

        let nums1 = pool.admit(1, &make_epoch(1, 1)).expect("admit epoch 1");
        let nums2 = pool.admit(2, &make_epoch(2, 2)).expect("admit epoch 2");
        let rw1 = nums1[0].0;
        let ro1 = nums1[1].0;
        let rw2 = nums2[0].0;
        let ro2 = nums2[1].0;
        let mut free: std::collections::BTreeMap<u32, std::collections::BTreeSet<u64>> =
            std::collections::BTreeMap::new();
        for a in [rw1, ro1, rw2, ro2] {
            free.insert(u32::from(a), (1..=7u64).map(|p| p * PAGE).collect());
        }
        let drain_asked = |pool: &mut BufferPool,
                           free: &mut std::collections::BTreeMap<
                               u32,
                               std::collections::BTreeSet<u64>,
                           >| {
            while let Some(out) = pool.next_asked() {
                match out {
                    Output::Allocate(a) => {
                        let arena = a.demands()[0].arena;
                        let set = free.entry(arena).or_default();
                        let ans: Vec<Option<u64>> =
                            a.demands().iter().map(|_| set.pop_first()).collect();
                        Machine::take(pool, a.answer(ans));
                    }
                    Output::Move(mv) => {
                        Machine::take(pool, mv.finished(true, Vec::new()));
                    }
                    Output::Migrate(m) => {
                        Machine::take(pool, m.answer(Vec::new()));
                    }
                    _ => {}
                }
            }
        };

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
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(2),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 1)])],
            },
        );
        drain_asked(&mut pool, &mut free);
        while pool.next_completion().is_some() {}
        pool.take(
            q1,
            RequestId(3),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: Key([0xC1u8; 32]),
                tokens: 1,
                after: Vec::new(),
            },
        );
        drain_asked(&mut pool, &mut free);
        while pool.next_completion().is_some() {}

        // Epoch 2 Owners 10 (precopy) and 11 (prefix seed) import cross-repr block into `imported_sources`.
        for (req, ow) in [(10u64, 10u64), (11, 11), (12, 12)] {
            pool.take(
                q2,
                RequestId(req),
                Request::Attach {
                    owner: OwnerId(ow),
                    group: GroupId(0),
                },
            );
            while pool.next_completion().is_some() {}
        }
        pool.take(
            q2,
            RequestId(13),
            Request::Import {
                owner: OwnerId(10),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        drain_asked(&mut pool, &mut free);
        assert_eq!(pool.next_started(), Some((q2, RequestId(13))));
        pool.ended((q2, RequestId(13)), true);
        drain_asked(&mut pool, &mut free);
        while pool.next_completion().is_some() {}

        pool.take(
            q2,
            RequestId(14),
            Request::Import {
                owner: OwnerId(11),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        drain_asked(&mut pool, &mut free);
        while pool.next_completion().is_some() {}
        assert_eq!(pool.imported_sources_for(2), 1);

        // Promote imported block directly into Epoch 2's cache and `kv_ro`.
        let k_target = Key([0xC2u8; 32]);
        pool.take(
            q2,
            RequestId(15),
            Request::Commit {
                owner: OwnerId(11),
                class: 0,
                at: 0,
                key: k_target,
                tokens: 1,
                after: Vec::new(),
            },
        );
        drain_asked(&mut pool, &mut free);
        match pool.next_completion() {
            Some((_, RequestId(15), Completion::Committed)) => {}
            other => fail(
                "CrossReprPrefixCommitToCache",
                &format!("CrossReprCommitRefusesImported: expected Committed, got {other:?}"),
            ),
        }
        if pool.imported_sources_for(2) != 0 {
            fail(
                "CrossReprPrefixCommitToCache",
                "promoted block remained in imported_sources",
            );
        }
        pool.take(
            q2,
            RequestId(16),
            Request::Pin {
                owner: OwnerId(12),
                class: 0,
                at: 0,
                keys: vec![k_target],
            },
        );
        match pool.next_completion() {
            Some((_, RequestId(16), Completion::Pinned { blocks, .. }))
                if blocks.len() == 1 && blocks[0][0].arena == u32::from(ro2) => {}
            other => fail(
                "CrossReprPrefixCommitToCache",
                &format!("fresh Pin after cross-repr commit missed ro2: {other:?}"),
            ),
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 32. Bounded maintenance queue invariants:
    //     - `SnapshotRequiresQuiescentMaintenance`: `snapshot()` refuses while
    //       bounded maintenance is pending and succeeds once drained, with
    //       high-priority requests interleaving under R1 monotonic numbering.
    //     - `CloseDropsClientMaintenance`: `close(client)` drops queued
    //       maintenance belonging to the closing session.
    // =========================================================================
    {
        let mut rig = Rig::new((1_000_000, 1_000_000));
        let (_kv, _, _) = rig.open(1, 1, false, 4, 4, None);
        let q = (1u32, 0u16);
        rig.attach(q, 1, GroupId(0));
        rig.attach(q, 2, GroupId(0));
        rig.placed(q, 1);
        rig.placed(q, 2);
        let ka = Key([0xA1u8; 32]);
        let kb = Key([0xA2u8; 32]);
        assert_eq!(
            rig.take(
                q,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: ka,
                    tokens: 1,
                    after: Vec::new(),
                },
            ),
            Some(Completion::Committed)
        );
        assert_eq!(
            rig.take(
                q,
                Request::Commit {
                    owner: OwnerId(2),
                    class: 0,
                    at: 0,
                    key: kb,
                    tokens: 1,
                    after: Vec::new(),
                },
            ),
            Some(Completion::Committed)
        );

        // Enqueue a bounded List (budget=0) so maintenance stays queued.
        rig.seq += 1;
        let list_id = RequestId(rig.seq);
        rig.pool.take_budgeted(q, list_id, Request::List, 0);
        if !rig.pool.has_pending_maintenance() {
            fail(
                "SnapshotRequiresQuiescentMaintenance",
                "budget=0 List did not enqueue maintenance",
            );
        }
        if rig.pool.snapshot().is_ok() {
            fail(
                "SnapshotRequiresQuiescentMaintenance",
                "snapshot succeeded while bounded maintenance remained pending",
            );
        }

        // Interleave a high-priority Pin on the same queue pair while List is pending.
        rig.attach(q, 3, GroupId(0));
        rig.seq += 1;
        let pin_id = RequestId(rig.seq);
        rig.pool.take_budgeted(
            q,
            pin_id,
            Request::Pin {
                owner: OwnerId(3),
                class: 0,
                at: 0,
                keys: vec![ka],
            },
            1,
        );
        rig.settle();
        let pin_res = rig.completion(q, pin_id);
        assert!(
            matches!(pin_res, Some(Completion::Pinned { ref blocks, .. }) if blocks.len() == 1)
        );

        // Step List 1 entry at a time to completion; snapshot succeeds once drained.
        let mut steps = 0usize;
        while rig.pool.step_maintenance(1) {
            steps += 1;
            assert!(steps < 16);
        }
        rig.settle();
        let list_res = rig.completion(q, list_id);
        assert!(matches!(list_res, Some(Completion::Listing { ref keys }) if keys.len() == 2));
        assert!(rig.pool.snapshot().is_ok());
        assert!(rig.pool.check().is_ok());

        // Queue another List for session 1, then close session 1: maintenance must be dropped.
        rig.seq += 1;
        let stale_list = RequestId(rig.seq);
        rig.pool.take_budgeted(q, stale_list, Request::List, 0);
        assert!(rig.pool.has_pending_maintenance());
        rig.pool.close(1);
        if rig.pool.has_pending_maintenance() {
            fail(
                "CloseDropsClientMaintenance",
                "close(client) left queued maintenance for closed session",
            );
        }
        assert!(!rig.pool.step_maintenance(16));
        assert!(rig.pool.check().is_ok());
    }
}
