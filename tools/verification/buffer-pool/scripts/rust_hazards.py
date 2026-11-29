#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard verification runner for `BufferPool` (`core/src/buffer_pool/`).

Covers the 12 hazards listed in `tools/verification/buffer-pool/scripts/suite.sh`:
  - H1  (`TaskIsolation`): Detach prematurely drops in-flight import write blocks
  - H3  (`CopyIsolation`): Failed copy Finish settles without waiting for stamps
  - H4  (`Exactness`): Store reports Stored before any host copy has run
  - H5  (`CopyIsolation|FreeUnheld`): Detach drops in-flight worker copies while running
  - H6  (`TaskFinality`): Tier task deadline never fires in `tick()`
  - H7  (`WriteIsolation|ReadIsolation`): Owner lookup ignores session/client ownership
  - H8  (`WriteIsolation|ReadIsolation`): Release/Detach gives blocks up before stamp reached
  - H10 (`WriteIsolation|SharedUnwritten`): Commit publishes shared block before stamp reached
  - H11 (`Exactness`): Evict claims key evicted while leaving it cached
  - H12 (`NoLeak`): Evicted block leaves cache without giving its page back to the allocator
  - H13 (`CopyFinality`): Worker copy give-up (`Finish { ok: false }`) is refused
  - H14 (`ReadIsolation`): Replicate hands pages to reader before crossing copies to its memory

The harness drives the pool as a Storage Server does: a KV class of one page a block in each
session's arena, `Grow` for a step's blocks, and an allocator that answers every question with
the lowest free pages of the arena and takes freed pages back.

Every hazard applies a surgical 1-guard mutation to a temporary copy of shipped
`core/src/buffer_pool/*.rs` (verified verbatim against shipped source;
workspace files are NEVER touched). Compiles ONLY `(collections, handles, fault,
key, sha256, storage, machine, buffer_pool)` via `rustc --edition=2024 -C panic=abort`
(WITHOUT `--cfg feature="serde"`) against cached `vstd`/`verus_builtin`/
`verus_builtin_macros` rlibs, reusing `tools/verification/rust_hazards.py`.

Usage:
    rust_hazards.py [--deps-dir DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
VERIF_DIR = MODEL_DIR.parent
sys.path = [str(VERIF_DIR)] + [
    p for p in sys.path if Path(p or ".").resolve() != HERE
]

import rust_hazards as shared_hazards  # noqa: E402

BUFFER_POOL_HARNESS_RS = r"""
use std::collections::{BTreeMap, BTreeSet};

use evoserve_core::Machine;
use evoserve_core::buffer_pool::{BufferPool, Class, Output};
use evoserve_core::key::Key;
use evoserve_core::storage::{
    Cause, Completion, Context, GroupId, Lender, Medium, Open, OwnerId, Region as OpenRegion,
    Request, RequestId, TransportCode, VERSIONS,
};

/// The bytes of a KV page: one page a block of the paged KV class.
const PAGE: u64 = 64;

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn k1() -> Key {
    Key([1u8; 32])
}

/// The KV class: an appended context of one position and one page a block, with a host copy of
/// one unit when the session has a host region.
fn kv_class(host: Option<(u8, u32)>) -> Class {
    Class {
        units: 1,
        host,
        tensors: [0u8; 32],
        encoding: [0u8; 32],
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
        let mut regions = vec![
            arena(format!("kv-{client}"), format!("dev-{client}"), pages),
            rows(format!("slots-{client}"), format!("slot-space-{client}"), slot_units),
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
            classes: vec![kv_class(host)],
            trajectory: 0,
            groups: vec![evoserve_core::storage::Group {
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
        self.numbers.insert(client, nums.iter().map(|(number, _)| *number).collect());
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
                Output::Refused { .. } => continue,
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
        let at = self.pending.iter().position(|(queue, of, _)| *queue == q && *of == id)?;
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
        let attached = self.take(q, Request::Attach { owner: OwnerId(owner), group });
        assert!(matches!(attached, Some(Completion::Attached { .. })), "attach: {attached:?}");
    }

    fn placed(&mut self, q: (u32, u16), owner: u64) {
        let grown = self.grow(q, owner);
        assert!(matches!(grown, Some(Completion::Place { .. })), "grow: {grown:?}");
    }

    fn commit(&mut self, q: (u32, u16), owner: u64, after: Vec<(GroupId, u64)>) -> Option<Completion> {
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

    fn release(&mut self, q: (u32, u16), owner: u64, after: Vec<(GroupId, u64)>) -> Option<Completion> {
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
        assert!(comp.is_none(), "import should start asynchronously: {comp:?}");
        assert_eq!(rig.pool.next_started(), Some((q, import)));
        assert_eq!(rig.free_pages(kv), 0, "the page is the import's");

        // Detach owner 2 while the Transfer Server's import task is still writing its block.
        let det = rig.take(q, Request::Detach { owner: OwnerId(2), after: Vec::new() });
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
        let cross = rig.take(q2, Request::Detach { owner: OwnerId(1), after: Vec::new() });
        if cross != Some(Completion::Refused { cause: Cause::Owner }) || rig.free_pages(kv) != 0 {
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
        let pin = rig.take(q, Request::Pin { owner: OwnerId(2), class: 0, at: 0, keys: vec![k1()] });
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
        let copy = rig.take(q, Request::Clone { owner: OwnerId(1), class: 0, at: 0, key: k1() });
        assert!(matches!(copy, Some(Completion::Copy { .. })), "clone: {copy:?}");
        // Scheduler gives up the stalled copy (`ok: false`, empty `after` so H3 does not trigger here).
        let give_up = rig.take(q, Request::Finish { copy: clone, ok: false, after: Vec::new() });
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
        let copy = rig.take(q, Request::Clone { owner: OwnerId(1), class: 0, at: 0, key: k1() });
        assert!(matches!(copy, Some(Completion::Copy { .. })), "clone: {copy:?}");
        // Batch 2 runs the copy (`completed == 1`); Finish(ok=false) carries stamp 2.
        let finish = rig.next_id();
        let fin = rig.take(q, Request::Finish { copy: clone, ok: false, after: vec![(GroupId(0), 2)] });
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
        let copy = rig.take(q, Request::Clone { owner: OwnerId(1), class: 0, at: 0, key: k1() });
        assert!(matches!(copy, Some(Completion::Copy { .. })), "clone: {copy:?}");
        assert_eq!(rig.free_pages(kv), 0);

        // Detach owner 1 while the clone copy is still in flight on the worker.
        let det = rig.take(q, Request::Detach { owner: OwnerId(1), after: Vec::new() });
        assert_eq!(det, Some(Completion::Done));
        if rig.pool.listing("d").copies.is_empty() || rig.free_pages(kv) != 0 || rig.pool.check().is_err() {
            fail(
                "CopyIsolation",
                "Detach dropped owner's in-flight worker copy and freed its write block (H5)",
            );
        }
        let fin = rig.take(q, Request::Finish { copy: clone, ok: false, after: Vec::new() });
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
            Some(Completion::Stored { ref keys }) if !keys.is_empty() && !rig.has_host_key(&k1()) => {
                fail("Exactness", "Store answered Stored([k1]) before any host copy ran (H4)");
            }
            Some(Completion::Copy { .. }) => {}
            other => fail("Exactness", &format!("unexpected Store completion {other:?}")),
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
        if !changed || stopped != Some((q, prefetch)) || !matches!(done, Some(Completion::Prefetched { found: 0 })) {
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
                evoserve_core::storage::Group {
                    id: GroupId(0),
                    memory: "ga".to_owned(),
                    slots: 1,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: vec![vec![("host".to_owned(), 0)]],
                },
                evoserve_core::storage::Group {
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
        assert!(matches!(rig.completion(q, replicate), Some(Completion::Replicated { .. })));
        assert!(rig.pool.check().is_ok());
    }
}
"""

BUFFER_POOL_MODEL = shared_hazards.ModelSpec(
    name="buffer-pool",
    roots=("buffer_pool",),
    harness_rs=BUFFER_POOL_HARNESS_RS,
    hazards=(
        shared_hazards.HazardSpec(
            name="H1",
            expected_prop="TaskIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="            self.disown_block(writes[wi]);\n            wi = wi + 1;",
                    new="            self.disown_block(writes[wi]);\n            self.reclaim(writes[wi]);\n            wi = wi + 1;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H3",
            expected_prop="CopyIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="        self.defer(\n            queue.0,\n            after,\n            Deferred::Finish {",
                    new="        self.defer(\n            queue.0,\n            if ok { after } else { Vec::new() },\n            Deferred::Finish {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H4",
            expected_prop="Exactness",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="""        self.hold_copies((queue, id), copies);
        Ok(Some(Completion::Copy {
            group,
            keys: stated,
            from,
            to,
            encodings: None,
            parts: written,
        }))""",
                    new="""        self.hold_copies((queue, id), copies);
        Ok(Some(Completion::Stored { keys: stated }))""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H5",
            expected_prop="CopyIsolation|FreeUnheld",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="""        self.orphan(queue.0, owner);
        let found = match self.owners_remove(queue.0, owner) {""",
                    new="""        self.orphan(queue.0, owner);
        let mut drop_tasks: Vec<(QueueId, RequestId)> = Vec::new();
        for (&task, list) in self.copies.iter() {
            if task.0.0 == queue.0
                && list.iter().any(|c| matches!(c.to, Target::Owner { owner: t, .. } if t.0 == owner.0))
            {
                drop_tasks.push(task);
            }
        }
        for task in drop_tasks {
            if let Some(list) = self.copies_remove(task) {
                for cp in list {
                    self.drop_copy(queue.0, cp);
                }
            }
        }
        let found = match self.owners_remove(queue.0, owner) {""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H6",
            expected_prop="TaskFinality",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/tasks.rs",
                    old="""                        if t <= now {
                            due.push((t, (task.0, task.1.0)));
                        }""",
                    new="""                        if false && t <= now {
                            due.push((t, (task.0, task.1.0)));
                        }""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H7",
            expected_prop="WriteIsolation|ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="        self.owners.find(&(client, owner))",
                    new="        let _ = client;\n        (0..self.owners.len()).find(|&i| self.owners.key_at(i).1.0 == owner.0)",
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="        self.owners.remove(&(client, owner))",
                    new="        let _ = client;\n        self.owners_find(client, owner).and_then(|i| { let k = *self.owners.key_at(i); self.owners.remove(&k) })",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H8",
            expected_prop="WriteIsolation|ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="""            if let Some(gidx) = self.groups_find(client, group) {
                if self.groups.val_at(gidx).completed < stamp {""",
                    new="""            if let Some(gidx) = self.groups_find(client, group) {
                if false && self.groups.val_at(gidx).completed < stamp {""",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H10",
            expected_prop="WriteIsolation|SharedUnwritten",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="                        self.defer(queue.0, after, commit);",
                    new="                        self.defer(queue.0, Vec::new(), commit);",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H11",
            expected_prop="Exactness",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="                if self.evict_in(&key, regions[ri]) {",
                    new="                if true { let _ = regions[ri];",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H12",
            expected_prop="NoLeak",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="        self.set_block_cached(left, None);\n        self.reclaim(left);",
                    new="        self.set_block_cached(left, None);\n        let _ = left;",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H13",
            expected_prop="CopyFinality",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/copies.rs",
                    old="        if !run_by_worker || waits {",
                    new="        if !run_by_worker || waits || !ok {",
                ),
            ),
        ),
        shared_hazards.HazardSpec(
            name="H14",
            expected_prop="ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/tasks.rs",
                    old="        if targets.is_empty() {",
                    new="        if true || targets.is_empty() {",
                ),
            ),
        ),
    ),
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rust-side hazard checks for BufferPool.")
    ap.add_argument("--deps-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    deps_tuple = shared_hazards.find_compatible_verus_deps(args.deps_dir)
    return shared_hazards.run_model(BUFFER_POOL_MODEL, deps_tuple, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
