#!/usr/bin/env python3
# ruff: noqa: E501
"""Rust-side hazard verification runner for `BufferPool` (`core/src/buffer_pool/`).

Covers ALL 13 hazards listed in `tools/verification/buffer-pool/scripts/suite.sh`:
  - H1  (`TaskIsolation`): Detach prematurely drops in-flight import write blocks
  - H3  (`CopyIsolation`): Failed copy Finish settles without waiting for stamps
  - H4  (`Exactness`): Store reports Stored before any host copy has run
  - H5  (`CopyIsolation|FreeUnheld`): Detach drops in-flight worker copies while running
  - H6  (`TaskFinality`): Tier task deadline never fires in `tick()`
  - H7  (`WriteIsolation|ReadIsolation`): Owner lookup ignores session/client ownership
  - H8  (`WriteIsolation|ReadIsolation`): Release/Detach frees blocks before stamp reached
  - H9  (`Exclusive|WriteIsolation|ReadIsolation`): Eviction ignores pins held by other epochs
  - H10 (`WriteIsolation|SharedUnwritten`): Commit publishes shared block before stamp reached
  - H11 (`Exactness`): Evict claims key evicted while leaving it cached
  - H12 (`NoLeak`): Evicted block leaves cache without reclaiming units to free list
  - H13 (`CopyFinality`): Worker copy give-up (`Finish { ok: false }`) is refused
  - H14 (`ReadIsolation`): Replicate hands runs to reader before crossing copies to its memory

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
use evoserve_core::buffer_pool::{BufferPool, Class, Group, Memories};
use evoserve_core::key::Key;
use evoserve_core::storage::{
    Cause, Completion, GroupId, Lender, Medium, Open, OwnerId, Region as OpenRegion, Request,
    RequestId, TransportCode, VERSIONS,
};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

fn k1() -> Key {
    Key([1u8; 32])
}

fn kv_class(host: Option<(u8, u32)>) -> Class {
    Class {
        units: 1,
        host,
        tensors: [0u8; 32],
        encoding: [0u8; 32],
    }
}

fn open_single_group(
    pool: &mut BufferPool,
    client: u32,
    epoch: u64,
    trial: bool,
    kv_units: u32,
    slot_units: u32,
    host_units: Option<u32>,
) -> (u8, u8, Option<u8>) {
    let mut regions = vec![
        OpenRegion {
            name: "kv".to_owned(),
            tier: Medium::Device,
            space: "dev0".to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 1,
            units: kv_units,
            limit: kv_units + 1,
            segments: Vec::new(),
            memory: String::new(),
        },
        OpenRegion {
            name: format!("slots-{client}"),
            tier: Medium::Device,
            space: format!("slot-space-{client}"),
            unit_bytes: 8,
            part_bytes: 8,
            reserved: 1,
            units: slot_units,
            limit: slot_units + 1,
            segments: Vec::new(),
            memory: String::new(),
        },
    ];
    let host_idx = if let Some(hu) = host_units {
        regions.push(OpenRegion {
            name: "host".to_owned(),
            tier: Medium::Host,
            space: "host-space".to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: hu,
            limit: hu,
            segments: Vec::new(),
            memory: String::new(),
        });
        Some(2u8)
    } else {
        None
    };

    let classes = vec![kv_class(host_idx.map(|h| (h, 1)))];
    let open = Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial,
        regions,
        classes,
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
    let nums = pool.admit(client, &open).expect("admit session");
    let kv_reg = nums[0].0;
    let slot_reg = nums[1].0;
    let host_reg = host_idx.map(|_| nums[2].0);
    (kv_reg, slot_reg, host_reg)
}

fn drain_one(pool: &mut BufferPool) -> Option<Completion> {
    pool.next_completion().map(|(_, _, c)| c)
}

fn take_req(
    pool: &mut BufferPool,
    q: (u32, u16),
    seq: &mut u64,
    req: Request,
) -> Option<Completion> {
    *seq += 1;
    pool.take(q, RequestId(*seq), req);
    drain_one(pool)
}

fn has_device_key(pool: &BufferPool, key: &Key) -> bool {
    pool.holdings()
        .into_iter()
        .any(|(tier, keys, _)| tier == Medium::Device && keys.contains(key))
}

fn has_host_key(pool: &BufferPool, key: &Key) -> bool {
    pool.holdings()
        .into_iter()
        .any(|(tier, keys, _)| tier == Medium::Host && keys.contains(key))
}

fn main() {
    // =========================================================================
    // 1. H1 (`TaskIsolation`): Detach while Import is in flight must keep the
    //    import task's write block held until `ended()`, never freeing it early.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 2, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(2), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));

        // Start a remote import into owner 2 taking the sole KV unit (1 unit total).
        let import_req_id = RequestId(seq + 1);
        let comp = take_req(
            &mut pool,
            q,
            &mut seq,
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
        assert!(comp.is_none(), "import should start asynchronously");
        assert_eq!(pool.next_started(), Some((q, import_req_id)));
        assert_eq!(pool.capacity(q, kv_reg).0, 0, "KV unit held by import");

        // Detach owner 2 while the Transfer Server's import task is still writing its block.
        let det = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Detach { owner: OwnerId(2), after: Vec::new() },
        );
        assert_eq!(det, Some(Completion::Done));

        // Under R9 (no H1), the import task STILL holds its write block (`check()` ok,
        // available == 0, and owner 1 cannot steal the unit with Allocate).
        if pool.check().is_err() || pool.capacity(q, kv_reg).0 != 0 {
            fail(
                "TaskIsolation",
                "Detach released import task's write block while import remained in flight (H1)",
            );
        }
        let steal = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Allocate {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                count: 1,
                units: 0,
            },
        );
        if !matches!(steal, Some(Completion::Full { .. })) {
            fail(
                "TaskIsolation",
                "another owner allocated a unit still being written by an in-flight import (H1)",
            );
        }
        pool.ended((q, import_req_id), false);
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 2. H7 (`WriteIsolation|ReadIsolation`): Session e2 must NOT detach or
    //    release an owner belonging to session e1.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 1, None);
        let (_, _, _) = open_single_group(&mut pool, 2, 2, true, 1, 1, None);
        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        let mut seq1 = 0u64;
        let mut seq2 = 0u64;

        assert!(matches!(
            take_req(&mut pool, q1, &mut seq1, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q1,
                &mut seq1,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        // Batch 1 on e1's group 0 is now writing OwnerId(1)'s sole KV block.
        // Session e2 maliciously/erroneously tries to detach OwnerId(1) with no stamps.
        let cross = take_req(
            &mut pool,
            q2,
            &mut seq2,
            Request::Detach { owner: OwnerId(1), after: Vec::new() },
        );
        if cross != Some(Completion::Refused { cause: Cause::Owner }) || pool.capacity(q1, kv_reg).0 != 0 {
            fail(
                "WriteIsolation",
                "session e2 detached session e1's live owner and freed its active write block (H7)",
            );
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 3. H8 (`WriteIsolation|ReadIsolation`): Release/Detach must wait until
    //    group's `completed` reaches `after` before freeing the block.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 2, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(2), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));

        // Batch 1 is still in flight (`completed == 0`) writing owner 1's block; release carries stamp 1.
        let rel = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Release {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                count: 1,
                after: vec![(GroupId(0), 1)],
            },
        );
        assert_eq!(rel, Some(Completion::Done));

        // Block must remain deferred (NOT free) until `advance(1, GroupId(0), 1)`!
        if !pool.deferred() || pool.capacity(q, kv_reg).0 != 0 {
            fail(
                "WriteIsolation",
                "Release freed block before group completed reached its stamp (H8)",
            );
        }
        let steal = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Allocate { owner: OwnerId(2), class: 0, at: 0, count: 1, units: 0 },
        );
        if !matches!(steal, Some(Completion::Full { .. })) {
            fail(
                "WriteIsolation",
                "owner 2 allocated a block still being written by an in-flight batch (H8)",
            );
        }
        pool.advance(1, GroupId(0), 1);
        assert_eq!(pool.capacity(q, kv_reg).0, 1);
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 4. H10 (`WriteIsolation|SharedUnwritten`): Commit must wait until `completed`
    //    reaches `after` before publishing a block as Shared.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (_, _, _) = open_single_group(&mut pool, 1, 1, false, 2, 2, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(2), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));

        // Batch 1 is still writing owner 1's block (`completed == 0`).
        let commit_comp = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                key: k1(),
                tokens: 64,
                after: vec![(GroupId(0), 1)],
            },
        );
        if commit_comp.is_some() || !pool.deferred() || has_device_key(&pool, &k1()) {
            fail(
                "SharedUnwritten",
                "Commit published block as Shared while writer batch was still in flight (H10)",
            );
        }
        // Owner 2 trying to Pin k1 before stamp 1 must see a miss (0 blocks pinned).
        let pin = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Pin { owner: OwnerId(2), class: 0, at: 0, keys: vec![k1()] },
        );
        if !matches!(pin, Some(Completion::Pinned { ref blocks, .. }) if blocks.is_empty()) {
            fail(
                "SharedUnwritten",
                "owner 2 pinned a block whose Commit stamp was not yet reached (H10)",
            );
        }
        pool.advance(1, GroupId(0), 1);
        assert_eq!(drain_one(&mut pool), Some(Completion::Committed));
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 5. H9 (`Exclusive|WriteIsolation|ReadIsolation`): Epoch e2 must NOT evict
    //    a shared block that epoch e1 still pins.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 1, None);
        let (_, _, _) = open_single_group(&mut pool, 2, 2, true, 1, 1, None);
        let q1 = (1u32, 0u16);
        let q2 = (2u32, 0u16);
        let mut seq1 = 0u64;
        let mut seq2 = 0u64;

        // Distinct OwnerIds (10 for e1, 20 for e2) so H7 does not interfere with H9.
        assert!(matches!(
            take_req(&mut pool, q1, &mut seq1, Request::Attach { owner: OwnerId(10), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q1,
                &mut seq1,
                Request::Allocate { owner: OwnerId(10), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        // Commit k1 immediately (after = []), leaving owner 10 pinning k1 (refs == 2).
        assert_eq!(
            take_req(
                &mut pool,
                q1,
                &mut seq1,
                Request::Commit {
                    owner: OwnerId(10),
                    class: 0,
                    at: 0,
                    key: k1(),
                    tokens: 64,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );

        // Epoch e2 attaches OwnerId(20), installs k1 as victim, and asks to Allocate.
        assert!(matches!(
            take_req(&mut pool, q2, &mut seq2, Request::Attach { owner: OwnerId(20), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert_eq!(
            take_req(
                &mut pool,
                q2,
                &mut seq2,
                Request::Victims { region: kv_reg, keys: vec![k1()] }
            ),
            Some(Completion::Done)
        );
        let alloc2 = take_req(
            &mut pool,
            q2,
            &mut seq2,
            Request::Allocate { owner: OwnerId(20), class: 0, at: 0, count: 1, units: 0 },
        );
        if !matches!(alloc2, Some(Completion::Full { .. }))
            || !has_device_key(&pool, &k1())
            || pool.check().is_err()
        {
            fail(
                "Exclusive",
                "epoch e2 evicted a shared block still pinned by epoch e1 (H9)",
            );
        }
    }

    // =========================================================================
    // 6. H11 (`Exactness`) and H12 (`NoLeak`): Evict must actually remove k1
    //    from the cache AND return its units to the region's free list.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 1, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: k1(),
                    tokens: 64,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Release {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    count: 1,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Done)
        );
        // k1 is now cached and unpinned (evictable).
        let ev = take_req(&mut pool, q, &mut seq, Request::Evict { keys: vec![k1()] });
        assert_eq!(ev, Some(Completion::Evicted { keys: vec![k1()] }));

        // H11 Exactness: reported evicted key must no longer be cached.
        if has_device_key(&pool, &k1()) {
            fail(
                "Exactness",
                "Evict answered Evicted([k1]) while k1 remained in device cache (H11)",
            );
        }
        // H12 NoLeak: evicted block's unit must return to the free list (capacity + check).
        if pool.check().is_err() || pool.capacity(q, kv_reg).0 != 1 {
            fail(
                "NoLeak",
                "Evict dropped k1 from cache without returning its unit to the free list (H12)",
            );
        }
    }

    // =========================================================================
    // 7. H13 (`CopyFinality`): Scheduler give-up (`Finish { ok: false }`) must
    //    terminate a stalled copy and release its blocks.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 2, 1, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: k1(),
                    tokens: 64,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Release {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    count: 1,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Done)
        );

        let clone_id = RequestId(seq + 1);
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Clone { owner: OwnerId(1), class: 0, at: 0, key: k1() }
            ),
            Some(Completion::Copy { .. })
        ));
        // Scheduler gives up the stalled copy (`ok: false`, empty `after` so H3 does not trigger here).
        let give_up = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Finish {
                copy: clone_id,
                ok: false,
                after: Vec::new(),
            },
        );
        if give_up != Some(Completion::Done)
            || !pool.listing("d").copies.is_empty()
            || pool.capacity(q, kv_reg).0 != 1
        {
            fail(
                "CopyFinality",
                "Finish(ok=false) give-up failed to terminate stalled copy and release its blocks (H13)",
            );
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 8. H3 (`CopyIsolation`): Failed copy Finish must wait until `completed`
    //    reaches `after` before dropping the copy and freeing its write block.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 2, 1, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: k1(),
                    tokens: 64,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Release {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    count: 1,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Done)
        );

        let clone_id = RequestId(seq + 1);
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Clone { owner: OwnerId(1), class: 0, at: 0, key: k1() }
            ),
            Some(Completion::Copy { .. })
        ));
        // Batch 1 is running the copy (`completed == 0`); Finish(ok=false) carries stamp 1.
        let fin = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Finish {
                copy: clone_id,
                ok: false,
                after: vec![(GroupId(0), 1)],
            },
        );
        if fin.is_some()
            || !pool.deferred()
            || pool.listing("d").copies.is_empty()
            || pool.capacity(q, kv_reg).0 != 0
        {
            fail(
                "CopyIsolation",
                "failed copy Finish took effect before group completed reached its stamp (H3)",
            );
        }
        pool.advance(1, GroupId(0), 1);
        assert_eq!(drain_one(&mut pool), Some(Completion::Done));
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 9. H5 (`CopyIsolation|FreeUnheld`): Detach must NOT drop in-flight worker
    //    copies of the owner while their batch is still running.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (kv_reg, _, _) = open_single_group(&mut pool, 1, 1, false, 2, 2, None);
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: k1(),
                    tokens: 64,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Release {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    count: 1,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Done)
        );

        let clone_id = RequestId(seq + 1);
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Clone { owner: OwnerId(1), class: 0, at: 0, key: k1() }
            ),
            Some(Completion::Copy { .. })
        ));
        assert_eq!(pool.capacity(q, kv_reg).0, 0);

        // Detach owner 1 while the clone copy is still in flight on the worker.
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Detach { owner: OwnerId(1), after: Vec::new() }
            ),
            Some(Completion::Done)
        );
        if pool.listing("d").copies.is_empty() || pool.capacity(q, kv_reg).0 != 0 || pool.check().is_err() {
            fail(
                "CopyIsolation",
                "Detach dropped owner's in-flight worker copy and freed its write block (H5)",
            );
        }
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Finish {
                    copy: clone_id,
                    ok: false,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Done)
        );
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 10. H4 (`Exactness`): Store to host tier must ask the worker to copy
    //     (`Completion::Copy`), NEVER claiming `Completion::Stored` before copy ran.
    // =========================================================================
    {
        let mut pool = BufferPool::new((1_000_000, 1_000_000));
        let (_, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 1, Some(1));
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));
        assert_eq!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at: 0,
                    key: k1(),
                    tokens: 64,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );

        let st = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Store {
                group: GroupId(0),
                keys: vec![k1()],
                tier: Medium::Host,
            },
        );
        match st {
            Some(Completion::Stored { ref keys }) if !keys.is_empty() && !has_host_key(&pool, &k1()) => {
                fail(
                    "Exactness",
                    "Store answered Stored([k1]) before any host copy ran (H4)",
                );
            }
            Some(Completion::Copy { .. }) => {}
            other => fail("Exactness", &format!("unexpected Store completion {other:?}")),
        }
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 11. H6 (`TaskFinality`): A tier task (Prefetch) must pass its deadline
    //     on `tick()`, emitting `next_stopped()` and completing the request.
    // =========================================================================
    {
        let mut pool = BufferPool::new((100, 100));
        let (_, _, _) = open_single_group(&mut pool, 1, 1, false, 1, 1, Some(1));
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        let pf_id = RequestId(seq + 1);
        let comp = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Prefetch {
                group: GroupId(0),
                class: 0,
                units: 0,
                keys: vec![k1()],
                deadline: 100,
            },
        );
        assert!(comp.is_none());
        assert_eq!(pool.next_started(), Some((q, pf_id)));

        // Advance host clock past deadline (200 >= 100).
        let changed = pool.tick(200);
        let stopped = pool.next_stopped();
        let pf_comp = drain_one(&mut pool);
        if !changed
            || stopped != Some((q, pf_id))
            || !matches!(pf_comp, Some(Completion::Prefetched { found: 0, .. }))
        {
            fail(
                "TaskFinality",
                "Prefetch task did not expire and complete when clock passed its deadline (H6)",
            );
        }
        pool.ended((q, pf_id), false);
        assert!(pool.check().is_ok());
    }

    // =========================================================================
    // 12. H14 (`ReadIsolation`): A reading group in another memory must NOT be
    //     handed runs (`Completion::Replicated`) before a crossing makes the
    //     block valid in that memory.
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
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "dev0".to_owned(),
                    unit_bytes: 64,
                    part_bytes: 64,
                    reserved: 1,
                    units: 2,
                    limit: 3,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "slots-a".to_owned(),
                    tier: Medium::Device,
                    space: "slot-a".to_owned(),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 1,
                    limit: 2,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                OpenRegion {
                    name: "slots-b".to_owned(),
                    tier: Medium::Device,
                    space: "slot-b".to_owned(),
                    unit_bytes: 8,
                    part_bytes: 8,
                    reserved: 1,
                    units: 1,
                    limit: 2,
                    segments: Vec::new(),
                    memory: String::new(),
                },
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
        let nums = pool.admit(1, &open).expect("admit cross");
        let kv_reg = nums[0].0;
        let q = (1u32, 0u16);
        let mut seq = 0u64;

        assert!(matches!(
            take_req(&mut pool, q, &mut seq, Request::Attach { owner: OwnerId(1), group: GroupId(0) }),
            Some(Completion::Attached { .. })
        ));
        assert!(matches!(
            take_req(
                &mut pool,
                q,
                &mut seq,
                Request::Allocate { owner: OwnerId(1), class: 0, at: 0, count: 1, units: 0 }
            ),
            Some(Completion::Allocated { .. })
        ));

        // Request Replicate of owner 1's block (valid ONLY in `ga`) into `gb` (memory `gb`).
        let rep_id = RequestId(seq + 1);
        let rep = take_req(
            &mut pool,
            q,
            &mut seq,
            Request::Replicate {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                from: kv_reg,
                group: GroupId(1),
                after: vec![(GroupId(0), 1)],
            },
        );
        if matches!(rep, Some(Completion::Replicated { .. })) || !pool.deferred() {
            fail(
                "ReadIsolation",
                "Replicate handed runs to reading group gb before crossing made block valid in gb (H14)",
            );
        }
        pool.advance(1, GroupId(0), 1);
        assert_eq!(pool.next_started(), Some((q, rep_id)));
        // Confirm work reads from `ga` only (not yet valid in `gb`).
        let work = pool.work((q, rep_id));
        assert_eq!(work.len(), 1);
        let (valid_mems, _) = pool.memory_names(work[0].3);
        assert_eq!(valid_mems, vec!["ga"]);
        pool.ended((q, rep_id), true);
        assert!(matches!(drain_one(&mut pool), Some(Completion::Replicated { .. })));
        assert!(pool.check().is_ok());
    }
}
"""

BUFFER_POOL_MODEL = shared_hazards.ModelSpec(
    name="buffer-pool",
    core_modules=("collections", "handles", "fault", "key", "sha256", "storage", "machine"),
    core_dirs=("buffer_pool",),
    harness_rs=BUFFER_POOL_HARNESS_RS,
    hazards=(
        shared_hazards.HazardSpec(
            name="H1",
            expected_prop="TaskIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="            self.disown_block(writes[wi]);\n            self.touch(writes[wi]);",
                    new="            self.disown_block(writes[wi]);\n            self.reclaim(writes[wi]);\n            self.touch(writes[wi]);",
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
            evicted,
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
            name="H9",
            expected_prop="Exclusive|WriteIsolation|ReadIsolation",
            mutations=(
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="""                if self.block_refs(bid) == 1
                    && !contains_usize(skip, bid)""",
                    new="""                if true
                    && !contains_usize(skip, bid)""",
                    count=2,
                ),
                shared_hazards.Mutation(
                    rel_path="core/src/buffer_pool/mod.rs",
                    old="            if self.block_region(bid) == region && self.block_refs(bid) == 1 {",
                    new="            if self.block_region(bid) == region {",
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
