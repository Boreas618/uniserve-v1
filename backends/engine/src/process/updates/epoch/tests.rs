//! The epoch's jobs over the parts of a serving engine on the meta device
//! (`operations::tests::Node`).

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use proto::config::{ParallelConfig, WorkerGroupConfig, WorkerGroupId, WorkerRank};
use service::lock;

use super::ask;
use super::{by_host, drain, promote, release, state_growth};
use crate::process::updates::operations::tests::{
    KV_UNITS, Node, SEGMENT_UNITS, UNIT_BYTES, segment,
};
use crate::scheduler::Message;
use testkit::LONG;

/// The epoch whose sessions read what the buffer pool holds, beside the engines of each case.
const READER: u64 = 9;

#[test]
fn a_drain_with_no_request_replies_at_once() {
    let node = Node::start();

    let replies = drain(
        &node.schedulers,
        Some(Instant::now() + Duration::from_secs(3600)),
        false,
        false,
    )
    .unwrap();
    assert_eq!(replies.len(), 1);
    for reply in replies {
        // Long before the deadline: a scheduler that holds no request has nothing to end.
        assert_eq!(reply.recv_timeout(LONG), Ok(()));
    }
}

#[test]
fn a_release_after_a_shrink_withdraws_only_the_segments_past_the_units() {
    let node = Node::start();
    let kv = node.kv();

    // The region keeps 31 units past its reserved one, units 1 to 31: segments 0 and 1 hold some
    // of them, and segments 2 and 3, from unit 32 on, none.
    let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
    assert_eq!(reached, [31]);

    let (released, bytes) = release(&node.head, &node.binding, kv, 31).unwrap();
    assert!(
        released.iter().all(|(_, devices)| devices.is_empty()),
        "a rank of the meta device has no GPU"
    );
    assert_eq!(bytes, 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES);
    assert_eq!(node.segments_seen(2), [segment(0), segment(1)]);

    // A region of no unit covers none of segment 0's units past the reserved one either.
    let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 0, reply)).unwrap();
    assert_eq!(reached, [0]);
    let (_, bytes) = release(&node.head, &node.binding, kv, 0).unwrap();
    assert_eq!(bytes, 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES);
    assert!(node.segments_seen(3).is_empty());
}

/// The growth a scheduler is told its region has outstanding follows the units the region's
/// segments hold, not the units it serves: a region whose every segment is held has none; once
/// a release left it fewer units than it serves (as a target promoted with its first segments,
/// or a region a shrink gave back, holds), a grow's rounds state its growth up to the units it
/// serves; and with no grow running and no other epoch's memory to return, none again.
#[test]
fn a_region_holding_fewer_units_than_it_serves_states_its_growth_while_a_grow_runs() {
    let node = Node::start();
    let kv = node.kv();
    let serves = KV_UNITS - 1;
    let (inbox, told) = crossbeam_channel::unbounded();
    let schedulers = [inbox];
    let growth = |told: &crossbeam_channel::Receiver<Message>| match told.try_recv() {
        Ok(Message::Growing(region, units)) => {
            assert_eq!(region, kv);
            units
        }
        _ => panic!("the scheduler was told no growth"),
    };

    // Every segment held: the region holds what it serves, and grows no further.
    state_growth(&schedulers, &node.head, &node.binding, true).unwrap();
    assert_eq!(growth(&told), None);

    // Segments 2 and 3 released: segments 0 and 1 hold units 1 to 31 of the 63 it serves.
    let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
    assert_eq!(reached, [31]);
    release(&node.head, &node.binding, kv, 31).unwrap();
    state_growth(&schedulers, &node.head, &node.binding, true).unwrap();
    assert_eq!(growth(&told), Some(serves));

    // No grow runs, and no other epoch holds memory that returns to this device-less rank.
    state_growth(&schedulers, &node.head, &node.binding, false).unwrap();
    assert_eq!(growth(&told), None);
}

/// The device cache's size is no layout (`kv_cache_config.max_tokens`): an epoch of the node's
/// layout whose capacity numbers half the node's KV planes names the node's region of them, which
/// keeps the node's numbering, and its promotion resizes the region to its own units; the node's
/// promotion, as at a rollback, resizes the region to the node's units again; and once another
/// epoch of half the cache was promoted, the promotion of one of the whole cache grows the region
/// back from the memory the shrink left in its space. Each size is what a session opened then
/// finds in the region: what its blocks can take.
#[test]
fn an_epoch_of_the_same_layout_resizes_the_shared_region_to_its_own_capacity() {
    let node = Node::start();
    let kv = node.kv();
    // Every unit past the padding unit, of the whole cache and of half of it.
    let (whole, half) = (KV_UNITS - 1, KV_UNITS / 2 - 1);
    assert_eq!(node.units_seen(READER), whole);

    let target = node.successor(2, KV_UNITS / 2);
    assert_eq!(
        target.kv(),
        kv,
        "an epoch of the same layout names the node's region"
    );
    promote(
        &target.schedulers,
        Some(&target.head),
        &target.binding,
        false,
    )
    .unwrap();
    assert_eq!(node.units_seen(READER), half);

    // The rollback: the node serves again, at its own size, and the target goes.
    // Both `node` and `target` map all `whole` segments (neither withdrew segments), so `node`
    // restores `whole` immediately without exposing any unmapped segment to `target`.
    promote(&node.schedulers, Some(&node.head), &node.binding, false).unwrap();
    assert_eq!(node.units_seen(READER), whole);
    drop(target);

    let shrunk = node.successor(3, KV_UNITS / 2);
    promote(
        &shrunk.schedulers,
        Some(&shrunk.head),
        &shrunk.binding,
        false,
    )
    .unwrap();
    assert_eq!(node.units_seen(READER), half);
    let grown = node.successor(4, KV_UNITS);
    promote(&grown.schedulers, Some(&grown.head), &grown.binding, false).unwrap();
    assert_eq!(node.units_seen(READER), whole);
}

/// A target of the same layout that maps extra segments past a still-open predecessor's shrunk
/// region must NOT grow the shared region into those extra segments while the predecessor's
/// session is still open (otherwise the predecessor's in-flight allocations land in unmapped VAs
/// and fault with `CUDA_ERROR_ILLEGAL_ADDRESS`). On rollback the predecessor keeps its own
/// segments and the target's segment can be withdrawn once the target exits; on commit, once the
/// predecessor closes its session, `grow_regions` expands the target cleanly into its extra
/// segment.
#[test]
fn a_rollback_promotion_shrinks_the_region_off_the_targets_own_segments() {
    let node = Node::start();
    let kv = node.kv();

    // The node gives back segments 2 and 3 to make room for the target: segments 0 and 1 hold
    // units 1 to 31.
    let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
    assert_eq!(reached, [31]);
    release(&node.head, &node.binding, kv, 31).unwrap();

    // The target maps segments 0 and 1, and its ranks create segment 2 under the target's name,
    // which its head grants; while `node` is still open, `promote` caps at `node`'s live active
    // units (`31`) so `node` never receives allocations inside `[31..47)`.
    let target = node.successor(2, KV_UNITS);
    let created = storage::Segment {
        epoch: 2,
        ordinal: 2,
    };
    lock(&target.head)
        .grant("kv", &[(created, 2 * SEGMENT_UNITS, SEGMENT_UNITS)])
        .unwrap();
    promote(
        &target.schedulers,
        Some(&target.head),
        &target.binding,
        false,
    )
    .unwrap();
    assert_eq!(node.units_seen(READER), 2 * SEGMENT_UNITS - 1);

    // The rollback: the node serves again over its own segments only.
    promote(&node.schedulers, Some(&node.head), &node.binding, false).unwrap();
    assert_eq!(node.units_seen(READER), 2 * SEGMENT_UNITS - 1);

    // The target ends without withdrawing what it granted. Its segment holds no unit of a
    // region, so it leaves the space (the Storage Server withdraws it once nothing live holds
    // it; here the node's head stands in), and the node grants its own segment there.
    drop(target);
    lock(&node.head).withdraw("kv", created).unwrap();
    let own = storage::Segment {
        epoch: 1,
        ordinal: 2,
    };
    lock(&node.head)
        .grant("kv", &[(own, 2 * SEGMENT_UNITS, SEGMENT_UNITS)])
        .unwrap();
    assert_eq!(
        node.segments_seen(READER),
        [segment(0), segment(1), segment(2)]
    );
    // Once alone on the shared region (`sessions == 1`), `grow_regions` expands cleanly into
    // segment 2.
    super::grow_regions(&node.schedulers, &node.head, &node.binding).unwrap();
    assert_eq!(node.units_seen(READER), 3 * SEGMENT_UNITS - 1);
}

/// The daemon is told of a release once per host whose devices gave memory back: this
/// process's devices on its own host, a peer's on the host its first rank is placed on, and a
/// peer whose ranks hold no device not at all.
#[test]
fn a_release_is_reported_once_per_host_its_ranks_gave_memory_back_on() {
    // The deployment numbers its ranks over its groups in order: ranks 0 and 1 on host a, ranks
    // 2 and 3 on host b, rank 4 on host c.
    let group = |id: &str, hosts: &[&str]| WorkerGroupConfig {
        id: WorkerGroupId(id.to_owned()),
        role: Default::default(),
        copies: 1,
        ranks: hosts
            .iter()
            .map(|host| WorkerRank {
                host: (*host).to_owned(),
                device: proto::config::RankDevice::cuda(0),
            })
            .collect(),
        blocks: BTreeMap::new(),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    let parallel = ParallelConfig {
        tensor_parallel_size: NonZeroUsize::MIN,
        data_parallel_size: NonZeroUsize::MIN,
        engine_host: "a".to_owned(),
        worker_groups: vec![
            group("prefill", &["a", "a", "b"]),
            group("decode", &["b", "c"]),
        ],
    };

    let released = vec![
        (None, vec![0, 1]),
        (Some(2), vec![0, 1]),
        (Some(4), Vec::new()),
    ];
    assert_eq!(
        by_host(&parallel, "a", released),
        [("a".to_owned(), vec![0, 1]), ("b".to_owned(), vec![0, 1])]
    );
}

#[test]
fn unshared_kv_units_selects_only_regions_owned_solely_by_this_epoch() {
    let node = Node::start();
    let kv = node.kv();
    let (open, opened) = {
        let head = lock(&node.head);
        let (open, opened) = super::session(&head).unwrap();
        (open.clone(), opened.clone())
    };
    // Epoch 1 owns every segment of its device KV region -> resized to its mapped units.
    assert_eq!(
        super::unshared_kv_units(&open, &opened, 0, 1),
        vec![(kv, KV_UNITS - 1)]
    );
    // Epoch 2 mapping the same region sees epoch 1's segments -> shared, never resized early.
    assert_eq!(super::unshared_kv_units(&open, &opened, 0, 2), Vec::new());

    // A region with no granted segments yet returns none.
    let mut ungranted = opened;
    for segments in &mut ungranted.segments {
        segments.clear();
    }
    assert_eq!(
        super::unshared_kv_units(&open, &ungranted, 0, 1),
        Vec::new()
    );
}

/// When a predecessor withdraws tail segments of a shared region while a successor already holds
/// a stale `opened.segments` table, `grant_held` reconciles against the Storage Server's
/// authoritative table (`Request::Segments`) and grants every missing segment contiguously from
/// the true tail with zero gap, while capping the local table to what this engine's ranks map.
#[test]
fn grant_held_reconciles_against_server_table_after_predecessor_withdrawal() {
    use crate::storage::exclusive::CacheSegment;
    use crate::storage::pool::info::CacheTable;

    let node = Node::start();
    let kv = node.kv();

    // Epoch 2 opens while all 4 segments (`0..4`) are granted on the Storage Server.
    let target = node.successor(2, KV_UNITS);
    assert_eq!(
        lock(&target.head).session().unwrap().1.segments[0].len(),
        4,
        "target initially caches all 4 segments from Open"
    );

    // Epoch 1 shrinks and withdraws segments 2 and 3 from the shared region (leaving `[0, 1]` on
    // the Storage Server while `target`'s cached `opened.segments[0]` still has stale length 4).
    let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
    assert_eq!(reached, [31]);
    release(&node.head, &node.binding, kv, 31).unwrap();
    assert_eq!(node.segments_seen(READER), [segment(0), segment(1)]);

    // Case A (`kv_ro` after `pre_reclaim`): target holds 3 segments (`0..3`, i.e. 1 newly created
    // segment past server's 2) despite stale local length 4 -> must grant segment 2 (`granted=1`,
    // never `0`) and trim local table strictly to `[0, 1, 2]`.
    let make_table = |held: u32| CacheTable {
        segments: (0..4)
            .map(|ordinal| CacheSegment {
                epoch: 1,
                ordinal,
                units: SEGMENT_UNITS,
            })
            .collect(),
        held,
    };
    let granted = {
        let mut head = lock(&target.head);
        super::grant_held(&mut head, 0, &[Some(make_table(3))]).unwrap()
    };
    assert_eq!(granted, 1);
    assert_eq!(
        node.segments_seen(READER),
        [segment(0), segment(1), segment(2)]
    );
    assert_eq!(
        lock(&target.head).session().unwrap().1.segments[0],
        [segment(0), segment(1), segment(2)]
    );

    // Case B (`kv_rw` after predecessor withdrew tail while successor kept all 4 local segments):
    // Epoch 1 withdraws segment 2 again (server has `[0, 1]`), then target promotes with all 4
    // local segments (`held = 4`) -> must re-grant `[2, 3]` contiguously with zero gap.
    {
        let mut head = lock(&node.head);
        let region_name = super::session(&head).unwrap().0.regions[0].name.clone();
        head.withdraw(&region_name, segment(2).0).unwrap();
    }
    assert_eq!(node.segments_seen(READER), [segment(0), segment(1)]);
    let granted = {
        let mut head = lock(&target.head);
        super::grant_held(&mut head, 0, &[Some(make_table(4))]).unwrap()
    };
    assert_eq!(granted, 2);
    assert_eq!(
        node.segments_seen(READER),
        [segment(0), segment(1), segment(2), segment(3)]
    );
    assert_eq!(
        lock(&target.head).session().unwrap().1.segments[0],
        [segment(0), segment(1), segment(2), segment(3)]
    );

    // Case C (rollback safety): if another epoch's segments lie above this engine's `held`,
    // `grant_held` grants 0 and never extends this engine's local table past `held`.
    let granted = {
        let mut head = lock(&node.head);
        super::grant_held(&mut head, 0, &[Some(make_table(2))]).unwrap()
    };
    assert_eq!(granted, 0);
    assert_eq!(
        lock(&node.head).session().unwrap().1.segments[0],
        [segment(0), segment(1)]
    );

    // Case D (under-split stated.units on rollback/grow): when `stated.units` is lower than newly
    // granted segments (`!missing.is_empty()`), `grant_held` raises `stated.units` to cover the
    // mapped units; when `missing.is_empty()` (e.g. an explicit `arena_bytes` shrink), it leaves
    // `stated.units` intact.
    {
        let mut head = lock(&target.head);
        let region_name = super::session(&head).unwrap().0.regions[0].name.clone();
        head.withdraw(&region_name, segment(3).0).unwrap();
        head.set_region_units(0, 31).unwrap();
        // `missing` is empty for `held = 3`: explicit smaller `stated.units` stays 31.
        assert_eq!(
            super::grant_held(&mut head, 0, &[Some(make_table(3))]).unwrap(),
            0
        );
        assert_eq!(super::session(&head).unwrap().0.regions[0].units, 31);
        // Granting newly created segment 3 (`held = 4`) raises `stated.units` to 63.
        assert_eq!(
            super::grant_held(&mut head, 0, &[Some(make_table(4))]).unwrap(),
            1
        );
        assert_eq!(
            super::session(&head).unwrap().0.regions[0].units,
            KV_UNITS - 1
        );
    }
}

/// `withdraw_from_reclaim` never punches an interior gap in the Storage Server segment table when
/// another epoch holds segments past this engine's tail: process-local (`retained = false`)
/// updates only the local table so the rank can release its local VMM, while `retained = true`
/// stops cleanly at the peer's tail.
#[test]
fn withdraw_from_reclaim_preserves_contiguous_server_table_below_peer_tail() {
    let node = Node::start();
    let kv = node.kv();
    let target = node.successor(2, KV_UNITS);

    // Shrink region to 1 segment so withdrawals are not blocked by active region units, and
    // withdraw segment 3 from Epoch 1 so Epoch 1's local table is `[0, 1, 2]` while Epoch 2
    // re-grants segment 3 at the tail of the Storage Server table (`[0, 1, 2, 3]`).
    let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 15, reply)).unwrap();
    assert_eq!(reached, [15]);
    {
        let mut head = lock(&node.head);
        let (from, res) = super::withdraw_from_reclaim(&mut head, 0, 3, true);
        res.unwrap();
        assert_eq!(from, 3);
    }
    {
        let mut head = lock(&target.head);
        let region_name = super::session(&head).unwrap().0.regions[0].name.clone();
        head.grant(&region_name, &[segment(3)]).unwrap();
    }
    assert_eq!(
        node.segments_seen(READER),
        [segment(0), segment(1), segment(2), segment(3)]
    );

    // Retained withdrawal on Epoch 1 from index 1 must NOT withdraw segment 2 out from under
    // segment 3 (zero hole in server table).
    {
        let mut head = lock(&node.head);
        let (from, res) = super::withdraw_from_reclaim(&mut head, 0, 1, true);
        res.unwrap();
        assert_eq!(from, 3);
    }
    assert_eq!(
        node.segments_seen(READER),
        [segment(0), segment(1), segment(2), segment(3)]
    );

    // Non-retained (process-local MutableArena) withdrawal on Epoch 1 from index 1 drops local
    // entries `[1, 2]` so the rank frees its local VMM while keeping server table contiguous.
    {
        let mut head = lock(&node.head);
        let (from, res) = super::withdraw_from_reclaim(&mut head, 0, 1, false);
        res.unwrap();
        assert_eq!(from, 1);
        assert_eq!(super::session(&head).unwrap().1.segments[0], [segment(0)]);
    }
    assert_eq!(
        node.segments_seen(READER),
        [segment(0), segment(1), segment(2), segment(3)]
    );
}
