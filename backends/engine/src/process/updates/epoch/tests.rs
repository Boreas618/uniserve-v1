//! The epoch's jobs over the parts of a serving engine on the meta device
//! (`operations::tests::Node`).

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use proto::config::{ParallelConfig, WorkerGroupConfig, WorkerGroupId, WorkerRank};

use super::ask;
use super::{by_host, drain, promote, release, state_growth};
use crate::process::control::host::{CancelSignal, EpochContext};
use crate::process::updates::operations::tests::{
    KV_UNITS, Node, SEGMENT_UNITS, UNIT_BYTES, segment,
};
use crate::scheduler::Message;
use crate::storage::pool::StepChunks;
use testkit::LONG;

/// The epoch whose sessions read what the buffer pool holds, beside the engines of each case.
const READER: u64 = 9;

#[test]
fn cancelling_an_epoch_releases_outstanding_resize_waits_and_preserves_ready_replies() {
    let signal = std::sync::Arc::new(CancelSignal::new().unwrap());
    let mut context = EpochContext::default();
    context.cancel = Some(std::sync::Arc::clone(&signal));
    let _entered = context.enter();

    // Keep both senders live. Only cancellation can end these outstanding waits.
    let (ready, waiting) = crossbeam_channel::unbounded();
    let (done, results) = crossbeam_channel::unbounded();
    std::thread::scope(|scope| {
        for region in [0, 1] {
            let context = context.clone();
            let ready = ready.clone();
            let done = done.clone();
            scope.spawn(move || {
                let _entered = context.enter();
                let (sender, reply) = crossbeam_channel::bounded(1);
                ready.send(sender).unwrap();
                done.send(super::reached(vec![(0, region, reply)])).unwrap();
            });
        }
        let _first = waiting.recv_timeout(LONG).unwrap();
        let _second = waiting.recv_timeout(LONG).unwrap();
        signal.trigger();
        for _ in 0..2 {
            let error = results.recv_timeout(LONG).unwrap().unwrap_err();
            assert!(error.to_string().contains("cancelled"), "{error:#}");
        }
    });

    // A reply or disconnect already visible to the caller has its own outcome.
    let (sender, reply) = crossbeam_channel::bounded(1);
    sender.send(KV_UNITS).unwrap();
    assert_eq!(
        super::reached(vec![(0, 1, reply)]).unwrap(),
        [(1, KV_UNITS)]
    );

    let (sender, reply) = crossbeam_channel::bounded(1);
    drop(sender);
    let stopped = super::reached(vec![(0, 1, reply)]).unwrap_err();
    assert!(
        stopped.to_string().contains("scheduler 0 has stopped"),
        "{stopped:#}"
    );
}

#[test]
fn a_drain_with_no_request_replies_at_once() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);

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
    });
}

#[test]
fn a_release_after_a_shrink_withdraws_only_the_segments_past_the_units() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let kv = node.kv();

        // The region keeps 31 units past its reserved one, units 1 to 31: segments 0 and 1 hold some
        // of them, and segments 2 and 3, from unit 32 on, none.
        let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
        assert_eq!(reached, [31]);

        let (released, bytes) = release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            kv,
            31,
        )
        .unwrap();
        assert!(
            released.iter().all(|(_, devices)| devices.is_empty()),
            "a rank of the meta device has no GPU"
        );
        assert_eq!(bytes, 2 * u64::from(SEGMENT_UNITS) * UNIT_BYTES);
        assert_eq!(node.segments_seen(2), [segment(0), segment(1)]);

        // Segment 0 holds the reserved padding-gather unit `[0, 1)` (`VA_ARENA_BASE + 0`)
        // referenced by captured CUDA graphs whenever a padding row gathers `NO_PAGE -> 0`. While
        // the epoch remains alive, shrinking usable units to `0` keeps `[0, reserved)` mapped and
        // withdraws only segment 1 (`[16, 32)`).
        let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 0, reply)).unwrap();
        assert_eq!(reached, [0]);
        let (_, bytes) = release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            kv,
            0,
        )
        .unwrap();
        assert_eq!(bytes, u64::from(SEGMENT_UNITS) * UNIT_BYTES);
        assert_eq!(node.segments_seen(3), [segment(0)]);
    })
}

/// Half-open interval + live-segment floor single source of truth (`min_live_segments`,
/// `segments_covering`, `bounded_mapped_segments`):
/// - `reserved > 0, units == 0` retains `[0, reserved)`;
/// - production base-VA KV regions (`kv_ro` and single-arena `kv`, where `layout.rs` sets
///   `reserved == 0`) have `min_live_segments == 1` so `units == 0` retains segment 0
///   (`VA_ARENA_BASE + 0`);
/// - epoch-private `kv_rw` (`unsegmented`) and `Medium::Host` regions have `min_live_segments == 0`
///   so `reserved == 0, units == 0` releases all segments cleanly.
#[test]
fn segments_covering_and_bounded_mapped_segments_preserve_reserved_prefix_and_release_unreserved_zero()
 {
    let table: Vec<(storage::Segment, u32, u32)> = (0..4_u32).map(segment).collect();

    // `reserved = 1` (`min_segments = 0` or `1`):
    assert_eq!(super::segments_covering(&table, 1, 0, 0), 1);
    assert_eq!(super::bounded_mapped_segments(&table, 1, 0, 0), 1);
    assert_eq!(super::segments_covering(&table, 1, 15, 1), 1);
    assert_eq!(super::bounded_mapped_segments(&table, 1, 15, 1), 1);
    assert_eq!(super::segments_covering(&table, 1, 16, 1), 2);
    assert_eq!(super::bounded_mapped_segments(&table, 1, 16, 1), 2);
    assert_eq!(super::segments_covering(&table, 1, 31, 1), 2);
    assert_eq!(super::bounded_mapped_segments(&table, 1, 31, 1), 2);

    // Multi-segment reserved prefix (`reserved = 17` intersects segments 0 and 1):
    assert_eq!(super::segments_covering(&table, 17, 0, 1), 2);
    assert_eq!(super::bounded_mapped_segments(&table, 17, 0, 1), 2);

    // Production `layout.rs:233,250` base-VA KV (`reserved = 0`, `min_segments = 1`):
    // shrinking usable units to `0` still preserves segment 0 (`VA_ARENA_BASE + 0`).
    assert_eq!(super::segments_covering(&table, 0, 0, 1), 1);
    assert_eq!(super::bounded_mapped_segments(&table, 0, 0, 1), 1);
    assert_eq!(super::bounded_mapped_segments(&[], 0, 0, 1), 1);
    assert_eq!(super::segments_covering(&table, 0, 16, 1), 1);
    assert_eq!(super::segments_covering(&table, 0, 17, 1), 2);

    // `reserved = 0`, `min_segments = 0` (epoch-private `kv_rw` / `Host`): `units = 0` releases
    // all segments cleanly.
    assert_eq!(super::segments_covering(&table, 0, 0, 0), 0);
    assert_eq!(super::bounded_mapped_segments(&table, 0, 0, 0), 0);
    assert_eq!(super::segments_covering(&table, 0, 1, 0), 1);
    assert_eq!(super::bounded_mapped_segments(&table, 0, 1, 0), 1);
    assert_eq!(super::segments_covering(&table, 0, 16, 0), 1);
    assert_eq!(super::segments_covering(&table, 0, 17, 0), 2);

    // Extrapolation past `table_end` (`4 * 16 = 64` units):
    assert_eq!(super::bounded_mapped_segments(&table, 1, 64, 1), 5);
    assert_eq!(super::bounded_mapped_segments(&table, 0, 64, 1), 4);
    assert_eq!(super::bounded_mapped_segments(&table, 0, 64, 0), 4);
}

/// Production dual-arena `layout.rs:226-256` regression (`reserved = 0` on both `kv_rw` and
/// `kv_ro`):
/// - `kv_ro` (`!unsegmented`, maps `VA_ARENA_BASE + 0`) has `min_live_segments == 1` and preserves
///   `[segment(0)]` when shrunk and released to `units == 0`;
/// - `kv_rw` (`unsegmented`, past the guard page) has `min_live_segments == 0` and withdraws all
///   4 segments cleanly when shrunk and released to `units == 0`.
#[test]
fn production_zero_reserved_kv_ro_preserves_segment_zero_while_unsegmented_kv_rw_withdraws_all_segments()
 {
    platform::background::run(platform::Admission::Immediate, |background| {
        use storage::runtime::{Medium, Region};

        let make_dual_layout = |epoch: u64, with_segments: bool| {
            let mut open = crate::process::updates::operations::tests::layout(epoch);
            let rw_segs = if with_segments {
                (0..KV_UNITS / SEGMENT_UNITS).map(segment).collect()
            } else {
                Vec::new()
            };
            let ro_segs = if with_segments {
                (0..KV_UNITS / SEGMENT_UNITS)
                    .map(|ordinal| {
                        (
                            storage::Segment {
                                epoch: 10 + epoch,
                                ordinal,
                            },
                            ordinal * SEGMENT_UNITS,
                            SEGMENT_UNITS,
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
            open.regions[0] = Region {
                name: "kv 0 rw".to_owned(),
                tier: Medium::Device,
                space: format!("kv 0 rw {epoch}"),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 0,
                units: if with_segments { KV_UNITS } else { 0 },
                limit: KV_UNITS,
                segments: rw_segs,
                memory: String::new(),
            };
            let ro_index = open.regions.len();
            open.regions.push(Region {
                name: "kv 0 ro".to_owned(),
                tier: Medium::Device,
                space: "kv 0 ro".to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 0,
                units: if with_segments { KV_UNITS } else { 0 },
                limit: KV_UNITS,
                segments: ro_segs,
                memory: String::new(),
            });
            open.groups[0].regions[0] = vec![0, ro_index as u8];
            open
        };

        let dual = make_dual_layout(1, true);
        let ro_index = 2;
        assert_eq!(super::min_live_segments(&dual, 0), 0);
        assert_eq!(super::min_live_segments(&dual, ro_index), 1);
        assert_eq!(super::min_live_segments(&dual, 1), 0);

        let node = Node::start_with_layout(background, dual);
        let (_, opened) = node.head.session().unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[ro_index].0;
        let ro_seg0 = (
            storage::Segment {
                epoch: 11,
                ordinal: 0,
            },
            0,
            SEGMENT_UNITS,
        );

        // 1. Production `kv_ro` (`reserved = 0`) shrinking to `units = 0` keeps segment 0 and
        //    releases only segments 1..4 (`3 * SEGMENT_UNITS * UNIT_BYTES`).
        let reached = ask(&node.schedulers, |reply| Message::Resize(ro_num, 0, reply)).unwrap();
        assert_eq!(reached, [0]);
        let (_, ro_bytes) = release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            ro_num,
            0,
        )
        .unwrap();
        assert_eq!(ro_bytes, 3 * u64::from(SEGMENT_UNITS) * UNIT_BYTES);
        let ro_seen = node.head.session().unwrap().1.segments[ro_index].clone();
        assert_eq!(
            ro_seen,
            vec![ro_seg0],
            "production kv_ro (reserved=0) shrinking to 0 units must preserve segment 0 (VA_ARENA_BASE + 0)"
        );

        // 2. Epoch-private `kv_rw` (`unsegmented`, `reserved = 0`) shrinking to `units = 0`
        //    releases all 4 segments cleanly (`4 * SEGMENT_UNITS * UNIT_BYTES`).
        let reached = ask(&node.schedulers, |reply| Message::Resize(rw_num, 0, reply)).unwrap();
        assert_eq!(reached, [0]);
        let (_, rw_bytes) = release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            rw_num,
            0,
        )
        .unwrap();
        assert_eq!(rw_bytes, 4 * u64::from(SEGMENT_UNITS) * UNIT_BYTES);
    })
}

/// The growth a scheduler is told its region has outstanding follows the units the region's
/// segments hold, not the units it serves: a region whose every segment is held has none; once
/// a release left it fewer units than it serves (as a target promoted with its first segments,
/// or a region a shrink gave back, holds), a grow's rounds state its growth up to the units it
/// serves; and with no grow running and no other epoch's memory to return, none again.
#[test]
fn a_region_holding_fewer_units_than_it_serves_states_its_growth_while_a_grow_runs() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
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
        release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            kv,
            31,
        )
        .unwrap();
        state_growth(&schedulers, &node.head, &node.binding, true).unwrap();
        assert_eq!(growth(&told), Some(serves));

        // No grow runs, and no other epoch holds memory that returns to this device-less rank.
        state_growth(&schedulers, &node.head, &node.binding, false).unwrap();
        assert_eq!(growth(&told), None);
    })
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let kv = node.kv();
        // Every unit past the padding unit, of the whole cache and of half of it.
        let (whole, half) = (KV_UNITS - 1, KV_UNITS / 2 - 1);
        assert_eq!(node.units_seen(READER), whole);

        let target = node.successor(background, 2, KV_UNITS / 2);
        assert_eq!(
            target.kv(),
            kv,
            "an epoch of the same layout names the node's region"
        );
        promote(
            background,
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
        promote(
            background,
            &node.schedulers,
            Some(&node.head),
            &node.binding,
            false,
        )
        .unwrap();
        assert_eq!(node.units_seen(READER), whole);
        drop(target);

        let shrunk = node.successor(background, 3, KV_UNITS / 2);
        promote(
            background,
            &shrunk.schedulers,
            Some(&shrunk.head),
            &shrunk.binding,
            false,
        )
        .unwrap();
        assert_eq!(node.units_seen(READER), half);
        let grown = node.successor(background, 4, KV_UNITS);
        promote(
            background,
            &grown.schedulers,
            Some(&grown.head),
            &grown.binding,
            false,
        )
        .unwrap();
        assert_eq!(node.units_seen(READER), whole);
    })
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let kv = node.kv();

        // The node gives back segments 2 and 3 to make room for the target: segments 0 and 1 hold
        // units 1 to 31.
        let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
        assert_eq!(reached, [31]);
        release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            kv,
            31,
        )
        .unwrap();

        // The target maps segments 0 and 1, and its ranks create segment 2 under the target's name,
        // which its head grants; while `node` is still open, `promote` caps at `node`'s live active
        // units (`31`) so `node` never receives allocations inside `[31..47)`.
        let target = node.successor(background, 2, KV_UNITS);
        let created = storage::Segment {
            epoch: 2,
            ordinal: 2,
        };
        target
            .head
            .grant("kv", &[(created, 2 * SEGMENT_UNITS, SEGMENT_UNITS)])
            .unwrap();
        promote(
            background,
            &target.schedulers,
            Some(&target.head),
            &target.binding,
            false,
        )
        .unwrap();
        assert_eq!(node.units_seen(READER), 2 * SEGMENT_UNITS - 1);

        // The rollback: the node serves again over its own segments only.
        promote(
            background,
            &node.schedulers,
            Some(&node.head),
            &node.binding,
            false,
        )
        .unwrap();
        assert_eq!(node.units_seen(READER), 2 * SEGMENT_UNITS - 1);

        // The target ends without withdrawing what it granted. Its segment holds no unit of a
        // region, so it leaves the space (the Storage Server withdraws it once nothing live holds
        // it; here the node's head stands in), and the node grants its own segment there.
        drop(target);
        node.head.withdraw("kv", created).unwrap();
        let own = storage::Segment {
            epoch: 1,
            ordinal: 2,
        };
        node.head
            .grant("kv", &[(own, 2 * SEGMENT_UNITS, SEGMENT_UNITS)])
            .unwrap();
        assert_eq!(
            node.segments_seen(READER),
            [segment(0), segment(1), segment(2)]
        );
        // Once alone on the shared region (`sessions == 1`), `grow_regions` expands cleanly into
        // segment 2.
        super::grow_regions(background, &node.schedulers, &node.head, &node.binding).unwrap();
        assert_eq!(node.units_seen(READER), 3 * SEGMENT_UNITS - 1);
    })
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
        role: proto::config::ReplicaRole::Unified,
        replicas: Vec::new(),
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
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let kv = node.kv();
        let (open, opened) = super::session(&node.head).unwrap();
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
    });
}

/// When a predecessor withdraws tail segments of a shared region while a successor already holds
/// a stale `opened.segments` table, `grant_held` reconciles against the Storage Server's
/// authoritative table (`Request::Segments`) and grants every missing segment contiguously from
/// the true tail with zero gap, while capping the local table to what this engine's ranks map.
#[test]
fn grant_held_reconciles_against_server_table_after_predecessor_withdrawal() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::storage::exclusive::CacheSegment;
        use crate::storage::pool::info::CacheTable;

        let node = Node::start(background);
        let kv = node.kv();

        // Epoch 2 opens while all 4 segments (`0..4`) are granted on the Storage Server.
        let target = node.successor(background, 2, KV_UNITS);
        assert_eq!(
            target.head.session().unwrap().1.segments[0].len(),
            4,
            "target initially caches all 4 segments from Open"
        );

        // Epoch 1 shrinks and withdraws segments 2 and 3 from the shared region (leaving `[0, 1]` on
        // the Storage Server while `target`'s cached `opened.segments[0]` still has stale length 4).
        let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 31, reply)).unwrap();
        assert_eq!(reached, [31]);
        release(
            background,
            &node.schedulers,
            &node.head,
            &node.binding,
            kv,
            31,
        )
        .unwrap();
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
            mapped: held,
        };
        let granted = super::grant_held(&target.head, 0, &[Some(make_table(3))]).unwrap();
        assert_eq!(granted, 1);
        assert_eq!(
            node.segments_seen(READER),
            [segment(0), segment(1), segment(2)]
        );
        assert_eq!(
            target.head.session().unwrap().1.segments[0],
            [segment(0), segment(1), segment(2)]
        );

        // Case B (`kv_rw` after predecessor withdrew tail while successor kept all 4 local segments):
        // Epoch 1 withdraws segment 2 again (server has `[0, 1]`), then target promotes with all 4
        // local segments (`held = 4`) -> must re-grant `[2, 3]` contiguously with zero gap.
        {
            let region_name = super::session(&node.head).unwrap().0.regions[0]
                .name
                .clone();
            node.head.withdraw(&region_name, segment(2).0).unwrap();
        }
        assert_eq!(node.segments_seen(READER), [segment(0), segment(1)]);
        let granted = super::grant_held(&target.head, 0, &[Some(make_table(4))]).unwrap();
        assert_eq!(granted, 2);
        assert_eq!(
            node.segments_seen(READER),
            [segment(0), segment(1), segment(2), segment(3)]
        );
        assert_eq!(
            target.head.session().unwrap().1.segments[0],
            [segment(0), segment(1), segment(2), segment(3)]
        );

        // Case C (rollback safety): if another epoch's segments lie above this engine's `held`,
        // `grant_held` grants 0 and never extends this engine's local table past `held`.
        let granted = super::grant_held(&node.head, 0, &[Some(make_table(2))]).unwrap();
        assert_eq!(granted, 0);
        assert_eq!(
            node.head.session().unwrap().1.segments[0],
            [segment(0), segment(1)]
        );

        // Case D (under-split stated.units on rollback/grow): when `stated.units` is lower than newly
        // granted segments (`!missing.is_empty()`), `grant_held` raises `stated.units` to cover the
        // mapped units; when `missing.is_empty()` (e.g. an explicit `arena_bytes` shrink), it leaves
        // `stated.units` intact.
        {
            let head = &target.head;
            let region_name = super::session(head).unwrap().0.regions[0].name.clone();
            head.withdraw(&region_name, segment(3).0).unwrap();
            head.set_region_units(0, 31).unwrap();
            // `missing` is empty for `held = 3`: explicit smaller `stated.units` stays 31.
            assert_eq!(
                super::grant_held(head, 0, &[Some(make_table(3))]).unwrap(),
                0
            );
            assert_eq!(super::session(head).unwrap().0.regions[0].units, 31);
            // Granting newly created segment 3 (`held = 4`) raises `stated.units` to 63.
            assert_eq!(
                super::grant_held(head, 0, &[Some(make_table(4))]).unwrap(),
                1
            );
            assert_eq!(
                super::session(head).unwrap().0.regions[0].units,
                KV_UNITS - 1
            );
        }
    })
}

/// A move can still refer to the last occupied segment even after the scheduler
/// requests a smaller arena. Only a suffix the server relinquishes can extend
/// the writable arena, and the entire retained prefix must remain addressable.
#[test]
fn an_occupied_tail_keeps_its_mapping_and_gives_no_writable_capacity() {
    use super::dual_arena::withdraw_for_migration;

    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let mapped = KV_UNITS / SEGMENT_UNITS;
        let full = (0..mapped).map(segment).collect::<Vec<_>>();
        let growth = withdraw_for_migration(&node.head, 0, mapped, mapped - 1).unwrap();
        assert_eq!(growth, 0);
        assert_eq!(node.segments_seen(READER), full);
        assert_eq!(node.units_seen(READER), KV_UNITS - 1);

        // Releasing the final segment leaves an occupied segment immediately below it.
        // Ask for both, as a larger writable expansion would.
        let retained = KV_UNITS - SEGMENT_UNITS - 1;
        let reached = ask(&node.schedulers, |reply| {
            Message::Resize(node.kv(), retained, reply)
        })
        .unwrap();
        assert_eq!(reached, [retained]);
        let growth = withdraw_for_migration(&node.head, 0, mapped, mapped - 2).unwrap();
        assert_eq!(growth, 1);
        assert_eq!(node.segments_seen(READER), full[..full.len() - 1]);
        assert_eq!(node.units_seen(READER), retained);
    });
}

/// `withdraw_from_reclaim` never punches an interior gap in the Storage Server segment table when
/// another epoch holds segments past this engine's tail: process-local (`retained = false`)
/// updates only the local table so the rank can release its local VMM, while `retained = true`
/// stops cleanly at the peer's tail.
#[test]
fn withdraw_from_reclaim_preserves_contiguous_server_table_below_peer_tail() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let node = Node::start(background);
        let kv = node.kv();
        let target = node.successor(background, 2, KV_UNITS);

        // Shrink region to 1 segment so withdrawals are not blocked by active region units, and
        // withdraw segment 3 from Epoch 1 so Epoch 1's local table is `[0, 1, 2]` while Epoch 2
        // re-grants segment 3 at the tail of the Storage Server table (`[0, 1, 2, 3]`).
        let reached = ask(&node.schedulers, |reply| Message::Resize(kv, 15, reply)).unwrap();
        assert_eq!(reached, [15]);
        {
            let (from, res) = super::withdraw_from_reclaim(&node.head, 0, 3, true);
            res.unwrap();
            assert_eq!(from, 3);
        }
        {
            let region_name = super::session(&target.head).unwrap().0.regions[0]
                .name
                .clone();
            target.head.grant(&region_name, &[segment(3)]).unwrap();
        }
        assert_eq!(
            node.segments_seen(READER),
            [segment(0), segment(1), segment(2), segment(3)]
        );

        // Retained withdrawal on Epoch 1 from index 1 must NOT withdraw segment 2 out from under
        // segment 3 (zero hole in server table).
        {
            let (from, res) = super::withdraw_from_reclaim(&node.head, 0, 1, true);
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
            let (from, res) = super::withdraw_from_reclaim(&node.head, 0, 1, false);
            res.unwrap();
            assert_eq!(from, 1);
            assert_eq!(
                super::session(&node.head).unwrap().1.segments[0],
                [segment(0)]
            );
        }
        assert_eq!(
            node.segments_seen(READER),
            [segment(0), segment(1), segment(2), segment(3)]
        );
    });
}

fn dual_open(
    epoch: u64,
    rw_name: &str,
    ro_name: &str,
    declare_ro_segments: bool,
) -> storage::runtime::Open {
    use storage::runtime::{Class, Group, Medium, Open, Region};

    let ro_segments = if declare_ro_segments {
        (0..KV_UNITS / SEGMENT_UNITS)
            .map(|ordinal| {
                (
                    storage::Segment { epoch, ordinal },
                    ordinal * SEGMENT_UNITS,
                    SEGMENT_UNITS,
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let slots = format!("slots {epoch}");
    Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            // Epoch-private `kv_rw` is unsegmented (`segments: Vec::new()`), matching production
            // `WriteProtection::Always` dual-arena sessions.
            Region {
                name: rw_name.to_owned(),
                tier: Medium::Device,
                space: rw_name.to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 1,
                units: KV_UNITS - 1,
                limit: KV_UNITS,
                segments: Vec::new(),
                memory: String::new(),
            },
            Region {
                name: ro_name.to_owned(),
                tier: Medium::Device,
                space: ro_name.to_owned(),
                unit_bytes: UNIT_BYTES,
                part_bytes: UNIT_BYTES,
                reserved: 1,
                units: KV_UNITS - 1,
                limit: KV_UNITS,
                segments: ro_segments,
                memory: String::new(),
            },
            Region {
                name: slots.clone(),
                tier: Medium::Device,
                space: slots,
                unit_bytes: 256,
                part_bytes: 256,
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
            tensors: [0; 32],
            encoding: [0; 32],
            context: None,
            pages: Vec::new(),
        }],
        trajectory: 0,
        groups: vec![Group {
            id: crate::executor::tests::GROUP,
            memory: "memory".to_owned(),
            slots: 2,
            regions: vec![vec![0, 1]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![crate::executor::tests::GROUP]],
    }
}

/// Cross-layout epochs (for example TP4 epoch 1 beside TP2 epoch 2 on the same GPU) open distinct
/// `kv_rw` and `kv_ro` regions; `dual_pair_sessions` must report `(1, 1)` for both so neither
/// epoch defers cross-frontier migration merely because another epoch occupies the GPU.
#[test]
fn dual_pair_sessions_reports_cross_layout_private_pair_unshared_beside_other_epoch() {
    use crate::storage::client::StorageClient;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    let server = StorageServer::start();
    let gpu = [0xAA_u8; 16];

    // Reserve GPU quota on epoch 1 so another epoch holds device bytes on the same GPU
    // (`Room::elsewhere > 0` for epoch 2).
    let claim1 = server.claim(1);
    let mut worker_e1 = storage::Client::connect(
        &server.socket,
        storage::Role::Worker {
            scope: storage::Scope {
                deployment: DEPLOYMENT.to_owned(),
                group: "model-0".to_owned(),
                rank: 0,
            },
            generation: 1,
            claim: storage::Claim(claim1),
            epoch: 1,
        },
    )
    .unwrap();
    worker_e1
        .reserve(
            gpu,
            10_000,
            Some(100_000),
            vec![(storage::StorageTag::Private, 4096)],
        )
        .unwrap();

    let head1 = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        1,
        1,
        claim1,
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let _ = head1
        .open(dual_open(1, "kv-rw-e1-tp4", "kv-ro-tp4", true))
        .unwrap();
    let (rw1, ro1) = {
        let (_, opened) = super::session(&head1).unwrap();
        (opened.regions[0].0, opened.regions[1].0)
    };

    let head2 = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        2,
        2,
        server.claim(2),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let _ = head2
        .open(dual_open(2, "kv-rw-e2-tp2", "kv-ro-tp2", true))
        .unwrap();
    let (rw2, ro2) = {
        let (_, opened) = super::session(&head2).unwrap();
        (opened.regions[0].0, opened.regions[1].0)
    };

    assert_eq!(
        super::dual_pair_sessions(&head2, rw2, ro2).unwrap().0,
        (1, 1),
        "cross-layout successor owns its kv_rw/kv_ro privately even while predecessor holds GPU"
    );
    assert_eq!(
        super::dual_pair_sessions(&head1, rw1, ro1).unwrap().0,
        (1, 1),
        "predecessor owns its own TP4 kv_rw/kv_ro privately while cross-layout target warms up"
    );
    drop(worker_e1);
}

/// Same-layout epochs share `kv_ro` while keeping `kv_rw` epoch-private: `dual_pair_sessions` must
/// report `(1, 2)` while the predecessor session is open (upholding `ExpandSingleSession`) and
/// drop to `(1, 1)` as soon as the predecessor closes its buffer-pool session, even if unrelated
/// GPU reservations (such as retained weights) remain on the GPU.
#[test]
fn dual_pair_sessions_tracks_shared_ro_and_unlocks_when_predecessor_session_closes() {
    use crate::storage::client::StorageClient;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    let server = StorageServer::start();
    let gpu = [0xBB_u8; 16];

    // Hold unrelated retained weights on epoch 1's GPU across session close (`Room::elsewhere > 0`).
    let claim1 = server.claim(1);
    let mut retained_weights = storage::Client::connect(
        &server.socket,
        storage::Role::Worker {
            scope: storage::Scope {
                deployment: DEPLOYMENT.to_owned(),
                group: "model-0".to_owned(),
                rank: 0,
            },
            generation: 1,
            claim: storage::Claim(claim1),
            epoch: 1,
        },
    )
    .unwrap();
    retained_weights
        .reserve(
            gpu,
            10_000,
            Some(100_000),
            vec![(storage::StorageTag::Private, 4096)],
        )
        .unwrap();

    let head1 = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        1,
        1,
        claim1,
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let _ = head1
        .open(dual_open(1, "kv-rw-e1", "kv-ro-shared", true))
        .unwrap();

    let head2 = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        2,
        2,
        server.claim(2),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let _ = head2
        .open(dual_open(2, "kv-rw-e2", "kv-ro-shared", false))
        .unwrap();
    let (rw2, ro2) = {
        let (_, opened) = super::session(&head2).unwrap();
        (opened.regions[0].0, opened.regions[1].0)
    };

    let (shared_sessions, v1) = super::dual_pair_sessions(&head2, rw2, ro2).unwrap();
    assert_eq!(
        shared_sessions,
        (1, 2),
        "shared kv_ro must report 2 open sessions while same-layout predecessor is open"
    );

    // Once epoch 1 ends its buffer-pool session, epoch 2 is the sole session on `kv_ro` even
    // though epoch 1's weight reservation stays on the GPU.
    head1.close().unwrap();
    let (solo_sessions, v2) = super::dual_pair_sessions(&head2, rw2, ro2).unwrap();
    assert_eq!(
        solo_sessions,
        (1, 1),
        "closing the predecessor session must immediately report (1, 1) despite retained GPU weights"
    );
    assert!(
        v2 > v1,
        "dual_pair_sessions must advance monotonic mirror version across queries"
    );
    drop(retained_weights);
}

/// Regression test for `#749` (Bug X-4) and `#710`/`#711`/`#726`: when dual-arena `kv_ro`
/// borrows units past its granted segment table via `BufferPool::grow_dual_from_peer` (`"is free
/// or in a region"`), `grant_held_with_blocked` stops immediately at the first held segment and
/// NEVER grants higher tail segments past it, keeping `BufferPool::segments` a gap-free
/// contiguous prefix from unit 0 so subsequent `Open` calls pass `segments::of_table`. Once
/// `kv_ro` shrinks back to its granted prefix, a fresh grow grants all contiguous tail segments
/// cleanly, while unrelated refusals (such as granting past `limit`) still surface as `Err`.
#[test]
fn grant_held_stops_at_held_unit_without_creating_segment_table_holes() {
    use std::collections::BTreeSet;

    use crate::storage::client::StorageClient;
    use crate::storage::exclusive::CacheSegment;
    use crate::storage::pool::info::CacheTable;
    use storage::runtime::{Completion, Request, RequestId};
    use storage::{Interest, QueuePair};
    use testkit::serving::{DEPLOYMENT, StorageServer};

    let server = StorageServer::start();
    let mut open = dual_open(1, "kv-rw-grow", "kv-ro-grow", false);
    // Start `kv_rw` with 2 segments (`31` usable units) and `kv_ro` with ONLY segment 0 (`[0..16)`,
    // `15` usable units, `limit = 64`), matching `#726` / `#749` before `expand_arena` migrates
    // `RwToRo`.
    open.regions[0].units = 2 * SEGMENT_UNITS - 1;
    open.regions[1].units = SEGMENT_UNITS - 1;
    open.regions[1].segments = vec![(
        storage::Segment {
            epoch: 1,
            ordinal: 0,
        },
        0,
        SEGMENT_UNITS,
    )];

    let head = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        1,
        1,
        server.claim(1),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let mut pairs = head.open(open).unwrap();
    let mut pair = pairs.remove(0);
    let (rw_num, ro_num) = {
        let (_, opened) = super::session(&head).unwrap();
        (opened.regions[0].0, opened.regions[1].0)
    };

    let mut seq = 0_u64;
    let mut ask_pair = |pair: &mut QueuePair, req: Request| -> Completion {
        seq += 1;
        let id = RequestId(seq);
        let mut buf = Vec::new();
        req.encode(id, &mut buf);
        assert!(pair.submit(&buf).unwrap());
        let deadline = Instant::now() + LONG;
        let mut record = Vec::new();
        loop {
            let seen = pair.signals();
            if pair.next_completion(&mut record).unwrap() {
                let (got_id, completion) = Completion::decode(&record).unwrap();
                if got_id == id {
                    return completion;
                }
                continue;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                pair.wait(Interest::RECORDS, seen, Some(remaining)).unwrap(),
                "timed out waiting for buffer-pool completion"
            );
        }
    };

    // Shrink `kv_rw` to 1 segment and grow `kv_ro` to 2 segments (`31` units): `BufferPool`
    // borrows `[16..32)` via `grow_dual_from_peer`, so units `[16..32)` are held in `regions[kv_ro]`
    // while `server_segments("kv-ro-grow")` still holds ONLY segment `1/0 @ [0..16)`.
    assert_eq!(
        ask_pair(
            &mut pair,
            Request::SetTarget {
                arena: u32::from(rw_num),
                bytes: u64::from(SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
        ),
        Completion::Resized {
            bytes: u64::from(SEGMENT_UNITS - 1) * UNIT_BYTES,
        }
    );
    assert_eq!(
        ask_pair(
            &mut pair,
            Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: u64::from(2 * SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
        ),
        Completion::Resized {
            bytes: u64::from(2 * SEGMENT_UNITS - 1) * UNIT_BYTES,
        }
    );
    assert_eq!(
        head.server_segments("kv-ro-grow").unwrap(),
        vec![segment(0)],
        "kv_ro must hold units [16..32) in its region while only segment 0 is in server_segments"
    );

    // `grant_held_with_blocked` with 4 segments (`0..4`): missing contiguous prefix from unit 16
    // is `[1/1 @ 16, 1/2 @ 32, 1/3 @ 48]`. Storage Server rejects `1/1 @ 16` with `"is free or in
    // a region"`; we MUST stop immediately at `1/1` and NEVER grant `1/2` or `1/3` past it.
    let table = CacheTable {
        segments: (0..4)
            .map(|ordinal| CacheSegment {
                epoch: 1,
                ordinal,
                units: SEGMENT_UNITS,
            })
            .collect(),
        held: 4,
        mapped: 4,
    };

    let mut blocked = BTreeSet::new();
    let granted =
        super::grant_held_with_blocked(&head, 1, &[Some(table.clone())], &mut blocked).unwrap();
    assert_eq!(
        granted, 0,
        "already-held segment 1/1 must stop contiguous grant before tail segments 1/2 and 1/3"
    );
    assert!(blocked.contains(&1));
    assert_eq!(
        head.server_segments("kv-ro-grow").unwrap(),
        vec![segment(0)],
        "BufferPool::segments must remain a gap-free prefix from unit 0"
    );

    // Subsequent grow round in the same blocked state returns 0 without punching a hole.
    let second =
        super::grant_held_with_blocked(&head, 1, &[Some(table.clone())], &mut blocked).unwrap();
    assert_eq!(second, 0);

    // A second epoch opening the same shared `kv-ro-grow` region (as in `soft-rollback` or
    // `hard-fault` respawn) MUST succeed and produce a gap-free table accepted by
    // `segments::of_table`.
    let head2 = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        2,
        1,
        server.claim(2),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let mut open2 = dual_open(2, "kv-rw-grow-2", "kv-ro-grow", false);
    open2.regions[0].units = SEGMENT_UNITS - 1;
    open2.regions[1].units = SEGMENT_UNITS - 1;
    open2.regions[1].segments = Vec::new();
    let _pairs2 = head2.open(open2).unwrap();
    let (_, opened2) = super::session(&head2).unwrap();
    let planes2 = crate::storage::pool::segments::of_table(&opened2.segments[1])
        .expect("subsequent Open must see a gap-free contiguous segment table from unit 0");
    assert_eq!(planes2.len(), 1);
    assert_eq!(planes2[0].segment.ordinal, 0);
    drop(_pairs2);
    drop(head2);

    // Once `kv_ro` shrinks back to 1 segment (`15` units), `[16..64)` is free again and a fresh
    // grant call grants all three contiguous tail segments `[1/1, 1/2, 1/3]`.
    assert_eq!(
        ask_pair(
            &mut pair,
            Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: u64::from(SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
        ),
        Completion::Resized {
            bytes: u64::from(SEGMENT_UNITS - 1) * UNIT_BYTES,
        }
    );
    let mut fresh_blocked = BTreeSet::new();
    let recovered =
        super::grant_held_with_blocked(&head, 1, &[Some(table)], &mut fresh_blocked).unwrap();
    assert_eq!(
        recovered, 3,
        "after kv_ro shrinks back to its granted prefix, all 3 contiguous segments grant cleanly"
    );
    assert!(fresh_blocked.is_empty());
    assert_eq!(
        head.server_segments("kv-ro-grow").unwrap(),
        vec![segment(0), segment(1), segment(2), segment(3)]
    );

    // Verify a third `Open` observes all 4 back-to-back segments cleanly via `of_table`.
    let head3 = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        3,
        1,
        server.claim(3),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let mut open3 = dual_open(3, "kv-rw-grow-3", "kv-ro-grow", false);
    open3.regions[0].units = SEGMENT_UNITS - 1;
    open3.regions[1].units = SEGMENT_UNITS - 1;
    open3.regions[1].segments = Vec::new();
    let _pairs3 = head3.open(open3).unwrap();
    let (_, opened3) = super::session(&head3).unwrap();
    let planes3 = crate::storage::pool::segments::of_table(&opened3.segments[1])
        .expect("recovered 4-segment table must remain gap-free from unit 0");
    assert_eq!(planes3.len(), 4);
    drop(_pairs3);
    drop(head3);

    // Non-overlap Storage Server refusals (for example granting past the region's `limit = 64`)
    // must still surface as `Err` and never be swallowed.
    let past_limit_table = CacheTable {
        segments: (0..5)
            .map(|ordinal| CacheSegment {
                epoch: 1,
                ordinal,
                units: SEGMENT_UNITS,
            })
            .collect(),
        held: 5,
        mapped: 5,
    };
    let err =
        super::grant_held_with_blocked(&head, 1, &[Some(past_limit_table)], &mut fresh_blocked)
            .unwrap_err();
    assert!(
        !super::is_unit_already_held(&err),
        "past-limit refusal must not be misclassified as already-held: {err:#}"
    );
}

/// Regression test for `#380` (`rank-3` `01_to_tp4` `mapped=2`): `grant_held_with_blocked` must
/// only grant segments in `[0..table.mapped]` (actually mapped in `ro_slots` in exact VA order)
/// and never grant parked `free_slots` or `rw_slots`-borrowed handles in `[table.mapped..table.held]`.
#[test]
fn grant_held_grants_only_mapped_ro_slots_and_never_parked_or_borrowed_segments() {
    use std::collections::BTreeSet;

    use crate::storage::client::StorageClient;
    use crate::storage::exclusive::CacheSegment;
    use crate::storage::pool::info::CacheTable;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    let server = StorageServer::start();
    let mut layout = dual_open(1, "kv-rw-mapped", "kv-ro-mapped", false);
    layout.regions[0].units = SEGMENT_UNITS - 1;
    layout.regions[1].units = 2 * SEGMENT_UNITS - 1;
    layout.regions[1].segments = vec![
        (
            storage::Segment {
                epoch: 1,
                ordinal: 0,
            },
            0,
            SEGMENT_UNITS,
        ),
        (
            storage::Segment {
                epoch: 1,
                ordinal: 1,
            },
            SEGMENT_UNITS,
            SEGMENT_UNITS,
        ),
    ];
    let head = StorageClient::connect_head(
        &server.socket,
        DEPLOYMENT,
        1,
        1,
        server.claim(1),
        crate::storage::client::StorageContext::default(),
    )
    .unwrap();
    let _pairs = head.open(layout).unwrap();

    let seg = |ordinal| storage::Segment { epoch: 1, ordinal };
    let cseg = |ordinal| CacheSegment {
        epoch: 1,
        ordinal,
        units: SEGMENT_UNITS,
    };

    // Suppose `epoch::grow` allocated `3` and `4` parked in `free_slots` while `2` was migrated
    // to `rw_slots` and rehomed: `held = 4` (owned), `mapped = 2` (only `[0, 1]` mapped in
    // `ro_slots`). `grant_held_with_blocked` MUST grant 0 segments and NEVER publish parked `3`/`4`.
    let parked_only = CacheTable {
        segments: vec![cseg(0), cseg(1), cseg(3), cseg(4)],
        held: 4,
        mapped: 2,
    };
    let mut blocked = BTreeSet::new();
    assert_eq!(
        super::grant_held_with_blocked(&head, 1, &[Some(parked_only)], &mut blocked).unwrap(),
        0,
        "parked free_slots handles past table.mapped must never be granted into BufferPool::segments"
    );
    assert_eq!(
        head.server_segments("kv-ro-mapped").unwrap(),
        vec![
            (seg(0), 0, SEGMENT_UNITS),
            (seg(1), SEGMENT_UNITS, SEGMENT_UNITS),
        ],
    );

    // Once `premap_dual_buffers` routes `3` into `rw_slots` and `4` into `ro_slots[2]`,
    // `mapped` advances to 3 with exact `ro_slots` VA order `[0, 1, 4]` (and `3` still in
    // `[mapped..held]`). `grant_held_with_blocked` MUST grant ONLY `(1, 4)` at unit 32.
    let after_premap = CacheTable {
        segments: vec![cseg(0), cseg(1), cseg(4), cseg(3)],
        held: 4,
        mapped: 3,
    };
    assert_eq!(
        super::grant_held_with_blocked(&head, 1, &[Some(after_premap)], &mut blocked).unwrap(),
        1,
        "only the newly mapped ro_slots[2] segment (ordinal 4) must be granted"
    );
    assert_eq!(
        head.server_segments("kv-ro-mapped").unwrap(),
        vec![
            (seg(0), 0, SEGMENT_UNITS),
            (seg(1), SEGMENT_UNITS, SEGMENT_UNITS),
            (seg(4), 2 * SEGMENT_UNITS, SEGMENT_UNITS),
        ],
    );
}

/// Regression test for Defect A (`#812` `TP8->TP4` and `dev-r0` `TP2->TP4` Drain crash):
/// `DualLayout::safe_keep_owned` clamps `keep_owned` to the exact conservation floor that
/// keeps `DualPool::detach(Mutable, keep_owned, bounded_mapped)` above `bounded_mapped` across
/// `peer_borrowed > 0`, `parked_owned > 0`, and `borrowed_tail > 0`, preventing
/// `DualPoolRule::UnboundedMappedSlot` refusals while releasing every unborrowed parked and tail
/// handle above `bounded_mapped`.
#[test]
fn dual_reclaim_info_safe_keep_owned_prevents_unbounded_mapped_slot_across_peer_borrow_and_tail() {
    use hlse_core::dual_pool::{
        DualPool, DualPoolInput, DualPoolOutput, MigrateDir, RetireKind, SlotHandle, Subregion,
    };
    use hlse_core::machine::Machine;

    use crate::storage::pool::info::DualLayout;

    let info_of = |pool: &DualPool, sub: Subregion| -> DualLayout {
        let peer = match sub {
            Subregion::Immutable => Subregion::Mutable,
            Subregion::Mutable => Subregion::Immutable,
        };
        let (mapped, peer_mapped) = match sub {
            Subregion::Immutable => (pool.ro_held() as u32, pool.rw_held() as u32),
            Subregion::Mutable => (pool.rw_held() as u32, pool.ro_held() as u32),
        };
        let (borrowed_slots, aliases) = pool.relocation_plan(peer);
        DualLayout {
            peer_region: 1,
            mapped,
            peer_mapped,
            peer_borrowed: pool.borrowed_by_peer(sub) as u32,
            peer_borrowed_floor: pool.peer_borrowed_floor(sub) as u32,
            peer_borrowed_slots: borrowed_slots.into_iter().map(|s| s as u32).collect(),
            peer_relocation_aliases: aliases
                .into_iter()
                .map(|(s, d)| (s as u32, d as u32))
                .collect(),
            parked_owned: pool.parked_owned(sub) as u32,
            peer_parked_owned: pool.parked_owned(peer) as u32,
            borrowed_tail: pool.borrowed_tail_count(sub) as u32,
            owned: pool.owned_count(sub) as u32,
            seg_units: 1,
        }
    };

    // Case 1 & 2: `ro_slots` borrows 2 `Mutable` handles (`peer_borrowed == 2`), `free_slots`
    // holds 1 parked `Mutable` handle (`parked_owned == 1`), and `rw_slots` maps 4 `Mutable`
    // handles (`owned == 7`, `mapped == 4`).
    let mut pool = DualPool::new(12);
    for id in 0..2u64 {
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: SlotHandle {
                handle_id: id,
                owner: Subregion::Immutable,
                column: 0,
            },
        });
        while pool.next().is_some() {}
    }
    for id in 100..107u64 {
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: SlotHandle {
                handle_id: id,
                owner: Subregion::Mutable,
                column: 3,
            },
        });
        while pool.next().is_some() {}
    }
    // Migrate 2 Mutable handles into `ro_slots` (`RwToRo`), then park 1 Mutable handle into
    // `free_slots`: `rw_held == 4`, `ro_held == 4`, `peer_borrowed(Mutable) == 2`,
    // `parked_owned(Mutable) == 1`, `owned(Mutable) == 7`.
    pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Migrate(MigrateDir::RwToRo),
        count: 2,
    });
    while pool.next().is_some() {}
    pool.take(DualPoolInput::ObserveLeaseDrain);
    pool.take(DualPoolInput::ObservePublishDrain);
    pool.take(DualPoolInput::CompleteRetire);
    while pool.next().is_some() {}
    pool.take(DualPoolInput::BeginRetire {
        kind: RetireKind::Park(Subregion::Mutable),
        count: 1,
    });
    while pool.next().is_some() {}
    pool.take(DualPoolInput::ObserveLeaseDrain);
    pool.take(DualPoolInput::ObservePublishDrain);
    pool.take(DualPoolInput::CompleteRetire);
    while pool.next().is_some() {}

    // Case 1: Scheduler shrunk `kv_rw` to `bounded_mapped = 4` (`from = 4`, equal to `mapped = 4`).
    // Naive `keep_owned = 4` would try to drop 3 handles (1 parked + 2 mapped -> mapped=2 < 4)
    // and fail with `UnboundedMappedSlot`. `safe_keep_owned(4, 4)` returns `6`, releasing only the
    // 1 parked handle while leaving `rw_held == 4` and `ro_held == 4` intact.
    let info = info_of(&pool, Subregion::Mutable);
    assert_eq!(info.owned, 7);
    assert_eq!(info.mapped, 4);
    assert_eq!(info.peer_borrowed, 2);
    assert_eq!(info.parked_owned, 1);
    let keep = info.safe_keep_owned(4, 4);
    assert_eq!(keep, 6);
    pool.take(DualPoolInput::Detach {
        subregion: Subregion::Mutable,
        keep_owned: keep as usize,
        bounded_mapped: 4,
        lease_drained: true,
        publish_drained: true,
    });
    let mut detached = false;
    while let Some(out) = pool.next() {
        assert!(
            !matches!(out, DualPoolOutput::Refused { .. }),
            "must never refuse with UnboundedMappedSlot: {out:?}"
        );
        if matches!(out, DualPoolOutput::Detached { .. }) {
            detached = true;
        }
    }
    assert!(detached);
    assert_eq!(pool.rw_held(), 4);
    assert_eq!(pool.ro_held(), 4);
    assert_eq!(pool.owned_count(Subregion::Mutable), 6);

    // Repeating at `bounded_mapped = 4` with `parked_owned == 0` yields `safe_keep == owned (6)`
    // so callers skip the no-op detach cleanly without refusing.
    let info2 = info_of(&pool, Subregion::Mutable);
    assert_eq!(info2.safe_keep_owned(4, 4), 6);

    // Case 2: Scheduler shrinks `kv_rw` further to `bounded_mapped = 2` (`from = 2`):
    // `safe_keep_owned(2, 2)` returns `4` (`2` mapped + `2` peer_borrowed), releasing exactly 2
    // mapped tail handles down to `rw_held == 2` while preserving `ro_slots` verbatim.
    let keep2 = info2.safe_keep_owned(2, 2);
    assert_eq!(keep2, 4);
    pool.take(DualPoolInput::Detach {
        subregion: Subregion::Mutable,
        keep_owned: keep2 as usize,
        bounded_mapped: 2,
        lease_drained: true,
        publish_drained: true,
    });
    let mut detached2 = false;
    while let Some(out) = pool.next() {
        assert!(
            !matches!(out, DualPoolOutput::Refused { .. }),
            "must never refuse with UnboundedMappedSlot: {out:?}"
        );
        if matches!(out, DualPoolOutput::Detached { .. }) {
            detached2 = true;
        }
    }
    assert!(detached2);
    assert_eq!(pool.rw_held(), 2);
    assert_eq!(pool.ro_held(), 4);
    assert_eq!(pool.owned_count(Subregion::Mutable), 4);

    // Case 3: `borrowed_tail > mapped - bounded_mapped` with `parked_owned > 0` releases ONLY
    // `parked_owned` from `free_slots` without shrinking mapped slots below `bounded_mapped`.
    let synthetic = DualLayout {
        peer_region: 1,
        mapped: 10,
        peer_mapped: 2,
        peer_borrowed: 0,
        peer_borrowed_floor: 2,
        peer_borrowed_slots: Vec::new(),
        peer_relocation_aliases: Vec::new(),
        parked_owned: 3,
        peer_parked_owned: 0,
        borrowed_tail: 5,
        owned: 8,
        seg_units: 1,
    };
    assert_eq!(synthetic.safe_keep_owned(8, 8), 8);
    assert_eq!(synthetic.safe_keep_owned(4, 8), 5);
}

/// Regression test for `#830` #3: `release_parked_dual_segments` releases completely unmapped
/// `free_slots` handles immediately at `Drain { shrink: true }` start (`bounded_mapped == mapped`)
/// without unmapping or disturbing live mapped `rw_slots` or `ro_slots`.
#[test]
fn release_parked_dual_segments_frees_unmapped_free_slots_without_touching_mapped() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        use hlse_core::dual_pool::{
            DualPool, DualPoolInput, DualPoolOutput, RetireKind, SlotHandle, Subregion,
        };
        use hlse_core::machine::Machine;

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::executor::tests::GROUP;
        use crate::process::topology::binding::{Target, WeightBinding};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::DualLayout;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        let server = StorageServer::start();
        let client = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let mut pairs = client
            .open(dual_open(1, "kv-rw-park-drain", "kv-ro-park-drain", true))
            .unwrap();
        let mut pair = pairs.remove(0);
        let (_, opened) = super::session(&client).unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;
        // Shrink `kv_ro` in BufferPool to its 2 mapped segments (`ro_held == 2`), leaving the 2 parked
        // tail segments free for immediate `withdraw_from` at drain start.
        {
            let mut record = Vec::new();
            storage::runtime::Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: u64::from(2 * SEGMENT_UNITS - 1) * UNIT_BYTES,
            }
            .encode(storage::runtime::RequestId(1), &mut record);
            assert!(pair.submit(&record).unwrap());
            loop {
                let seen = pair.signals();
                record.clear();
                if pair.next_completion(&mut record).unwrap() {
                    let (_, completion) = storage::runtime::Completion::decode(&record).unwrap();
                    assert!(matches!(
                        completion,
                        storage::runtime::Completion::Resized { .. }
                    ));
                    break;
                }
                assert!(
                    pair.wait(storage::Interest::RECORDS, seen, Some(LONG))
                        .unwrap()
                );
            }
        }
        let head = client;
        let config = testkit::serving::launch().engine_config;

        // Seed 4 RO segments + 4 RW segments, then park 2 RO segments and 1 RW segment into
        // `free_slots` (`ro_held == 2`, `rw_held == 3`, `parked_owned(RO) == 2`,
        // `parked_owned(RW) == 1`).
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Immutable,
                    column: 0,
                },
            });
            while pool.next().is_some() {}
        }
        for id in 100..104u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Mutable,
                    column: 3,
                },
            });
            while pool.next().is_some() {}
        }
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(Subregion::Immutable),
            count: 2,
        });
        while pool.next().is_some() {}
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        while pool.next().is_some() {}
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(Subregion::Mutable),
            count: 1,
        });
        while pool.next().is_some() {}
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        while pool.next().is_some() {}
        assert_eq!(pool.ro_held(), 2);
        assert_eq!(pool.rw_held(), 3);
        assert_eq!(pool.parked_owned(Subregion::Immutable), 2);
        assert_eq!(pool.parked_owned(Subregion::Mutable), 1);

        let peer_pool = Arc::new(Mutex::new(pool));
        let peer_pool_bg = Arc::clone(&peer_pool);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = {
                            let mut p = peer_pool_bg.lock().unwrap();
                            match &operation {
                                DataOperation::DualLayout { region, .. } => {
                                    let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                        if *region == ro_num {
                                            (
                                                Subregion::Immutable,
                                                Subregion::Mutable,
                                                rw_num,
                                                p.ro_held() as u32,
                                                p.rw_held() as u32,
                                            )
                                        } else {
                                            (
                                                Subregion::Mutable,
                                                Subregion::Immutable,
                                                ro_num,
                                                p.rw_held() as u32,
                                                p.ro_held() as u32,
                                            )
                                        };
                                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                    OperatedReply::DualLayout(Some(DualLayout {
                                        peer_region,
                                        mapped,
                                        peer_mapped,
                                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                        peer_borrowed_slots: borrowed_slots
                                            .into_iter()
                                            .map(|s| s as u32)
                                            .collect(),
                                        peer_relocation_aliases: aliases
                                            .into_iter()
                                            .map(|(s, d)| (s as u32, d as u32))
                                            .collect(),
                                        parked_owned: p.parked_owned(sub) as u32,
                                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                        owned: p.owned_count(sub) as u32,
                                        seg_units: SEGMENT_UNITS,
                                    }))
                                }
                                DataOperation::ReleaseSegments {
                                    region,
                                    from,
                                    bounded_mapped,
                                    ..
                                } => {
                                    let sub = if *region == ro_num {
                                        Subregion::Immutable
                                    } else {
                                        Subregion::Mutable
                                    };
                                    let bounded = bounded_mapped.unwrap_or(*from) as usize;
                                    p.take(DualPoolInput::Detach {
                                        subregion: sub,
                                        keep_owned: *from as usize,
                                        bounded_mapped: bounded,
                                        lease_drained: true,
                                        publish_drained: true,
                                    });
                                    while let Some(out) = p.next() {
                                        assert!(
                                            !matches!(out, DualPoolOutput::Refused { .. }),
                                            "must not refuse parked drain release: {out:?}"
                                        );
                                    }
                                    OperatedReply::Devices(vec![0])
                                }
                                DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                                other => panic!("unexpected peer operation: {other:?}"),
                            }
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );

        let freed = super::release_parked_dual_segments(background, &head, &binding).unwrap();
        assert_eq!(
            freed.len(),
            2,
            "both kv_rw and kv_ro must release their completely unmapped parked handles at drain start"
        );
        {
            let p = peer_pool.lock().unwrap();
            assert_eq!(p.rw_held(), 3, "mapped kv_rw must remain untouched");
            assert_eq!(
                p.parked_owned(Subregion::Mutable),
                0,
                "all parked Mutable handles must be freed at drain start"
            );
            assert_eq!(p.ro_held(), 2, "mapped kv_ro must remain untouched");
            assert_eq!(
                p.parked_owned(Subregion::Immutable),
                0,
                "all parked Immutable handles must be freed at drain start"
            );
        }

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    })
}

/// Regression test for `#851` (1A):
/// 1. `ask_resizes` must cap segmented `kv_ro` to `opened.segments[ro]` (the prefix actually
///    granted in `BufferPool::segments[kv_ro] == BufferPool::mapped[(client, kv_ro)]`) even if
///    `DualArena::ro_mapped` exceeds it, preventing `BufferPool::pin` from hitting
///    `!block_within_client_mapped` (`blocks.rs:620`) and preventing subsequent `Grant` calls from
///    failing with `"is free or in a region"`.
/// 2. `expand_dual_arena(RwToRo)` must NOT migrate ungrantable `column = 3` `Mutable` handles into
///    `kv_ro` while `ro_units + rw_units + free_units < max_dual` (grow rounds still creating
///    real `column = 0` `Immutable` segments), instead cancelling locally with `donor_pinned: true`.
#[test]
fn ask_resizes_caps_kv_ro_to_granted_segments_and_rw_to_ro_defers_while_pool_growing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        use hlse_core::Machine;
        use hlse_core::dual_pool::{DualPool, DualPoolInput, SlotHandle, Subregion};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::executor::tests::GROUP;
        use crate::process::topology::binding::{Target, WeightBinding};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::DualLayout;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        let server = StorageServer::start();
        let client = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let mut open = dual_open(1, "kv-rw-cap", "kv-ro-cap", false);
        // Grant only 1 segment (`SEGMENT_UNITS`, usable = `SEGMENT_UNITS - 1` after reserved unit 0)
        // to `BufferPool::segments[kv_ro]`, while the peer reports `ro_held = 2` and `rw_held = 1`
        // (`3 * SEGMENT_UNITS < KV_UNITS - 1`).
        open.regions[1].segments = vec![(
            storage::Segment {
                epoch: 1,
                ordinal: 0,
            },
            0,
            SEGMENT_UNITS,
        )];
        let _pairs = client.open(open).unwrap();
        let (rw_num, ro_num, ro_reserved) = {
            let (open, opened) = super::session(&client).unwrap();
            (
                opened.regions[0].0,
                opened.regions[1].0,
                open.regions[1].reserved,
            )
        };
        let head = client;
        let config = testkit::serving::launch().engine_config;

        let mut pool = DualPool::new((KV_UNITS / SEGMENT_UNITS) as usize);
        for id in 0..2u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: SlotHandle {
                    handle_id: id,
                    owner: Subregion::Immutable,
                    column: 0,
                },
            });
            while pool.next().is_some() {}
        }
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: SlotHandle {
                handle_id: 100,
                owner: Subregion::Mutable,
                column: 3,
            },
        });
        while pool.next().is_some() {}

        let peer_pool = Arc::new(Mutex::new(pool));
        let peer_pool_bg = Arc::clone(&peer_pool);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = {
                            let p = peer_pool_bg.lock().unwrap();
                            match &operation {
                                DataOperation::DualPoolUnits { .. } => {
                                    OperatedReply::DualPool(Some((
                                        p.ro_held() as u32 * SEGMENT_UNITS,
                                        p.rw_held() as u32 * SEGMENT_UNITS,
                                        p.free_slots().len() as u32 * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )))
                                }
                                DataOperation::DualLayout { region, .. } => {
                                    let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                        if *region == ro_num {
                                            (
                                                Subregion::Immutable,
                                                Subregion::Mutable,
                                                rw_num,
                                                p.ro_held() as u32,
                                                p.rw_held() as u32,
                                            )
                                        } else {
                                            (
                                                Subregion::Mutable,
                                                Subregion::Immutable,
                                                ro_num,
                                                p.rw_held() as u32,
                                                p.ro_held() as u32,
                                            )
                                        };
                                    let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                    OperatedReply::DualLayout(Some(DualLayout {
                                        peer_region,
                                        mapped,
                                        peer_mapped,
                                        peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                        peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                        peer_borrowed_slots: borrowed_slots
                                            .into_iter()
                                            .map(|s| s as u32)
                                            .collect(),
                                        peer_relocation_aliases: aliases
                                            .into_iter()
                                            .map(|(s, d)| (s as u32, d as u32))
                                            .collect(),
                                        parked_owned: p.parked_owned(sub) as u32,
                                        peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                        borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                        owned: p.owned_count(sub) as u32,
                                        seg_units: SEGMENT_UNITS,
                                    }))
                                }
                                DataOperation::StepChunks { .. } => {
                                    OperatedReply::StepChunks(StepChunks::unchunked())
                                }
                                other => panic!(
                                    "unexpected peer operation (must not migrate Mutable into kv_ro): {other:?}"
                                ),
                            }
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![GROUP], Arc::clone(&remote))],
        );

        // 1. `ask_resizes` must cap `kv_ro` at its granted `SEGMENT_UNITS - ro_reserved`, NOT `ro_held`.
        let (tx, rx) = crossbeam_channel::unbounded();
        let (resizing, _) =
            super::ask_resizes(background, std::slice::from_ref(&tx), &head, &binding).unwrap();
        let mut ro_resized_to = None;
        while let Ok(msg) = rx.try_recv() {
            if let Message::Resize(region, units, reply) = msg {
                if region == ro_num {
                    ro_resized_to = Some(units);
                }
                let _ = reply.send(units);
            }
        }
        let _ = super::reached(resizing).unwrap();
        assert_eq!(
            ro_resized_to,
            Some(SEGMENT_UNITS.saturating_sub(ro_reserved)),
            "ask_resizes must cap kv_ro to granted BufferPool::segments units, never ungranted ro_held"
        );

        // 2. `expand_arena(RwToRo)` while pool is below `max_dual` must defer via
        //    `CancelExpand { donor_pinned: true }` without touching `kv_rw`.
        super::expand_arena(
            background,
            &tx,
            &head,
            &binding,
            false,
            super::ExpandRequest {
                target: ro_num,
                donor: rw_num,
                units: SEGMENT_UNITS,
                flight_id: crate::scheduler::ExpandFlightId::Policy(1),
            },
        )
        .unwrap();
        let mut cancelled = None;
        while let Ok(msg) = rx.try_recv() {
            if let Message::CancelExpand {
                target,
                donor_pinned,
                ..
            } = msg
            {
                cancelled = Some((target, donor_pinned));
            }
        }
        assert_eq!(
            cancelled,
            Some((ro_num, true)),
            "RwToRo while grow rounds still have headroom must defer without borrowing Mutable segments"
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    })
}

/// A group whose ranks all lie on a peer process bounds its `slots` region by the step-page
/// chunks the peer maps (`DataOperation::StepChunks`): when the peer maps no chunk, `ask_resizes`
/// first has it map what fits (`DataOperation::GrowStepPages`) and bounds `slots` to the leading
/// slots the chunks then back (`16`, never the region's `64`); when the peer maps chunks with a
/// gap, the bound is the run before the gap (`24`) and nothing is grown. Either way the
/// scheduler is told the chunks the peer maps (`Message::StepChunks`), the gap's chunk included.
#[test]
fn ask_resizes_bounds_a_remote_group_s_slots_by_the_chunks_its_peer_maps() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use storage::runtime::{self, Class, Group, GroupId, Medium, Open, Region};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Target, WeightBinding};
        use crate::storage::client::StorageClient;

        const G_REMOTE: GroupId = GroupId(0);
        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("connect head");

        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: SEGMENT_UNITS,
                    limit: SEGMENT_UNITS,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        SEGMENT_UNITS,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 64,
                    limit: 65,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![Group {
                id: G_REMOTE,
                memory: "node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G_REMOTE]],
        };
        let _pairs = head.open(open).expect("open session");
        let (_, opened) = head.session().expect("session");
        let slots_num = opened.regions[1].0;

        // The peer maps no chunk of eight slots at first, as once its epoch gave every chunk back
        // to an update's other side; `GrowStepPages` maps the two its GPU quota holds.
        let stated = |mapped: &BTreeSet<u32>| StepChunks {
            slots_per_chunk: 8,
            total: 8,
            mapped: mapped.clone(),
        };
        let peer_chunks = Arc::new(Mutex::new(BTreeSet::new()));
        let grow_calls = Arc::new(AtomicUsize::new(0));
        let peer_chunks_bg = Arc::clone(&peer_chunks);
        let grow_calls_bg = Arc::clone(&grow_calls);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let reply = match operation {
                            DataOperation::StepChunks { groups } => {
                                assert_eq!(groups, vec![G_REMOTE]);
                                OperatedReply::StepChunks(stated(&peer_chunks_bg.lock().unwrap()))
                            }
                            DataOperation::GrowStepPages { .. } => {
                                grow_calls_bg.fetch_add(1, Ordering::AcqRel);
                                peer_chunks_bg.lock().unwrap().extend([0, 1]);
                                OperatedReply::Count(2)
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated { reply },
                            })
                            .unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = testkit::serving::launch().engine_config;
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G_REMOTE], Arc::clone(&remote))],
        );

        // The `slots` resize and the chunk statements one `ask_resizes` sends the scheduler.
        let (tx, rx) = crossbeam_channel::unbounded();
        let resize = || {
            let (resizing, wait_before_resume) =
                super::ask_resizes(background, std::slice::from_ref(&tx), &head, &binding).unwrap();
            let mut resized_slots = None;
            let mut statements = Vec::new();
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    Message::Resize(region, units, reply) => {
                        if region == slots_num {
                            resized_slots = Some(units);
                        }
                        let _ = reply.send(units);
                    }
                    Message::StepChunks(group, chunks) => statements.push((group, chunks)),
                    _ => {}
                }
            }
            let _ = super::reached(resizing).unwrap();
            (resized_slots, statements, wait_before_resume)
        };

        // The peer maps no chunk: it grows once, and `slots` is bounded to the 16 slots of chunks 0
        // and 1. Shrinking epoch-private `slots` (64 -> 16) must NOT set `wait_before_resume`,
        // because `Message::StepChunks` and `Message::Resize` precede `Message::Resume` in FIFO
        // order and waiting on `slots` would stall promotion behind streaming pre-copy imports.
        let (resized_slots, statements, wait_before_resume) = resize();
        assert_eq!(grow_calls.load(Ordering::Acquire), 1);
        assert_eq!(resized_slots, Some(16));
        assert!(
            !wait_before_resume,
            "epoch-private slots shrink (64 -> 16) must not force wait_before_resume at Promote"
        );
        assert_eq!(
            statements,
            vec![(G_REMOTE, stated(&BTreeSet::from([0, 1])))]
        );

        // The peer maps chunks 0 to 2 and chunk 4: nothing grows, `slots` is bounded to the 24 slots
        // before the gap, and the scheduler learns of chunk 4 too.
        *peer_chunks.lock().unwrap() = BTreeSet::from([0, 1, 2, 4]);
        let (resized_slots, statements, wait_before_resume) = resize();
        assert_eq!(grow_calls.load(Ordering::Acquire), 1);
        assert_eq!(resized_slots, Some(24));
        assert!(
            !wait_before_resume,
            "epoch-private slots shrink (64 -> 24) must not force wait_before_resume at Promote"
        );
        assert_eq!(
            statements,
            vec![(G_REMOTE, stated(&BTreeSet::from([0, 1, 2, 4])))]
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    })
}

/// Regression for `#2156` Item 3: `epoch::promote(..., readied = false)` (rollback / standby
/// promotion) MUST pre-map trailing step pages via `DataOperation::GrowStepPages` on the control
/// thread BEFORE sending `Resize` and `Resume` even when the peer maps some leading chunks but
/// partial, and MUST fail promotion without resuming if `GrowStepPages` returns a non-quota error.
#[test]
fn promote_unready_premaps_step_pages_on_control_thread_before_resuming_and_fails_on_error() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse,
            MainProcessResponseError, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Target, WeightBinding};
        use crate::scheduler::Message;
        use crate::storage::client::StorageClient;
        use storage::runtime::{self, Class, Group, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        const G_REMOTE: GroupId = GroupId(0);
        const SEGMENT_UNITS: u32 = 8;

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("head");
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 1,
                    units: SEGMENT_UNITS - 1,
                    limit: SEGMENT_UNITS,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        SEGMENT_UNITS,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 64,
                    limit: 65,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![Group {
                id: G_REMOTE,
                memory: "node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G_REMOTE]],
        };
        let _pairs = head.open(open).expect("open session");
        let (_, opened) = head.session().expect("session");
        let slots_num = opened.regions[1].0;

        // The peer maps the first of the eight chunks of eight slots.
        let peer_chunks = Arc::new(Mutex::new(std::collections::BTreeSet::from([0_u32])));
        let fail_grow = Arc::new(AtomicBool::new(false));
        let grow_calls = Arc::new(AtomicUsize::new(0));
        let op_order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let peer_chunks_bg = Arc::clone(&peer_chunks);
        let fail_grow_bg = Arc::clone(&fail_grow);
        let grow_calls_bg = Arc::clone(&grow_calls);
        let op_order_bg = Arc::clone(&op_order);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::RestoreGraphs => {
                                op_order_bg.lock().unwrap().push("restore");
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Unit,
                                }
                            }
                            DataOperation::ReserveServing => {
                                op_order_bg.lock().unwrap().push("reserve");
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Unit,
                                }
                            }
                            DataOperation::GrowStepPages { .. } => {
                                op_order_bg.lock().unwrap().push("grow_step_pages");
                                grow_calls_bg.fetch_add(1, Ordering::AcqRel);
                                if fail_grow_bg.load(Ordering::Acquire) {
                                    MainProcessResponse::failed_error(
                                        MainProcessResponseError::non_fatal(
                                            "simulated driver failure mapping step pages",
                                        ),
                                        &[],
                                        0,
                                    )
                                } else {
                                    peer_chunks_bg.lock().unwrap().extend([1, 2]);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Count(2),
                                    }
                                }
                            }
                            DataOperation::StepChunks { .. } => {
                                op_order_bg.lock().unwrap().push("step_chunks");
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::StepChunks(StepChunks {
                                        slots_per_chunk: 8,
                                        total: 8,
                                        mapped: peer_chunks_bg.lock().unwrap().clone(),
                                    }),
                                }
                            }
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(None),
                            },
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = testkit::serving::launch().engine_config;
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G_REMOTE], Arc::clone(&remote))],
        );

        // Pass 1: `readied = false` with partial step pages (`8 < 64`) MUST run `GrowStepPages` on
        // the control thread BEFORE querying `StepChunks`, sending `Resize(slots, 24)`, and
        // sending `Resume`.
        let (tx, rx) = crossbeam_channel::unbounded();
        let resized_slots = Arc::new(Mutex::new(None::<u32>));
        let saw_resume = Arc::new(AtomicBool::new(false));
        let resized_slots_bg = Arc::clone(&resized_slots);
        let saw_resume_bg = Arc::clone(&saw_resume);
        let sched = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::Resize(region, units, reply) => {
                        if region == slots_num {
                            *resized_slots_bg.lock().unwrap() = Some(units);
                        }
                        let _ = reply.send(units);
                    }
                    Message::Resume => {
                        saw_resume_bg.store(true, Ordering::Release);
                    }
                    _ => {}
                }
            }
        });

        super::promote(
            background,
            std::slice::from_ref(&tx),
            Some(&head),
            &binding,
            false,
        )
        .expect("promote with readied=false succeeds");
        drop(tx);
        sched.join().unwrap();

        assert_eq!(grow_calls.load(Ordering::Acquire), 1);
        assert_eq!(*resized_slots.lock().unwrap(), Some(24));
        assert!(saw_resume.load(Ordering::Acquire));
        assert_eq!(
            *op_order.lock().unwrap(),
            vec!["restore", "reserve", "grow_step_pages", "step_chunks"]
        );

        // Pass 2: non-quota failure in `GrowStepPages` fails `promote` BEFORE sending `Resume`.
        fail_grow.store(true, Ordering::Release);
        let (tx2, rx2) = crossbeam_channel::unbounded();
        let err = super::promote(
            background,
            std::slice::from_ref(&tx2),
            Some(&head),
            &binding,
            false,
        )
        .expect_err("non-quota step-page mapping error must fail promote");
        assert!(
            format!("{err:#}").contains("pre-mapping the promoted engine's step pages"),
            "{err:#}"
        );
        assert!(
            rx2.try_recv().is_err(),
            "failed promote must never send Resize or Resume"
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    })
}

#[test]
fn peer_quota_defers_growth_but_a_transport_fault_surfaces() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse,
            MainProcessResponseError, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Target, WeightBinding};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::{CacheTable, SegmentReach};

        const G_REMOTE: GroupId = GroupId(0);

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("head");
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv_cache".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 1,
                    units: 15,
                    limit: 16,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 64,
                    limit: 65,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G_REMOTE,
                memory: "node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G_REMOTE]],
        };
        let _pairs = head.open(open).expect("open session");

        #[derive(Clone, Copy)]
        enum Mode {
            TypedQuotaOpaqueMessage,
            UntypedStringWithQuotaAndDeferralText,
        }

        let mode = Arc::new(Mutex::new(Mode::TypedQuotaOpaqueMessage));
        let mode_bg = Arc::clone(&mode);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::SegmentTables { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Tables(vec![Some(CacheTable {
                                    held: 0,
                                    mapped: 0,
                                    segments: Vec::new(),
                                })]),
                            },
                            DataOperation::FittingSegments { .. } => {
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Reach(Some(SegmentReach {
                                        fewest: 0,
                                        most: 0,
                                        reach: 4,
                                    })),
                                }
                            }
                            DataOperation::CreateSegments { .. } => {
                                let err = match *mode_bg.lock().unwrap() {
                                    Mode::TypedQuotaOpaqueMessage => {
                                        MainProcessResponseError::quota(
                                            "room temporarily unavailable on peer GPU",
                                        )
                                    }
                                    Mode::UntypedStringWithQuotaAndDeferralText => {
                                        MainProcessResponseError::non_fatal(
                                            "quota Quota deferred while measurement window active derivation",
                                        )
                                    }
                                };
                                MainProcessResponse::failed_error(err, &[], 0)
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = crate::process::updates::program_occupancy_tests::test_engine_config();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G_REMOTE], Arc::clone(&remote))],
        );

        // The peer's refusal carries no quota-related words.
        let progress = super::create_fitting(background, &head, &binding, None, Some(4))
            .expect("typed quota refusal yields cleanly for event-driven resumption");
        assert_eq!(progress, 0);

        // A transport fault with the same wording as a quota denial still fails the operation.
        *mode.lock().unwrap() = Mode::UntypedStringWithQuotaAndDeferralText;
        let err = super::create_fitting(background, &head, &binding, None, None)
            .expect_err("untyped transport failure must not match quota/deferral substrings");
        assert!(
            format!("{err:#}").contains("deferred while measurement window"),
            "{err:#}"
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    })
}

/// Regression test: during startup `settle_warm` (`create_fitting(..., limit = None)`), a shared
/// dual-arena read-only region (`kv_ro` with `sessions > 1` alongside a live predecessor) must not
/// greedily consume remaining free GPU quota before `ready_promotion` / `PrecopyDemand` grows
/// `kv_rw`. Once the predecessor closes (`sessions == 1`), `kv_ro` expands normally.
#[test]
fn create_fitting_startup_settle_skips_shared_dual_kv_ro() {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
    use testkit::LONG;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::storage::client::StorageClient;
    use crate::storage::pool::info::{CacheSegment, CacheTable, SegmentReach};

    const G_REMOTE: GroupId = GroupId(0);

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let connect = |epoch: u64| {
            StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                epoch,
                epoch,
                server.claim(epoch),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head")
        };
        let make_open = |epoch: u64| Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                Region {
                    name: format!("kv_rw_{epoch}"),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 1,
                    units: 15,
                    limit: 64,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv_ro_shared".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 1,
                    units: 15,
                    limit: 64,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G_REMOTE,
                memory: "node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G_REMOTE]],
        };

        let pred = connect(1);
        let pred_pairs = pred.open(make_open(1)).expect("open predecessor session");
        let target = connect(2);
        let target_pairs = target.open(make_open(2)).expect("open target session");
        let (_, opened) = target.session().expect("target session");
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;

        let created: Arc<Mutex<Vec<u8>>> = Arc::default();
        let created_bg = Arc::clone(&created);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::SegmentTables { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Tables(vec![Some(CacheTable {
                                    held: 1,
                                    mapped: 1,
                                    segments: vec![CacheSegment {
                                        epoch: 2,
                                        ordinal: 0,
                                        units: 16,
                                    }],
                                })]),
                            },
                            DataOperation::FittingSegments { region, .. } => {
                                // Only `kv_ro` has fitting room; `kv_rw` is already at its reach.
                                let reach = if region == ro_num { 2 } else { 1 };
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Reach(Some(SegmentReach {
                                        fewest: 1,
                                        most: 1,
                                        reach,
                                    })),
                                }
                            }
                            DataOperation::CreateSegments { region, .. } => {
                                created_bg.lock().unwrap().push(region);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Tables(vec![Some(CacheTable {
                                        held: 2,
                                        mapped: 2,
                                        segments: vec![
                                            CacheSegment {
                                                epoch: 2,
                                                ordinal: 0,
                                                units: 16,
                                            },
                                            CacheSegment {
                                                epoch: 2,
                                                ordinal: 1,
                                                units: 16,
                                            },
                                        ],
                                    })]),
                                }
                            }
                            DataOperation::Places { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Places(Vec::new()),
                            },
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(None),
                            },
                            DataOperation::DualLayout { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualLayout(None),
                            },
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = crate::process::updates::program_occupancy_tests::test_engine_config();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G_REMOTE], Arc::clone(&remote))],
        );

        // While predecessor keeps `kv_ro_shared` at `sessions == 2`, startup settle (`limit = None`)
        // must NOT lock free GPU room into shared `kv_ro`.
        let progress = super::create_fitting(background, &target, &binding, None, None)
            .expect("startup settle with shared kv_ro succeeds");
        assert_eq!(progress, 0);
        assert!(
            !created.lock().unwrap().contains(&ro_num),
            "startup settle must skip shared kv_ro (sessions > 1), created={:?}",
            *created.lock().unwrap()
        );
        assert!(!created.lock().unwrap().contains(&rw_num));

        // Once the predecessor closes (`sessions == 1`), `limit = None` expands `kv_ro`.
        drop(pred_pairs);
        pred.close().expect("close predecessor session");
        drop(pred);
        assert_eq!(
            target
                .server_region_state("kv_ro_shared")
                .expect("query kv_ro_shared state")
                .2,
            Some(1)
        );
        let progress_solo = super::create_fitting(background, &target, &binding, None, None)
            .expect("solo settle expands kv_ro");
        assert!(progress_solo > 0);
        assert!(
            created.lock().unwrap().contains(&ro_num),
            "solo kv_ro (sessions == 1) must expand normally"
        );

        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(target_pairs);
        drop(target);
        drop(server);
    })
}

/// Regression test for same-layout and weight-incompatible switch step-page pre-mapping:
///
/// 1. Same-layout switch: `Message::Precopy` returns fewer sources than `slots_per_chunk` (e.g.
///    4 <= 8 because blocks readable in place are omitted), while the serving predecessor reports
///    16 active requests via `Message::ActiveRequests`. `ready_promotion` must pre-map exact
///    missing chunk `[1]` (not 0 chunks, and not chunk `2`).
/// 2. Weight-incompatible switch: `predecessor_kv_compatible()` is `false`, so `Message::Precopy`
///    is skipped (`opening.precopied.is_empty()`), yet `ready_promotion` still pre-maps chunk
///    `[1]` for the predecessor's 16 active requests.
/// 3. Idle switch: predecessor reports 0 active requests and `Precopy` is empty -> zero
///    `MapStepChunks` operations are sent.
/// 4. Quota deferral: when a peer refuses chunk `1` with typed `quota: true` while chunks `[1, 2]`
///    are needed for 24 active requests, `ready_promotion` succeeds cleanly and stops before
///    asking for chunk `2`.
#[test]
fn ready_promotion_premaps_leading_step_chunks_for_predecessor_active_requests() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
    use testkit::LONG;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, MainProcessResponseError,
        OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::control::host::{ActiveEpochs, PrefixCompatibility};
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::storage::client::StorageClient;
    use crate::storage::pool::info::{CacheSegment, CacheTable};

    const G_REMOTE: GroupId = GroupId(0);

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let connect = |epoch: u64| {
            StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                epoch,
                epoch,
                server.claim(epoch),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head")
        };
        let make_open = |epoch: u64| Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch,
            trial: false,
            regions: vec![
                Region {
                    name: "kv_shared".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 1,
                    units: 15,
                    limit: 16,
                    segments: if epoch == 1 {
                        vec![(
                            storage::Segment {
                                epoch: 1,
                                ordinal: 0,
                            },
                            0,
                            16,
                        )]
                    } else {
                        Vec::new()
                    },
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 128,
                    limit: 129,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![runtime::Group {
                id: G_REMOTE,
                memory: "node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G_REMOTE]],
        };

        let pred = connect(1);
        let pred_pairs = pred.open(make_open(1)).expect("open predecessor session");
        let target = connect(2);
        let target_pairs = target.open(make_open(2)).expect("open target session");

        let mapped_chunks = Arc::new(Mutex::new(BTreeSet::from([0u32])));
        let asked_chunks: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
        let quota_refuse = Arc::new(AtomicBool::new(false));

        let mapped_chunks_bg = Arc::clone(&mapped_chunks);
        let asked_chunks_bg = Arc::clone(&asked_chunks);
        let quota_refuse_bg = Arc::clone(&quota_refuse);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::ReserveServing => MainProcessResponse::Operated {
                                reply: OperatedReply::Unit,
                            },
                            DataOperation::SegmentTables { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Tables(vec![Some(CacheTable {
                                    held: 1,
                                    mapped: 1,
                                    segments: vec![CacheSegment {
                                        epoch: 1,
                                        ordinal: 0,
                                        units: 16,
                                    }],
                                })]),
                            },
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(None),
                            },
                            DataOperation::DualLayout { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualLayout(None),
                            },
                            DataOperation::Places { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Places(Vec::new()),
                            },
                            DataOperation::StepChunks { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::StepChunks(StepChunks {
                                    slots_per_chunk: 8,
                                    total: 16,
                                    mapped: mapped_chunks_bg.lock().unwrap().clone(),
                                }),
                            },
                            DataOperation::StepChunkShortfalls { .. } => {
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Room(BTreeMap::new()),
                                }
                            }
                            DataOperation::PreMapStepChunkIfRoom { chunk, .. } => {
                                asked_chunks_bg.lock().unwrap().push(vec![chunk]);
                                if quota_refuse_bg.load(Ordering::Acquire) {
                                    MainProcessResponse::failed_error(
                                        MainProcessResponseError::quota("simulated GPU quota full"),
                                        &[],
                                        0,
                                    )
                                } else {
                                    mapped_chunks_bg.lock().unwrap().insert(chunk);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Count(1),
                                    }
                                }
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = crate::process::updates::program_occupancy_tests::test_engine_config();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G_REMOTE], Arc::clone(&remote))],
        );

        let pred_active = Arc::new(AtomicUsize::new(16));
        let pred_active_bg = Arc::clone(&pred_active);
        let (pred_tx, pred_rx) = crossbeam_channel::unbounded();
        let pred_sched = std::thread::spawn(move || {
            while let Ok(msg) = pred_rx.recv() {
                if let Message::ActiveRequests(reply) = msg {
                    let _ = reply.send(pred_active_bg.load(Ordering::Acquire));
                }
            }
        });

        let precopy_count = Arc::new(AtomicUsize::new(4));
        let precopy_calls = Arc::new(AtomicUsize::new(0));
        let precopy_count_bg = Arc::clone(&precopy_count);
        let precopy_calls_bg = Arc::clone(&precopy_calls);
        let (target_tx, target_rx) = crossbeam_channel::unbounded();
        let target_sched = std::thread::spawn(move || {
            while let Ok(msg) = target_rx.recv() {
                if let Message::Precopy(reply) = msg {
                    precopy_calls_bg.fetch_add(1, Ordering::AcqRel);
                    let sources = (0..precopy_count_bg.load(Ordering::Acquire))
                        .map(|i| proto::request::wire::PrecopySource {
                            session: 1,
                            owner: i as u64 + 1,
                        })
                        .collect();
                    let _ = reply.send(sources);
                }
            }
        });

        let active_epochs = Arc::new(ActiveEpochs::default());
        let pred_key = (DEPLOYMENT.to_owned(), 1, 1);
        let target_key = (DEPLOYMENT.to_owned(), 2, 2);
        active_epochs.register(pred_key.clone(), PrefixCompatibility::of(&config));
        active_epochs.publish_schedulers(&pred_key, vec![pred_tx.clone()]);
        active_epochs.register(target_key.clone(), PrefixCompatibility::of(&config));

        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.epoch_key = Some(target_key.clone());
        let _entered = ctx.enter();

        // Pass 1: same-layout U2 case (`precopied = 4 <= slots_per_chunk = 8`, `pred_active = 16`).
        let opening = super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &binding,
            2,
            0,
        )
        .expect("same-layout ready_promotion succeeds");
        assert_eq!(opening.precopied.len(), 4);
        assert_eq!(*asked_chunks.lock().unwrap(), vec![vec![1]]);
        assert_eq!(*mapped_chunks.lock().unwrap(), BTreeSet::from([0, 1]));

        // Pass 2: weight-incompatible predecessor (`Precopy` skipped, `pred_active = 16`).
        *mapped_chunks.lock().unwrap() = BTreeSet::from([0]);
        asked_chunks.lock().unwrap().clear();
        precopy_calls.store(0, Ordering::Release);
        let mut diff_cfg = config.clone();
        diff_cfg.model.model = "/models/updated-rl-weights".to_owned();
        active_epochs.register(target_key.clone(), PrefixCompatibility::of(&diff_cfg));
        let opening_incompat = super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &binding,
            2,
            0,
        )
        .expect("weight-incompatible ready_promotion succeeds");
        assert!(opening_incompat.precopied.is_empty());
        assert_eq!(precopy_calls.load(Ordering::Acquire), 0);
        assert_eq!(*asked_chunks.lock().unwrap(), vec![vec![1]]);
        assert_eq!(*mapped_chunks.lock().unwrap(), BTreeSet::from([0, 1]));

        // Pass 3: idle switch (`pred_active = 0`, `precopied = 0`) sends zero PreMapStepChunkIfRoom.
        *mapped_chunks.lock().unwrap() = BTreeSet::from([0]);
        asked_chunks.lock().unwrap().clear();
        pred_active.store(0, Ordering::Release);
        precopy_count.store(0, Ordering::Release);
        super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &binding,
            2,
            0,
        )
        .expect("idle ready_promotion succeeds");
        assert!(asked_chunks.lock().unwrap().is_empty());
        assert_eq!(*mapped_chunks.lock().unwrap(), BTreeSet::from([0]));

        // Pass 4: quota deferral stops cleanly at chunk 1 without asking for chunk 2 or failing.
        *mapped_chunks.lock().unwrap() = BTreeSet::from([0]);
        asked_chunks.lock().unwrap().clear();
        pred_active.store(24, Ordering::Release);
        quota_refuse.store(true, Ordering::Release);
        super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &binding,
            2,
            0,
        )
        .expect("quota deferral during step-chunk pre-mapping must not fail ready_promotion");
        assert_eq!(*asked_chunks.lock().unwrap(), vec![vec![1]]);
        assert_eq!(*mapped_chunks.lock().unwrap(), BTreeSet::from([0]));

        active_epochs.remove(&pred_key);
        drop(_entered);
        drop(active_epochs);
        drop(pred_tx);
        drop(target_tx);
        pred_sched.join().unwrap();
        target_sched.join().unwrap();
        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(target_pairs);
        drop(target);
        drop(pred_pairs);
        drop(pred);
        drop(server);
    })
}

/// Regression for `#1308` (Figure 2 U2 + Curve 4 E06 + Curve 3 S7):
/// 1. When unreclaimed GPU room falls short of a leading step-page chunk (`StepChunkShortfalls`),
///    the preparing target asks the serving predecessor to voluntarily trim ONLY strictly-unheld
///    (`past_running == 0`, `past_unowned == 0`, `pending_demand == 0`) `kv_rw` tail segments
///    without touching shared `kv_ro`. Once the trimmed segments free enough room, the target
///    re-checks `StepChunkShortfalls` and maps chunk `[1]` via `PreMapStepChunkIfRoom`.
/// 2. When the predecessor's tail is pinned by live running requests (`past_running > 0`, E06
///    98.5% full HBM), voluntary trim sends zero `Resize` and releases zero segments, and
///    `ready_promotion` defers cleanly without sending `PreMapStepChunkIfRoom` or `MapStepChunks`.
/// 3. When the predecessor's tail holds unowned cached blocks (`past_unowned > 0`, S7 cached
///    prefix tail), voluntary trim sends zero `Resize`, zero `DemoteUnheld`, zero `Bound`, and
///    releases zero segments, and `ready_promotion` defers cleanly without mapping.
#[test]
fn ready_promotion_voluntary_predecessor_trim_covers_u2_and_defers_e06_and_s7() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use storage::runtime::GroupId;
    use testkit::LONG;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::control::host::{ActiveEpochs, IdleTailTrimmer, PrefixCompatibility};
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::scheduler::TailState;
    use crate::storage::capacity::Room;
    use crate::storage::client::StorageClient;
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    const G0: GroupId = crate::executor::tests::GROUP;
    const GPU0: [u8; 16] = [0xA1; 16];
    const CHUNK_BYTES: u64 = 4096;
    const SEG_UNITS: u32 = 8;
    const UNIT_BYTES: u64 = 256;
    // Each segment frees `SEG_UNITS * UNIT_BYTES = 2048` bytes on GPU0; with 1024 free and
    // `CHUNK_BYTES = 4096`, shortfall is `3072`, requiring exactly `2` trimmed segments (4096 B).

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let connect = |epoch: u64| {
            StorageClient::connect_head(
                &server.socket,
                DEPLOYMENT,
                epoch,
                epoch,
                server.claim(epoch),
                crate::storage::client::StorageContext::default(),
            )
            .expect("head")
        };

        let pred = connect(1);
        let pred_pairs = pred
            .open(dual_open(1, "kv-rw-u2", "kv-ro-u2", false))
            .expect("open predecessor dual session");
        let (_, pred_opened) = super::session(&pred).unwrap();
        let pred_rw_num = pred_opened.regions[0].0;
        let pred_ro_num = pred_opened.regions[1].0;

        let target = connect(2);
        let target_pairs = target
            .open(dual_open(2, "kv-rw-u2-target", "kv-ro-u2", false))
            .expect("open target dual session");

        // Shared simulated GPU free room observed by both predecessor and target peers.
        let free_bytes = Arc::new(AtomicU64::new(1024));
        let pred_rw_owned = Arc::new(AtomicUsize::new(4));
        let pred_rw_mapped = Arc::new(AtomicUsize::new(4));
        let pred_released: Arc<Mutex<Vec<(u8, u32, u32)>>> = Arc::default();

        // Predecessor peer serving `DeviceRooms`, `DualLayout`, and `ReleaseSegments`.
        let pred_listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let pred_addr = pred_listener.endpoint().to_string();
        let free_pred = Arc::clone(&free_bytes);
        let owned_pred = Arc::clone(&pred_rw_owned);
        let mapped_pred = Arc::clone(&pred_rw_mapped);
        let released_pred = Arc::clone(&pred_released);
        let pred_peer = std::thread::spawn(move || {
            let mut channel = register(&pred_addr, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::DeviceRooms { .. } => {
                                let free = free_pred.load(Ordering::Acquire);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::DeviceRooms(vec![(
                                        GPU0,
                                        Room {
                                            quota: free,
                                            quota_deficit: 0,
                                            free,
                                            elsewhere: 0,
                                        },
                                        UNIT_BYTES,
                                    )]),
                                }
                            }
                            DataOperation::DualLayout { region, .. } => {
                                let layout = if region == pred_rw_num {
                                    let owned = owned_pred.load(Ordering::Acquire) as u32;
                                    let mapped = mapped_pred.load(Ordering::Acquire) as u32;
                                    Some(DualLayout {
                                        owned,
                                        mapped,
                                        peer_region: pred_ro_num,
                                        peer_mapped: 2,
                                        peer_borrowed: 0,
                                        peer_borrowed_floor: 2,
                                        peer_borrowed_slots: Vec::new(),
                                        peer_relocation_aliases: Vec::new(),
                                        borrowed_tail: 0,
                                        parked_owned: owned.saturating_sub(mapped),
                                        peer_parked_owned: 0,
                                        seg_units: SEG_UNITS,
                                    })
                                } else {
                                    Some(DualLayout {
                                        owned: 2,
                                        mapped: 2,
                                        peer_region: pred_rw_num,
                                        peer_mapped: mapped_pred.load(Ordering::Acquire) as u32,
                                        peer_borrowed: 0,
                                        peer_borrowed_floor: 4,
                                        peer_borrowed_slots: Vec::new(),
                                        peer_relocation_aliases: Vec::new(),
                                        borrowed_tail: 0,
                                        parked_owned: 0,
                                        peer_parked_owned: 0,
                                        seg_units: SEG_UNITS,
                                    })
                                };
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::DualLayout(layout),
                                }
                            }
                            DataOperation::ReleaseSegments {
                                region,
                                from,
                                bounded_mapped,
                                ..
                            } => {
                                assert_eq!(
                                    region, pred_rw_num,
                                    "shared kv_ro must never be released by voluntary trim"
                                );
                                released_pred.lock().unwrap().push((
                                    region,
                                    from,
                                    bounded_mapped.unwrap_or(from),
                                ));
                                let prev = owned_pred.swap(from as usize, Ordering::AcqRel);
                                mapped_pred.store(
                                    bounded_mapped.unwrap_or(from) as usize,
                                    Ordering::Release,
                                );
                                let freed_segs = prev.saturating_sub(from as usize) as u64;
                                free_pred.fetch_add(
                                    freed_segs * u64::from(SEG_UNITS) * UNIT_BYTES,
                                    Ordering::AcqRel,
                                );
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Devices(vec![0]),
                                }
                            }
                            DataOperation::Places { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Places(Vec::new()),
                            },
                            other => panic!("unexpected predecessor peer op: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected predecessor peer req: {other:?}"),
                }
            }
        });
        let (pred_accepted, pred_channel) =
            accept(&pred_listener, 1, 1, LONG).unwrap().pop().unwrap();
        let pred_remote =
            Remote::spawn(pred_accepted, pred_channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = crate::process::updates::program_occupancy_tests::test_engine_config();
        let pred_binding = Arc::new(WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&pred_remote))],
        ));

        // Target peer serving `StepChunkShortfalls` & `PreMapStepChunkIfRoom`.
        let target_mapped = Arc::new(Mutex::new(BTreeSet::from([0u32])));
        let target_premap_calls: Arc<Mutex<Vec<u32>>> = Arc::default();
        let target_listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let target_addr = target_listener.endpoint().to_string();
        let free_target = Arc::clone(&free_bytes);
        let mapped_target = Arc::clone(&target_mapped);
        let premap_target = Arc::clone(&target_premap_calls);
        let target_peer = std::thread::spawn(move || {
            let mut channel = register(&target_addr, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::ReserveServing => MainProcessResponse::Operated {
                                reply: OperatedReply::Unit,
                            },
                            DataOperation::SegmentTables { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Tables(vec![Some(CacheTable {
                                    held: 1,
                                    mapped: 1,
                                    segments: vec![CacheSegment {
                                        epoch: 1,
                                        ordinal: 0,
                                        units: SEG_UNITS,
                                    }],
                                })]),
                            },
                            DataOperation::DualPoolUnits { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualPool(None),
                            },
                            DataOperation::DualLayout { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualLayout(None),
                            },
                            DataOperation::DeviceRooms { .. } => {
                                let free = free_target.load(Ordering::Acquire);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::DeviceRooms(vec![(
                                        GPU0,
                                        Room {
                                            quota: free,
                                            quota_deficit: 0,
                                            free,
                                            elsewhere: 0,
                                        },
                                        UNIT_BYTES,
                                    )]),
                                }
                            }
                            DataOperation::FittingSegments { .. } => {
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Reach(None),
                                }
                            }
                            DataOperation::Places { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Places(Vec::new()),
                            },
                            DataOperation::StepChunks { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::StepChunks(StepChunks {
                                    slots_per_chunk: 8,
                                    total: 16,
                                    mapped: mapped_target.lock().unwrap().clone(),
                                }),
                            },
                            DataOperation::StepChunkShortfalls { .. } => {
                                let free = free_target.load(Ordering::Acquire);
                                let mut room = BTreeMap::new();
                                if free < CHUNK_BYTES {
                                    room.insert(GPU0, CHUNK_BYTES);
                                }
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Room(room),
                                }
                            }
                            DataOperation::PreMapStepChunkIfRoom { chunk, .. } => {
                                premap_target.lock().unwrap().push(chunk);
                                let free = free_target.load(Ordering::Acquire);
                                assert!(
                                    free >= CHUNK_BYTES,
                                    "PreMapStepChunkIfRoom must never be sent when room < chunk"
                                );
                                mapped_target.lock().unwrap().insert(chunk);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Count(1),
                                }
                            }
                            DataOperation::TrimPredecessorIdleTail { .. } => {
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::IdleTrim {
                                        freed_bytes: 0,
                                        already_satisfied: false,
                                    },
                                }
                            }
                            other => panic!("unexpected target peer op: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected target peer req: {other:?}"),
                }
            }
        });
        let (target_accepted, target_channel) =
            accept(&target_listener, 1, 1, LONG).unwrap().pop().unwrap();
        let target_remote = Remote::spawn(
            target_accepted,
            target_channel,
            Liveness::new(Arc::new(|| {})),
        )
        .unwrap();
        let target_binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&target_remote))],
        );

        // Predecessor scheduler whose tail occupancy is controlled per scenario.
        let tail_state = Arc::new(Mutex::new(TailState {
            reach: 15, // reserved=1 + 15 = 16 units = 2 segments; segments 2..4 are strictly empty!
            running_reach: 15,
            past_unowned: 0,
            past_running: 0,
            pending_demand: 0,
        }));
        let pred_resizes: Arc<Mutex<Vec<(u8, u32)>>> = Arc::default();
        let tail_state_bg = Arc::clone(&tail_state);
        let pred_resizes_bg = Arc::clone(&pred_resizes);
        let (pred_tx, pred_rx) = crossbeam_channel::unbounded();
        let pred_sched = std::thread::spawn(move || {
            while let Ok(msg) = pred_rx.recv() {
                match msg {
                    Message::ActiveRequests(reply) => {
                        let _ = reply.send(16);
                    }
                    Message::PinSharedPrefixes(reply) => {
                        let _ = reply.send(Vec::new());
                    }
                    Message::UnpinSharedPrefixes(_) => {}
                    Message::InspectTail(_region, _units, reply) => {
                        let _ = reply.send(tail_state_bg.lock().unwrap().clone());
                    }
                    Message::Resize(region, units, reply) => {
                        pred_resizes_bg.lock().unwrap().push((region, units));
                        let _ = reply.send(units);
                    }
                    other => panic!("voluntary trim must not send disruptive msg: {other:?}"),
                }
            }
        });

        let (target_tx, target_rx) = crossbeam_channel::unbounded();
        let target_sched = std::thread::spawn(move || {
            while let Ok(msg) = target_rx.recv() {
                match msg {
                    Message::Precopy(reply) => {
                        let _ = reply.send(Vec::new());
                    }
                    Message::Resize(_, units, reply) => {
                        let _ = reply.send(units);
                    }
                    Message::PrecopyDemand(reply) => {
                        let _ = reply.send(crate::scheduler::PrecopyDemand::default());
                    }
                    _ => {}
                }
            }
        });

        let active_epochs = Arc::new(ActiveEpochs::default());
        let pred_key = (DEPLOYMENT.to_owned(), 1, 1);
        let target_key = (DEPLOYMENT.to_owned(), 2, 2);
        active_epochs.register(pred_key.clone(), PrefixCompatibility::of(&config));
        active_epochs.publish_schedulers(&pred_key, vec![pred_tx.clone()]);
        let pred_head_trim = pred.clone();
        let pred_binding_weak = Arc::downgrade(&pred_binding);
        let pred_scheds_trim = vec![pred_tx.clone()];
        let trimmer: IdleTailTrimmer = Arc::new(move |bg, needed| {
            let Some(binding) = pred_binding_weak.upgrade() else {
                return Ok(crate::process::control::host::IdleTrimResult::default());
            };
            super::trim_unheld_kv_tail(bg, &pred_scheds_trim, &pred_head_trim, &binding, needed)
        });
        active_epochs.publish_idle_tail_trimmer(&pred_key, trimmer);
        active_epochs.register(target_key.clone(), PrefixCompatibility::of(&config));

        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.epoch_key = Some(target_key.clone());
        let _entered = ctx.enter();

        // Scenario 1 (Figure 2 U2): strictly-unheld `kv_rw` tail trims 2 segments (4 -> 2), freeing
        // 4096 B so `free_bytes` rises from 1024 -> 5120 >= 4096, and chunk `[1]` maps cleanly.
        super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &target_binding,
            2,
            0,
        )
        .expect("U2 ready_promotion succeeds after voluntary kv_rw tail trim");
        assert_eq!(*pred_resizes.lock().unwrap(), vec![(pred_rw_num, 15)]);
        assert_eq!(*pred_released.lock().unwrap(), vec![(pred_rw_num, 2, 2)]);
        assert_eq!(*target_premap_calls.lock().unwrap(), vec![1]);
        assert_eq!(*target_mapped.lock().unwrap(), BTreeSet::from([0, 1]));

        // Scenario 2 (Curve 4 E06): tight HBM (`free = 1024 < 4096`) and live running requests pin
        // the predecessor tail (`past_running = 39`, `running_reach = 31`). Must send ZERO `Resize`,
        // ZERO `ReleaseSegments`, and ZERO `PreMapStepChunkIfRoom` / `MapStepChunks`.
        free_bytes.store(1024, Ordering::Release);
        pred_rw_owned.store(4, Ordering::Release);
        pred_rw_mapped.store(4, Ordering::Release);
        *target_mapped.lock().unwrap() = BTreeSet::from([0]);
        pred_resizes.lock().unwrap().clear();
        pred_released.lock().unwrap().clear();
        target_premap_calls.lock().unwrap().clear();
        *tail_state.lock().unwrap() = TailState {
            reach: 31,
            running_reach: 31,
            past_unowned: 0,
            past_running: 39,
            pending_demand: 0,
        };
        super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &target_binding,
            2,
            0,
        )
        .expect("E06 tight HBM must defer cleanly without reclaim or handover");
        assert!(pred_resizes.lock().unwrap().is_empty());
        assert!(pred_released.lock().unwrap().is_empty());
        assert!(target_premap_calls.lock().unwrap().is_empty());
        assert_eq!(*target_mapped.lock().unwrap(), BTreeSet::from([0]));

        // Scenario 3 (Curve 3 S7): cached unowned blocks occupy the tail (`past_unowned = 12`,
        // `past_running = 0`). Voluntary trim must NEVER evict cached blocks -> ZERO `Resize`,
        // ZERO `ReleaseSegments`, ZERO `PreMapStepChunkIfRoom`.
        *tail_state.lock().unwrap() = TailState {
            reach: 15,
            running_reach: 15,
            past_unowned: 12,
            past_running: 0,
            pending_demand: 0,
        };
        super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &target_binding,
            2,
            0,
        )
        .expect("S7 cached unowned tail must defer cleanly without eviction");
        assert!(pred_resizes.lock().unwrap().is_empty());
        assert!(pred_released.lock().unwrap().is_empty());
        assert!(target_premap_calls.lock().unwrap().is_empty());
        assert_eq!(*target_mapped.lock().unwrap(), BTreeSet::from([0]));

        active_epochs.clear_idle_tail_trimmer(&pred_key);
        active_epochs.remove(&pred_key);
        assert!(
            Arc::into_inner(pred_binding).is_some(),
            "clearing idle_tail_trimmer must leave zero leaked Arc<WeightBinding> refs"
        );
        drop(_entered);
        drop(active_epochs);
        drop(pred_tx);
        drop(target_tx);
        pred_sched.join().unwrap();
        target_sched.join().unwrap();
        drop(target_binding);
        pred_remote.close();
        target_remote.close();
        pred_peer.join().unwrap();
        target_peer.join().unwrap();
        drop(target_pairs);
        drop(target);
        drop(pred_pairs);
        drop(pred);
        drop(server);
    })
}

/// Regression for `#1308` multi-group concurrency and asymmetric rank safety:
/// 1. Phase 4 pre-maps independent worker groups concurrently (`G0` and `G1` synchronize on a
///    2-party barrier inside `StepChunkShortfalls`, which would deadlock if run serially).
/// 2. When `G1` spans two peers where peer A has room and peer B reports a shortfall, ZERO
///    `PreMapStepChunkIfRoom` is sent to EITHER peer of `G1` (no asymmetric wasted mapping), while
///    `G0` maps chunk `[1]` cleanly.
#[test]
fn ready_promotion_premaps_groups_in_parallel_and_avoids_asymmetric_mapping() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Barrier, Mutex};

    use storage::runtime::{self, Class, GroupId, Medium, Open, Region};
    use testkit::LONG;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::control::host::{ActiveEpochs, PrefixCompatibility};
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::storage::client::StorageClient;
    use crate::storage::pool::info::{CacheSegment, CacheTable};

    const G0: GroupId = GroupId(0);
    const G1: GroupId = GroupId(1);
    const GPU_G1_B: [u8; 16] = [0xB2; 16];

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let target = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            2,
            2,
            server.claim(2),
            crate::storage::client::StorageContext::default(),
        )
        .expect("target head");
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 2,
            trial: false,
            regions: vec![
                Region {
                    name: "kv_shared".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 1,
                    units: 15,
                    limit: 16,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        16,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 128,
                    limit: 129,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![
                runtime::Group {
                    id: G0,
                    memory: "node-a/0".to_owned(),
                    slots: 1,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: Vec::new(),
                },
                runtime::Group {
                    id: G1,
                    memory: "node-b/0".to_owned(),
                    slots: 1,
                    regions: vec![vec![0]],
                    receives: Vec::new(),
                    parts: Vec::new(),
                },
            ],
            schedulers: vec![vec![G0], vec![G1]],
        };
        let target_pairs = target.open(open).expect("open target");

        let parallel_barrier = Arc::new(Barrier::new(2));
        let spawn_peer = |first_rank: u32,
                          barrier: Option<Arc<Barrier>>,
                          shortfall_gpu: Option<[u8; 16]>| {
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let premap_calls: Arc<Mutex<Vec<u32>>> = Arc::default();
            let premap_calls_bg = Arc::clone(&premap_calls);
            let mapped = Arc::new(Mutex::new(BTreeSet::from([0u32])));
            let mapped_bg = Arc::clone(&mapped);
            let thread = std::thread::spawn(move || {
                let mut channel = register(&address, first_rank, 1, LONG).unwrap();
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            let response = match operation {
                                DataOperation::ReserveServing => MainProcessResponse::Operated {
                                    reply: OperatedReply::Unit,
                                },
                                DataOperation::SegmentTables { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![Some(CacheTable {
                                            held: 1,
                                            mapped: 1,
                                            segments: vec![CacheSegment {
                                                epoch: 1,
                                                ordinal: 0,
                                                units: 16,
                                            }],
                                        })]),
                                    }
                                }
                                DataOperation::DualPoolUnits { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::DualPool(None),
                                    }
                                }
                                DataOperation::DualLayout { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::DualLayout(None),
                                },
                                DataOperation::Places { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::Places(Vec::new()),
                                },
                                DataOperation::StepChunks { .. } => MainProcessResponse::Operated {
                                    reply: OperatedReply::StepChunks(StepChunks {
                                        slots_per_chunk: 8,
                                        total: 16,
                                        mapped: mapped_bg.lock().unwrap().clone(),
                                    }),
                                },
                                DataOperation::StepChunkShortfalls { .. } => {
                                    if let Some(b) = &barrier {
                                        b.wait();
                                    }
                                    let mut room = BTreeMap::new();
                                    if let Some(gpu) = shortfall_gpu {
                                        room.insert(gpu, 4096);
                                    }
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Room(room),
                                    }
                                }
                                DataOperation::PreMapStepChunkIfRoom { chunk, .. } => {
                                    premap_calls_bg.lock().unwrap().push(chunk);
                                    mapped_bg.lock().unwrap().insert(chunk);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Count(1),
                                    }
                                }
                                DataOperation::TrimPredecessorIdleTail { .. } => {
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::IdleTrim {
                                            freed_bytes: 0,
                                            already_satisfied: false,
                                        },
                                    }
                                }
                                other => panic!("unexpected peer op: {other:?}"),
                            };
                            channel.deliver(&FromPeer { id, response }).unwrap();
                        }
                        MainProcessRequest::Close => return,
                        other => panic!("unexpected peer req: {other:?}"),
                    }
                }
            });
            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            (remote, thread, premap_calls, mapped)
        };

        // G0 peer has full room; G1 spans peer A (full room) + peer B (shortfall on GPU_G1_B).
        let (remote_g0, thread_g0, calls_g0, mapped_g0) =
            spawn_peer(1, Some(Arc::clone(&parallel_barrier)), None);
        let (remote_g1_a, thread_g1_a, calls_g1_a, mapped_g1_a) =
            spawn_peer(2, Some(Arc::clone(&parallel_barrier)), None);
        let (remote_g1_b, thread_g1_b, calls_g1_b, mapped_g1_b) =
            spawn_peer(3, None, Some(GPU_G1_B));

        let config = crate::process::updates::program_occupancy_tests::test_engine_config();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![
                (vec![G0], Arc::clone(&remote_g0)),
                (vec![G1], Arc::clone(&remote_g1_a)),
                (vec![G1], Arc::clone(&remote_g1_b)),
            ],
        );

        let (pred_tx, pred_rx) = crossbeam_channel::unbounded();
        let pred_sched = std::thread::spawn(move || {
            while let Ok(msg) = pred_rx.recv() {
                if let Message::ActiveRequests(reply) = msg {
                    // 32 active across 2 target schedulers -> 16 target_requests/group -> chunk [1].
                    let _ = reply.send(32);
                }
            }
        });

        let spawn_target_sched = || {
            let (tx, rx) = crossbeam_channel::unbounded();
            let thread = std::thread::spawn(move || {
                while let Ok(msg) = rx.recv() {
                    if let Message::Precopy(reply) = msg {
                        let _ = reply.send(Vec::new());
                    }
                }
            });
            (tx, thread)
        };
        let (t0_tx, t0_thread) = spawn_target_sched();
        let (t1_tx, t1_thread) = spawn_target_sched();

        let active_epochs = Arc::new(ActiveEpochs::default());
        let pred_key = (DEPLOYMENT.to_owned(), 1, 1);
        let target_key = (DEPLOYMENT.to_owned(), 2, 2);
        active_epochs.register(pred_key.clone(), PrefixCompatibility::of(&config));
        active_epochs.publish_schedulers(&pred_key, vec![pred_tx.clone()]);
        active_epochs.register(target_key.clone(), PrefixCompatibility::of(&config));

        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.epoch_key = Some(target_key.clone());
        let _entered = ctx.enter();

        super::ready_promotion(
            background,
            &[t0_tx.clone(), t1_tx.clone()],
            &target,
            &binding,
            2,
            0,
        )
        .expect("parallel multi-group ready_promotion succeeds");

        assert_eq!(*calls_g0.lock().unwrap(), vec![1]);
        assert_eq!(*mapped_g0.lock().unwrap(), BTreeSet::from([0, 1]));
        assert!(
            calls_g1_a.lock().unwrap().is_empty(),
            "peer A of G1 must NOT map chunk 1 asymmetrically when peer B lacks room"
        );
        assert!(calls_g1_b.lock().unwrap().is_empty());
        assert_eq!(*mapped_g1_a.lock().unwrap(), BTreeSet::from([0]));
        assert_eq!(*mapped_g1_b.lock().unwrap(), BTreeSet::from([0]));

        active_epochs.remove(&pred_key);
        drop(_entered);
        drop(active_epochs);
        drop(pred_tx);
        drop(t0_tx);
        drop(t1_tx);
        pred_sched.join().unwrap();
        t0_thread.join().unwrap();
        t1_thread.join().unwrap();
        drop(binding);
        remote_g0.close();
        remote_g1_a.close();
        remote_g1_b.close();
        thread_g0.join().unwrap();
        thread_g1_a.join().unwrap();
        thread_g1_b.join().unwrap();
        drop(target_pairs);
        drop(target);
        drop(server);
    })
}

/// Verifies that `ActiveEpochs::clear_idle_tail_trimmer` waits until an in-flight voluntary trim
/// finishes and drops its temporary `Arc` upgrade, guaranteeing `Arc::into_inner` succeeds cleanly.
#[test]
fn active_epochs_clear_idle_tail_trimmer_drains_in_flight_trim_before_teardown() {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use crate::process::control::host::{
        ActiveEpochs, IdleTailTrimmer, IdleTrimResult, PrefixCompatibility,
    };

    let config = crate::process::updates::program_occupancy_tests::test_engine_config();
    let active = Arc::new(ActiveEpochs::default());
    let pred_key = ("dep".to_owned(), 1, 1);
    let target_key = ("dep".to_owned(), 2, 2);
    active.register(pred_key.clone(), PrefixCompatibility::of(&config));
    active.register(target_key.clone(), PrefixCompatibility::of(&config));

    let resource = Arc::new(42u64);
    let weak = Arc::downgrade(&resource);
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    let trimmer: IdleTailTrimmer = Arc::new(move |_bg, _needed| {
        let held = weak.upgrade().expect("resource alive during trim");
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
        drop(held);
        Ok(IdleTrimResult {
            freed_bytes: 1024,
            already_satisfied: false,
        })
    });
    active.publish_idle_tail_trimmer(&pred_key, trimmer);

    let active_trim = Arc::clone(&active);
    let target_key_bg = target_key.clone();
    let trim_thread = std::thread::spawn(move || {
        platform::background::run(platform::Admission::Immediate, |bg| {
            let mut needed = BTreeMap::new();
            needed.insert([1u8; 16], 4096);
            active_trim
                .trim_latest_predecessor_idle_tail(&target_key_bg, bg, &needed)
                .expect("trim succeeds")
        })
    });
    entered_rx.recv().expect("trim entered");

    let cleared = Arc::new(AtomicBool::new(false));
    let cleared_bg = Arc::clone(&cleared);
    let active_clear = Arc::clone(&active);
    let pred_key_bg = pred_key.clone();
    let clear_thread = std::thread::spawn(move || {
        active_clear.clear_idle_tail_trimmer(&pred_key_bg);
        cleared_bg.store(true, Ordering::Release);
    });

    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !cleared.load(Ordering::Acquire),
        "clear_idle_tail_trimmer must block while a trim is in flight"
    );

    release_tx.send(()).unwrap();
    clear_thread.join().unwrap();
    assert!(cleared.load(Ordering::Acquire));
    assert_eq!(
        trim_thread.join().unwrap(),
        IdleTrimResult {
            freed_bytes: 1024,
            already_satisfied: false
        }
    );
    assert_eq!(
        Arc::into_inner(resource),
        Some(42),
        "unique ownership must be restored once clear_idle_tail_trimmer returns"
    );
}

/// Regression for 1A (`WeightBinding::restructuring` contract):
/// `lift_reclaim`, `grow_round`, and `expand_arena` (both terminal `send_resize` and
/// `TailWait::Immediate` `Message::Bound`) must drop `WeightBinding::restructuring` /
/// `restructuring_groups` before awaiting scheduler replies so a stalled or slow scheduler
/// `Resize`/`Bound` never blocks concurrent structural operations across the epoch.
#[test]
fn restructuring_lock_is_not_held_across_scheduler_waits_in_lift_reclaim_grow_round_and_expand_arena()
 {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use hlse_core::Machine;
    use hlse_core::dual_pool::{DualPool, DualPoolInput, SlotHandle, Subregion};
    use service::lock;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::executor::tests::GROUP;
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::process::updates::operations::{handover, reclaim};
    use crate::scheduler::{Bounded, Message};
    use crate::storage::client::StorageClient;
    use crate::storage::pool::StepChunks;
    use crate::storage::pool::info::{CacheTable, DualLayout, SegmentReach};

    let server = StorageServer::start();
    let head = Arc::new(
        StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap(),
    );
    let mut open = dual_open(1, "kv-rw-unlocked", "kv-ro-unlocked", false);
    open.regions[1].segments = vec![(
        storage::Segment {
            epoch: 1,
            ordinal: 0,
        },
        0,
        SEGMENT_UNITS,
    )];
    let _pairs = head.open(open).unwrap();
    let (rw_num, ro_num) = {
        let (_, opened) = super::session(&head).unwrap();
        (opened.regions[0].0, opened.regions[1].0)
    };
    let config = testkit::serving::launch().engine_config;

    // Seed a full `DualPool` (`KV_UNITS / SEGMENT_UNITS` segments total): 1 `Immutable`,
    // `total - 2` `Mutable`, and 1 parked `Mutable` in `free_slots`.
    let total_segs = (KV_UNITS / SEGMENT_UNITS) as usize;
    let mut pool = DualPool::new(total_segs);
    pool.take(DualPoolInput::SeedMapped {
        subregion: Subregion::Immutable,
        handle: SlotHandle {
            handle_id: 0,
            owner: Subregion::Immutable,
            column: 0,
        },
    });
    while pool.next().is_some() {}
    for id in 1..total_segs.saturating_sub(1) {
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: SlotHandle {
                handle_id: 100 + id as u64,
                owner: Subregion::Mutable,
                column: 3,
            },
        });
        while pool.next().is_some() {}
    }
    // Park 1 Mutable segment into `free_slots` so `expand_arena(kv_rw)` first exercises the
    // `free_slots` -> terminal `send_resize` path, then leaves `free_slots` empty with a full
    // pool (`ro + rw == max_dual`) so `expand_arena(kv_ro)` exercises `TailWait::Immediate`.
    pool.take(DualPoolInput::AllocateParked {
        handle: SlotHandle {
            handle_id: 999,
            owner: Subregion::Mutable,
            column: 3,
        },
        front: false,
    });
    while pool.next().is_some() {}

    let peer_pool = Arc::new(Mutex::new(pool));
    let peer_pool_bg = Arc::clone(&peer_pool);
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let peer_thread = std::thread::spawn(move || {
        let mut channel = register(&address, 1, 1, LONG).unwrap();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            match request {
                MainProcessRequest::Data { operation } => {
                    let reply = {
                        let mut p = peer_pool_bg.lock().unwrap();
                        match &operation {
                            DataOperation::DualPoolUnits { .. } => OperatedReply::DualPool(Some((
                                p.ro_held() as u32 * SEGMENT_UNITS,
                                p.rw_held() as u32 * SEGMENT_UNITS,
                                p.free_slots().len() as u32 * SEGMENT_UNITS,
                                SEGMENT_UNITS,
                            ))),
                            DataOperation::DualLayout { region, .. } => {
                                let (sub, peer_sub, peer_region, mapped, peer_mapped) =
                                    if *region == ro_num {
                                        (
                                            Subregion::Immutable,
                                            Subregion::Mutable,
                                            rw_num,
                                            p.ro_held() as u32,
                                            p.rw_held() as u32,
                                        )
                                    } else {
                                        (
                                            Subregion::Mutable,
                                            Subregion::Immutable,
                                            ro_num,
                                            p.rw_held() as u32,
                                            p.ro_held() as u32,
                                        )
                                    };
                                let (borrowed_slots, aliases) = p.relocation_plan(peer_sub);
                                OperatedReply::DualLayout(Some(DualLayout {
                                    peer_region,
                                    mapped,
                                    peer_mapped,
                                    peer_borrowed: p.borrowed_by_peer(sub) as u32,
                                    peer_borrowed_floor: p.peer_borrowed_floor(sub) as u32,
                                    peer_borrowed_slots: borrowed_slots
                                        .into_iter()
                                        .map(|s| s as u32)
                                        .collect(),
                                    peer_relocation_aliases: aliases
                                        .into_iter()
                                        .map(|(s, d)| (s as u32, d as u32))
                                        .collect(),
                                    parked_owned: p.parked_owned(sub) as u32,
                                    peer_parked_owned: p.parked_owned(peer_sub) as u32,
                                    borrowed_tail: p.borrowed_tail_count(sub) as u32,
                                    owned: p.owned_count(sub) as u32,
                                    seg_units: SEGMENT_UNITS,
                                }))
                            }
                            DataOperation::MapFreeSegments { region, count, .. } => {
                                let sub = if *region == ro_num {
                                    Subregion::Immutable
                                } else {
                                    Subregion::Mutable
                                };
                                p.take(DualPoolInput::MapFree {
                                    target: sub,
                                    count: *count as usize,
                                });
                                let mapped = match p.next() {
                                    Some(hlse_core::dual_pool::DualPoolOutput::MapFree {
                                        count,
                                        ..
                                    }) => count as u32,
                                    other => panic!("unexpected MapFree output: {other:?}"),
                                };
                                while p.next().is_some() {}
                                OperatedReply::MappedFree {
                                    pool: Some((
                                        p.ro_held() as u32 * SEGMENT_UNITS,
                                        p.rw_held() as u32 * SEGMENT_UNITS,
                                        p.free_slots().len() as u32 * SEGMENT_UNITS,
                                        SEGMENT_UNITS,
                                    )),
                                    mapped,
                                }
                            }
                            DataOperation::StepChunks { .. } => {
                                OperatedReply::StepChunks(StepChunks::unchunked())
                            }
                            DataOperation::GrowStepPages { .. } => OperatedReply::Count(0),
                            DataOperation::SetDualRwDemand { .. } => OperatedReply::Unit,
                            DataOperation::Places { .. } => OperatedReply::Places(Vec::new()),
                            DataOperation::SegmentTables { .. } => {
                                OperatedReply::Tables(vec![Some(CacheTable {
                                    held: 1,
                                    mapped: 1,
                                    segments: Vec::new(),
                                })])
                            }
                            DataOperation::FittingSegments { .. } => {
                                OperatedReply::Reach(Some(SegmentReach {
                                    fewest: 1,
                                    most: 1,
                                    reach: 1,
                                }))
                            }
                            DataOperation::DeviceRooms { .. } => {
                                OperatedReply::DeviceRooms(Vec::new())
                            }
                            other => panic!("unexpected peer operation: {other:?}"),
                        }
                    };
                    channel
                        .deliver(&FromPeer {
                            id,
                            response: MainProcessResponse::Operated { reply },
                        })
                        .unwrap();
                }
                MainProcessRequest::Close => return,
                other => panic!("unexpected peer request: {other:?}"),
            }
        }
    });

    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
    let binding = Arc::new(WeightBinding::new(
        Vec::new(),
        Target::of(&config, BTreeMap::new()),
        vec![(vec![GROUP], Arc::clone(&remote))],
    ));

    type WaitOp =
        Box<dyn FnOnce(&platform::Background, &crossbeam_channel::Sender<Message>) + Send>;

    // Helper: runs `op` on a worker thread while a fake scheduler pauses on the first matching
    // blocking message (`Resize` or `InspectTail`), proves `binding.restructuring()` is
    // immediately acquirable while the scheduler wait is blocked, then releases the reply.
    let assert_unlocked_during = |label: &'static str, pause_on_inspect: bool, op: WaitOp| {
        let (tx, rx) = crossbeam_channel::unbounded::<Message>();
        let (paused_tx, paused_rx) = crossbeam_channel::bounded::<()>(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(1);
        let sched = std::thread::spawn(move || {
            let mut paused = false;
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::Resize(_, units, reply) => {
                        if !pause_on_inspect && !paused {
                            paused = true;
                            let _ = paused_tx.send(());
                            let _ = release_rx.recv();
                        }
                        let _ = reply.send(units);
                    }
                    Message::ExpandResize(_, units, reply) => {
                        if !pause_on_inspect && !paused {
                            paused = true;
                            let _ = paused_tx.send(());
                            let _ = release_rx.recv();
                        }
                        let _ = reply.send(Some(units));
                    }
                    Message::Bound(_, units, _, _, reply) => {
                        let _ = reply.send(Bounded::Held {
                            units,
                            reach: units,
                            requests: 1,
                            lends: 0,
                        });
                    }
                    Message::InspectTail(_, _, reply) => {
                        if pause_on_inspect && !paused {
                            paused = true;
                            let _ = paused_tx.send(());
                            let _ = release_rx.recv();
                        }
                        let _ = reply.send(crate::scheduler::TailState {
                            reach: KV_UNITS,
                            running_reach: KV_UNITS,
                            past_unowned: 0,
                            past_running: 0,
                            pending_demand: 0,
                        });
                    }
                    _ => {}
                }
            }
        });

        let tx_op = tx.clone();
        let worker = std::thread::spawn(move || {
            platform::background::run(platform::Admission::Immediate, |bg| op(bg, &tx_op));
        });

        paused_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|e| panic!("{label}: scheduler never hit expected wait: {e}"));

        // If `op` held `binding.restructuring()` or `restructuring_groups(&[GROUP])` across the
        // scheduler wait, this lock acquisition would deadlock and fail the 2s timeout.
        let binding_probe = Arc::clone(&binding);
        let (got_lock_tx, got_lock_rx) = crossbeam_channel::bounded::<()>(1);
        let probe = std::thread::spawn(move || {
            let _held = binding_probe.restructuring();
            let _ = got_lock_tx.send(());
        });
        let acquired = got_lock_rx.recv_timeout(Duration::from_secs(2)).is_ok();
        let _ = release_tx.send(());
        worker.join().unwrap();
        drop(tx);
        sched.join().unwrap();
        probe.join().unwrap();
        assert!(
            acquired,
            "{label}: WeightBinding::restructuring must NOT be held across scheduler wait"
        );
    };

    // 1. `reclaim::lift_reclaim` must drop `binding.restructuring()` before awaiting `Resize`.
    {
        let head = Arc::clone(&head);
        let binding = Arc::clone(&binding);
        assert_unlocked_during(
            "lift_reclaim",
            false,
            Box::new(move |bg, tx| {
                let switch_host = Mutex::new(reclaim::ReclaimState::default());
                let plans = Mutex::new(handover::Plans::default());
                let gpu = [0x88_u8; 16];
                let lift_gen = lock(&switch_host).clear_pending(gpu);
                let _ = reclaim::lift_reclaim(
                    bg,
                    std::slice::from_ref(tx),
                    &head,
                    &binding,
                    &switch_host,
                    &plans,
                    (gpu, lift_gen),
                )
                .expect("lift_reclaim succeeds");
            }),
        );
    }

    // 2. `epoch::grow_round` must drop `restructuring_groups` before awaiting `Resize`.
    {
        let head = Arc::clone(&head);
        let binding = Arc::clone(&binding);
        assert_unlocked_during(
            "grow_round",
            false,
            Box::new(move |bg, tx| {
                let mut blocked = BTreeSet::new();
                let _ = super::grow_round(
                    bg,
                    std::slice::from_ref(tx),
                    &head,
                    &binding,
                    1,
                    &mut blocked,
                )
                .expect("grow_round succeeds");
            }),
        );
    }

    // 3. `epoch::expand_arena` (free_slots -> terminal `send_resize`) must drop `held` before `Resize`.
    {
        let head = Arc::clone(&head);
        let binding = Arc::clone(&binding);
        assert_unlocked_during(
            "expand_arena(free_slots)",
            false,
            Box::new(move |bg, tx| {
                super::expand_arena(
                    bg,
                    tx,
                    &head,
                    &binding,
                    false,
                    super::ExpandRequest {
                        target: rw_num,
                        donor: ro_num,
                        units: SEGMENT_UNITS,
                        flight_id: crate::scheduler::ExpandFlightId::Policy(1),
                    },
                )
                .expect("expand_arena from free_slots succeeds");
            }),
        );
    }

    // 4. `epoch::expand_arena` (`RwToRo` -> `TailWait::Immediate` `Message::Bound`) must run
    //    `bound_region_tail` via `held.unlocked(...)` instead of holding `restructuring_groups`.
    {
        let head = Arc::clone(&head);
        let binding = Arc::clone(&binding);
        assert_unlocked_during(
            "expand_arena(TailWait::Immediate)",
            true,
            Box::new(move |bg, tx| {
                super::expand_arena(
                    bg,
                    tx,
                    &head,
                    &binding,
                    false,
                    super::ExpandRequest {
                        target: ro_num,
                        donor: rw_num,
                        units: SEGMENT_UNITS,
                        flight_id: crate::scheduler::ExpandFlightId::Policy(2),
                    },
                )
                .expect("expand_arena TailWait::Immediate succeeds");
            }),
        );
    }

    drop(binding);
    remote.close();
    peer_thread.join().unwrap();
    drop(head);
    drop(server);
}

/// Regression for the `E06` rollback `ro_held == 0` fault: when a dual-arena `ImmutableArena`
/// (`kv_ro`, `reserved = 1`) somehow has `mapped == 0`:
/// 1. `grow_round` with zero room for `kv_ro` segment 0 defers cleanly without letting Phase A
///    allocate quota into `kv_rw` ahead of the missing reserved segment;
/// 2. `grow_round` once room opens restores `kv_ro` segment 0 strictly BEFORE `kv_rw` growth;
/// 3. `epoch::promote(..., readied = false)` refuses to resume `Serving` if `kv_ro` segment 0
///    cannot be restored, and restores `kv_ro` segment 0 BEFORE sending `Resume` once room exists.
#[test]
fn grow_round_and_promote_restore_missing_reserved_segment_before_serving_or_rw_growth() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        use crate::executor::messages::{
            DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
        };
        use crate::executor::peers::{Liveness, Remote, accept, register};
        use crate::process::topology::binding::{Target, WeightBinding};
        use crate::storage::client::StorageClient;
        use crate::storage::pool::StepChunks;
        use crate::storage::pool::info::{CacheSegment, CacheTable, SegmentReach};
        use storage::runtime::{self, Class, Group, GroupId, Medium, Open, Region};
        use testkit::LONG;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        const G0: GroupId = GroupId(0);
        const SEG_UNITS: u32 = 16;

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("head");
        let open = Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv 0 rw".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    reserved: 0,
                    units: 4 * SEG_UNITS,
                    limit: 4 * SEG_UNITS,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv 0 ro".to_owned(),
                    tier: Medium::Device,
                    space: "kv 0 ro".to_owned(),
                    unit_bytes: 1024,
                    part_bytes: 1024,
                    // Mirrors production `topology/ranks/layout.rs:250` (`reserved == 0` on
                    // `kv_ro` while `VA_ARENA_BASE + 0` still requires segment 0 mapped).
                    reserved: 0,
                    units: 4 * SEG_UNITS,
                    limit: 4 * SEG_UNITS,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 8,
                    limit: 9,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![Group {
                id: G0,
                memory: "node-a/0".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![G0]],
        };
        let _pairs = head.open(open).expect("open dual session");
        let (_, opened) = head.session().expect("session");
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;

        let ro_held = Arc::new(Mutex::new(0_u32));
        let ro_mapped = Arc::new(Mutex::new(0_u32));
        let rw_mapped = Arc::new(Mutex::new(0_u32));
        let free_slots = Arc::new(Mutex::new(0_u32));
        let allow_ro_fit = Arc::new(AtomicBool::new(false));
        let allow_ro_create = Arc::new(AtomicBool::new(false));
        let park_ro_create = Arc::new(AtomicBool::new(false));
        let created_order = Arc::new(Mutex::new(Vec::<u8>::new()));
        let created_targets = Arc::new(Mutex::new(Vec::<(u8, Option<u32>)>::new()));
        let promote_ops = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let ro_held_bg = Arc::clone(&ro_held);
        let ro_mapped_bg = Arc::clone(&ro_mapped);
        let rw_mapped_bg = Arc::clone(&rw_mapped);
        let free_slots_bg = Arc::clone(&free_slots);
        let allow_ro_fit_bg = Arc::clone(&allow_ro_fit);
        let allow_ro_create_bg = Arc::clone(&allow_ro_create);
        let park_ro_create_bg = Arc::clone(&park_ro_create);
        let created_order_bg = Arc::clone(&created_order);
        let created_targets_bg = Arc::clone(&created_targets);
        let promote_ops_bg = Arc::clone(&promote_ops);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            let make_table = |held: u32, mapped: u32| CacheTable {
                held,
                mapped,
                segments: (0..4_u32)
                    .map(|ordinal| CacheSegment {
                        epoch: 1,
                        ordinal,
                        units: SEG_UNITS,
                    })
                    .collect(),
            };
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::RestoreGraphs
                            | DataOperation::ReserveServing
                            | DataOperation::SetDualRwDemand { .. } => {
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Unit,
                                }
                            }
                            DataOperation::GrowStepPages { .. } => {
                                promote_ops_bg.lock().unwrap().push("grow_step_pages");
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Count(0),
                                }
                            }
                            DataOperation::StepChunks { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::StepChunks(StepChunks::unchunked()),
                            },
                            DataOperation::DualPoolUnits { .. } => {
                                let ro = *ro_mapped_bg.lock().unwrap() * SEG_UNITS;
                                let rw = *rw_mapped_bg.lock().unwrap() * SEG_UNITS;
                                let free = *free_slots_bg.lock().unwrap() * SEG_UNITS;
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::DualPool(Some((ro, rw, free, SEG_UNITS))),
                                }
                            }
                            DataOperation::DualLayout { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DualLayout(None),
                            },
                            DataOperation::SegmentTables { region, .. } => {
                                let (held, mapped) = if region == ro_num {
                                    (*ro_held_bg.lock().unwrap(), *ro_mapped_bg.lock().unwrap())
                                } else {
                                    let m = *rw_mapped_bg.lock().unwrap();
                                    (m, m)
                                };
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Tables(vec![Some(make_table(
                                        held, mapped,
                                    ))]),
                                }
                            }
                            DataOperation::FittingSegments { region, .. } => {
                                let cur = if region == ro_num {
                                    *ro_held_bg.lock().unwrap()
                                } else {
                                    *rw_mapped_bg.lock().unwrap()
                                };
                                let reach = if region == ro_num {
                                    if allow_ro_fit_bg.load(Ordering::Acquire) {
                                        (cur + 1).min(4)
                                    } else {
                                        cur
                                    }
                                } else {
                                    (cur + 2).min(4)
                                };
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Reach(Some(SegmentReach {
                                        fewest: cur,
                                        most: cur,
                                        reach,
                                    })),
                                }
                            }
                            DataOperation::CreateSegments { region, to, .. } => {
                                created_order_bg.lock().unwrap().push(region);
                                created_targets_bg.lock().unwrap().push((region, to));
                                if region == ro_num {
                                    if !allow_ro_create_bg.load(Ordering::Acquire) {
                                        MainProcessResponse::failed_error(
                                            crate::executor::messages::MainProcessResponseError::quota(
                                                "no reclaimable quota remains for kv_ro segment 0",
                                            ),
                                            &[],
                                            0,
                                        )
                                    } else {
                                        promote_ops_bg.lock().unwrap().push("create_ro");
                                        let target = to.unwrap_or(4);
                                        let mut h = ro_held_bg.lock().unwrap();
                                        let mut m = ro_mapped_bg.lock().unwrap();
                                        let added = target.saturating_sub(*h);
                                        *h = (*h).max(target);
                                        if park_ro_create_bg.load(Ordering::Acquire) {
                                            *free_slots_bg.lock().unwrap() += added;
                                        } else {
                                            *m = (*m).saturating_add(added);
                                        }
                                        MainProcessResponse::Operated {
                                            reply: OperatedReply::Tables(vec![Some(make_table(
                                                *h, *m,
                                            ))]),
                                        }
                                    }
                                } else {
                                    let mut g = rw_mapped_bg.lock().unwrap();
                                    *g = to.unwrap_or(4);
                                    MainProcessResponse::Operated {
                                        reply: OperatedReply::Tables(vec![Some(make_table(
                                            *g, *g,
                                        ))]),
                                    }
                                }
                            }
                            DataOperation::MapFreeSegments { region, count, .. } => {
                                assert_eq!(region, ro_num);
                                promote_ops_bg.lock().unwrap().push("map_free_ro");
                                let mut free = free_slots_bg.lock().unwrap();
                                let moved = (*free).min(count);
                                *free -= moved;
                                let mut m = ro_mapped_bg.lock().unwrap();
                                *m += moved;
                                let ro = *m * SEG_UNITS;
                                let rw = *rw_mapped_bg.lock().unwrap() * SEG_UNITS;
                                let remaining_free = *free * SEG_UNITS;
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::MappedFree {
                                        pool: Some((ro, rw, remaining_free, SEG_UNITS)),
                                        mapped: moved,
                                    },
                                }
                            }
                            DataOperation::Places { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Places(Vec::new()),
                            },
                            DataOperation::DeviceRooms { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DeviceRooms(Vec::new()),
                            },
                            other => panic!("unexpected peer operation: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = testkit::serving::launch().engine_config;
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&remote))],
        );

        let (tx, rx) = crossbeam_channel::unbounded();
        let (resumed_tx, resumed_rx) = crossbeam_channel::unbounded();
        let sched = std::thread::spawn(move || {
            while let Ok(msg) = rx.recv() {
                match msg {
                    Message::Resize(_, units, reply) => {
                        let _ = reply.send(units);
                    }
                    Message::InspectTail(_, _, reply) => {
                        let _ = reply.send(crate::scheduler::TailState {
                            reach: 0,
                            running_reach: 0,
                            past_unowned: 0,
                            past_running: 0,
                            pending_demand: 0,
                        });
                    }
                    Message::Resume => {
                        let _ = resumed_tx.send(());
                    }
                    _ => {}
                }
            }
        });
        let drain_sched = || {
            let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
            tx.send(Message::InspectTail(ro_num, 0, reply_tx)).unwrap();
            reply_rx.recv_timeout(LONG).unwrap();
        };

        // Case 1: `grow_round` when `kv_ro` segment 0 cannot fit (`allow_ro_fit = false`) stays
        // opportunistic (never calls `CreateSegments`/reclaim) and must NOT steal quota into
        // `kv_rw`.
        let mut blocked = BTreeSet::new();
        let (created, _) = super::grow_round(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            1,
            &mut blocked,
        )
        .expect("grow_round defers cleanly on reserved shortfall");
        assert_eq!(created, 0);
        assert!(
            created_order.lock().unwrap().is_empty(),
            "grow_round must neither reclaim kv_ro nor allocate kv_rw ahead of unmapped kv_ro seg 0"
        );

        // Case 2: `epoch::promote` with `allow_ro_fit = false` and hard quota refusal on
        // `CreateSegments` (`allow_ro_create = false`) still refuses to resume `Serving` AND does
        // not run `GrowStepPages` ahead of missing `VA_ARENA_BASE + 0`.
        promote_ops.lock().unwrap().clear();
        created_order.lock().unwrap().clear();
        created_targets.lock().unwrap().clear();
        let err = super::promote(
            background,
            std::slice::from_ref(&tx),
            Some(&head),
            &binding,
            false,
        )
        .expect_err("promote must refuse to serve when CreateSegments fails for kv_ro seg 0");
        assert!(
            format!("{err:#}").contains("reserved leading segments"),
            "{err:#}"
        );
        assert_eq!(*created_targets.lock().unwrap(), vec![(ro_num, Some(1))]);
        drain_sched();
        assert!(
            resumed_rx.try_recv().is_err(),
            "failed promote must never send Resume"
        );
        assert!(
            !promote_ops.lock().unwrap().contains(&"grow_step_pages"),
            "failed promote must not consume quota in GrowStepPages before restoring kv_ro seg 0"
        );

        // Case 3: tight-quota `epoch::promote` (`allow_ro_fit = false`, simulating `fits = 0` with
        // reclaimable predecessor bytes `elsewhere > 0`, `allow_ro_create = true`) MUST call
        // `CreateSegments` directly to reclaim `kv_ro` segment 0 strictly BEFORE `GrowStepPages`
        // and `Resume` instead of failing on `fits = 0`.
        allow_ro_create.store(true, Ordering::Release);
        created_order.lock().unwrap().clear();
        created_targets.lock().unwrap().clear();
        promote_ops.lock().unwrap().clear();
        super::promote(
            background,
            std::slice::from_ref(&tx),
            Some(&head),
            &binding,
            false,
        )
        .expect("tight-quota promote must reclaim missing reserved segment 0 via CreateSegments");
        assert_eq!(*ro_mapped.lock().unwrap(), 1);
        assert_eq!(*created_targets.lock().unwrap(), vec![(ro_num, Some(1))]);
        assert_eq!(
            *promote_ops.lock().unwrap(),
            vec!["create_ro", "grow_step_pages"],
            "promote must restore kv_ro segment 0 BEFORE GrowStepPages consumes quota"
        );
        resumed_rx
            .recv_timeout(LONG)
            .expect("tight-quota promote must send Resume");
        assert!(resumed_rx.try_recv().is_err());

        // Case 4: reset `ro_held = 0, ro_mapped = 0`; once local room exists (`allow_ro_fit =
        // true`), `grow_round` restores `kv_ro` segment 0 strictly BEFORE growing `kv_rw`.
        *ro_held.lock().unwrap() = 0;
        *ro_mapped.lock().unwrap() = 0;
        created_order.lock().unwrap().clear();
        allow_ro_fit.store(true, Ordering::Release);
        let (created, _) = super::grow_round(
            background,
            std::slice::from_ref(&tx),
            &head,
            &binding,
            1,
            &mut blocked,
        )
        .expect("grow_round restores reserved segment 0 then grows kv_rw");
        assert!(created >= 2);
        assert_eq!(*ro_mapped.lock().unwrap(), 1);
        assert_eq!(*rw_mapped.lock().unwrap(), 2);
        assert_eq!(
            *created_order.lock().unwrap(),
            vec![ro_num, rw_num],
            "reserved kv_ro segment 0 must be created before writable kv_rw segments"
        );

        // Case 5: `DualPool` cross-subregion ownership skew (`ro_held = 1`, `ro_mapped = 0`,
        // `free_slots = 0`) where `CreateSegments` parks the new handle into `free_slots`:
        // `promote` must request `to = held + (needed - mapped) = 2` (so `prepare_restore_subregion`
        // does not no-op on `target <= owned`) and map the parked handle into `kv_ro` BEFORE
        // `GrowStepPages` and `Resume`.
        *ro_held.lock().unwrap() = 1;
        *ro_mapped.lock().unwrap() = 0;
        *free_slots.lock().unwrap() = 0;
        allow_ro_fit.store(false, Ordering::Release);
        park_ro_create.store(true, Ordering::Release);
        created_targets.lock().unwrap().clear();
        promote_ops.lock().unwrap().clear();
        super::promote(
            background,
            std::slice::from_ref(&tx),
            Some(&head),
            &binding,
            false,
        )
        .expect("promote restores parked reserved segment 0 when held > mapped");
        assert_eq!(*ro_held.lock().unwrap(), 2);
        assert_eq!(*ro_mapped.lock().unwrap(), 1);
        assert_eq!(*free_slots.lock().unwrap(), 0);
        assert_eq!(*created_targets.lock().unwrap(), vec![(ro_num, Some(2))]);
        assert_eq!(
            *promote_ops.lock().unwrap(),
            vec!["create_ro", "map_free_ro", "grow_step_pages"],
            "promote must create, map parked free handle, then GrowStepPages"
        );
        resumed_rx
            .recv_timeout(LONG)
            .expect("parked-handle promote must send Resume");
        assert!(resumed_rx.try_recv().is_err());

        drop(tx);
        sched.join().unwrap();
        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(head);
        drop(server);
    })
}

/// Regression for 2-host `DP8 -> TP8` pre-cutover preparation (`#1539` P0 #2):
/// - Local in-process predecessors report only `32` active requests (host 0's 4 DP8 replicas) and
///   `PrecopyDemand` observes only `32` local precopied owners (`4096 B` unseeded across 32 owners),
///   while `predecessor_active_rows = 64` carries the cluster-wide active working set across both
///   hosts.
/// - `ready_promotion` must:
///   1. scale unshared `kv_rw` growth proportionally from `32` observed owners to `64` expected
///      requests (`8192 B` = 8 segments + verified `DualExpandPolicy` headroom),
///   2. dispatch `DataOperation::TrimPredecessorIdleTail` to the peer host when the peer GPU
///      reports a step-chunk shortfall that local in-process trimming cannot satisfy, and
///   3. pre-map all missing leading step-page chunks `1..=7` (`64` slots total) before parking
///      rather than stopping at `4` chunks (`32` slots).
#[test]
fn ready_promotion_sizes_step_chunks_and_kv_rw_to_cluster_active_rows_and_trims_peer_idle_tail() {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use storage::runtime::GroupId;
    use testkit::serving::{DEPLOYMENT, StorageServer};

    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::control::host::{ActiveEpochs, PrefixCompatibility};
    use crate::process::topology::binding::{Target, WeightBinding};
    use crate::storage::client::StorageClient;
    use crate::storage::pool::info::{CacheSegment, CacheTable, DualLayout};

    const G0: GroupId = crate::executor::tests::GROUP;
    const GPU_PEER: [u8; 16] = [0xD8; 16];
    const CHUNK_BYTES: u64 = 4096;

    platform::background::run(platform::Admission::Immediate, |background| {
        let server = StorageServer::start();
        let target = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            2,
            2,
            server.claim(2),
            crate::storage::client::StorageContext::default(),
        )
        .expect("head");
        let _pairs = target
            .open(dual_open(2, "kv-rw-dp8-tp8", "kv-ro-dp8-tp8", false))
            .expect("open target dual session");
        let (_, opened) = super::session(&target).unwrap();
        let rw_num = opened.regions[0].0;
        let ro_num = opened.regions[1].0;

        // 1 segment = `SEGMENT_UNITS * UNIT_BYTES`; 32 local precopied owners report 1 full
        // segment of unseeded demand (`SEGMENT_UNITS * UNIT_BYTES`). Scaling to cluster-wide 64
        // active requests doubles unseeded demand to `2 * SEGMENT_UNITS` units (+ `reserved = 1`
        // -> `3` needed segments) + `DualExpandPolicy` headroom (`rw_headroom_units(0, 1) + 2`),
        // capped by `max_segs = KV_UNITS / SEGMENT_UNITS`.
        let local_unseeded_bytes = u64::from(SEGMENT_UNITS) * UNIT_BYTES;
        let scaled_units = 2 * SEGMENT_UNITS;
        let needed_total = scaled_units.saturating_add(1).div_ceil(SEGMENT_UNITS);
        let headroom = hlse_core::dual_pool::expand::rw_headroom_units(0, 1).saturating_add(2);
        let max_segs = KV_UNITS / SEGMENT_UNITS;
        let expected_rw_segs = needed_total.saturating_add(headroom).min(max_segs);

        let rw_owned = Arc::new(AtomicU32::new(1));
        let rw_demand_seen: Arc<Mutex<Vec<u32>>> = Arc::default();
        let rw_create_targets: Arc<Mutex<Vec<Option<u32>>>> = Arc::default();
        type TrimLog = Arc<Mutex<Vec<BTreeMap<[u8; 16], u64>>>>;
        let peer_trim_calls: TrimLog = Arc::default();
        let peer_room_freed = Arc::new(AtomicBool::new(false));
        let premap_chunks: Arc<Mutex<Vec<u32>>> = Arc::default();
        let mapped_chunks: Arc<Mutex<BTreeSet<u32>>> = Arc::new(Mutex::new(BTreeSet::from([0u32])));

        let rw_owned_bg = Arc::clone(&rw_owned);
        let rw_demand_bg = Arc::clone(&rw_demand_seen);
        let rw_create_bg = Arc::clone(&rw_create_targets);
        let peer_trim_bg = Arc::clone(&peer_trim_calls);
        let peer_room_bg = Arc::clone(&peer_room_freed);
        let premap_bg = Arc::clone(&premap_chunks);
        let mapped_bg = Arc::clone(&mapped_chunks);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).unwrap();
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data { operation } => {
                        let response = match operation {
                            DataOperation::ReserveServing => MainProcessResponse::Operated {
                                reply: OperatedReply::Unit,
                            },
                            DataOperation::SetDualRwDemand {
                                demand_segments, ..
                            } => {
                                rw_demand_bg.lock().unwrap().push(demand_segments);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Unit,
                                }
                            }
                            DataOperation::CreateSegments { to, .. } => {
                                rw_create_bg.lock().unwrap().push(to);
                                let next = to.unwrap_or(1);
                                rw_owned_bg.store(next, Ordering::Release);
                                let segments = (0..next)
                                    .map(|ordinal| CacheSegment {
                                        epoch: 2,
                                        ordinal,
                                        units: SEGMENT_UNITS,
                                    })
                                    .collect();
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Tables(vec![Some(CacheTable {
                                        held: next,
                                        mapped: next,
                                        segments,
                                    })]),
                                }
                            }
                            DataOperation::SegmentTables { .. } => {
                                let owned = rw_owned_bg.load(Ordering::Acquire);
                                let segments = (0..owned)
                                    .map(|ordinal| CacheSegment {
                                        epoch: 2,
                                        ordinal,
                                        units: SEGMENT_UNITS,
                                    })
                                    .collect();
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Tables(vec![Some(CacheTable {
                                        held: owned,
                                        mapped: owned,
                                        segments,
                                    })]),
                                }
                            }
                            DataOperation::DualPoolUnits { .. } => {
                                let owned = rw_owned_bg.load(Ordering::Acquire);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::DualPool(Some((
                                        SEGMENT_UNITS,
                                        owned * SEGMENT_UNITS,
                                        0,
                                        SEGMENT_UNITS,
                                    ))),
                                }
                            }
                            DataOperation::DualLayout { region, .. } => {
                                let owned = rw_owned_bg.load(Ordering::Acquire);
                                let layout = if region == rw_num {
                                    Some(DualLayout {
                                        owned,
                                        mapped: owned,
                                        peer_region: ro_num,
                                        peer_mapped: 1,
                                        peer_borrowed: 0,
                                        peer_borrowed_floor: 1,
                                        peer_borrowed_slots: Vec::new(),
                                        peer_relocation_aliases: Vec::new(),
                                        borrowed_tail: 0,
                                        parked_owned: 0,
                                        peer_parked_owned: 0,
                                        seg_units: SEGMENT_UNITS,
                                    })
                                } else {
                                    None
                                };
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::DualLayout(layout),
                                }
                            }
                            DataOperation::Places { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::Places(Vec::new()),
                            },
                            DataOperation::DeviceRooms { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::DeviceRooms(Vec::new()),
                            },
                            DataOperation::FittingSegments { .. } => {
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Reach(None),
                                }
                            }
                            DataOperation::StepChunks { .. } => MainProcessResponse::Operated {
                                reply: OperatedReply::StepChunks(StepChunks {
                                    slots_per_chunk: 8,
                                    total: 16,
                                    mapped: mapped_bg.lock().unwrap().clone(),
                                }),
                            },
                            DataOperation::StepChunkShortfalls { .. } => {
                                let mut room = BTreeMap::new();
                                if !peer_room_bg.load(Ordering::Acquire) {
                                    room.insert(GPU_PEER, CHUNK_BYTES);
                                }
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Room(room),
                                }
                            }
                            DataOperation::TrimPredecessorIdleTail { needed_by_gpu } => {
                                peer_trim_bg.lock().unwrap().push(needed_by_gpu);
                                peer_room_bg.store(true, Ordering::Release);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::IdleTrim {
                                        freed_bytes: CHUNK_BYTES,
                                        already_satisfied: false,
                                    },
                                }
                            }
                            DataOperation::PreMapStepChunkIfRoom { chunk, .. } => {
                                assert!(
                                    peer_room_bg.load(Ordering::Acquire),
                                    "must not pre-map chunk {chunk} before peer idle-tail trim"
                                );
                                premap_bg.lock().unwrap().push(chunk);
                                mapped_bg.lock().unwrap().insert(chunk);
                                MainProcessResponse::Operated {
                                    reply: OperatedReply::Count(1),
                                }
                            }
                            other => panic!("unexpected peer op: {other:?}"),
                        };
                        channel.deliver(&FromPeer { id, response }).unwrap();
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer req: {other:?}"),
                }
            }
        });
        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
        let config = crate::process::updates::program_occupancy_tests::test_engine_config();
        let binding = WeightBinding::new(
            Vec::new(),
            Target::of(&config, BTreeMap::new()),
            vec![(vec![G0], Arc::clone(&remote))],
        );

        // Local host predecessor only holds 32 of the 64 cluster-wide active requests.
        let (pred_tx, pred_rx) = crossbeam_channel::unbounded();
        let pred_sched = std::thread::spawn(move || {
            while let Ok(msg) = pred_rx.recv() {
                if let Message::ActiveRequests(reply) = msg {
                    let _ = reply.send(32);
                }
            }
        });

        let (target_tx, target_rx) = crossbeam_channel::unbounded();
        let target_sched = std::thread::spawn(move || {
            while let Ok(msg) = target_rx.recv() {
                match msg {
                    Message::Resize(_, units, reply) => {
                        let _ = reply.send(units);
                    }
                    Message::PrecopyDemand(reply) => {
                        let _ = reply.send(crate::scheduler::PrecopyDemand {
                            owners: 32,
                            regions: vec![(rw_num, local_unseeded_bytes)],
                        });
                    }
                    Message::Precopy(reply) => {
                        let sources = (1..=32u64)
                            .map(|owner| proto::request::wire::PrecopySource { session: 1, owner })
                            .collect();
                        let _ = reply.send(sources);
                    }
                    _ => {}
                }
            }
        });

        let active_epochs = Arc::new(ActiveEpochs::default());
        let pred_key = (DEPLOYMENT.to_owned(), 1, 1);
        let target_key = (DEPLOYMENT.to_owned(), 2, 2);
        active_epochs.register(pred_key.clone(), PrefixCompatibility::of(&config));
        active_epochs.publish_schedulers(&pred_key, vec![pred_tx.clone()]);
        active_epochs.register(target_key.clone(), PrefixCompatibility::of(&config));

        let mut ctx = EpochContext::default();
        ctx.active_epochs = Some(Arc::clone(&active_epochs));
        ctx.epoch_key = Some(target_key.clone());
        let _entered = ctx.enter();

        let opening = super::ready_promotion(
            background,
            std::slice::from_ref(&target_tx),
            &target,
            &binding,
            2,
            64,
        )
        .expect("2-host DP8 -> TP8 ready_promotion succeeds");
        assert_eq!(opening.precopied.len(), 32);

        // 1. `kv_rw` scaled proportionally from 32 observed local owners to 64 cluster-wide
        //    requests + verified `DualExpandPolicy` headroom.
        assert_eq!(
            *rw_create_targets.lock().unwrap(),
            vec![Some(expected_rw_segs)],
            "kv_rw must scale proportionally from 32 local owners to 64 cluster active requests"
        );
        assert_eq!(*rw_demand_seen.lock().unwrap(), vec![expected_rw_segs]);

        // 2. Peer host received `TrimPredecessorIdleTail` for `GPU_PEER` shortfall.
        assert_eq!(peer_trim_calls.lock().unwrap().len(), 1);
        assert_eq!(
            peer_trim_calls.lock().unwrap()[0].get(&GPU_PEER),
            Some(&CHUNK_BYTES)
        );

        // 3. All 7 missing leading step-page chunks (`1..=7`, backing 64 slots) were pre-mapped.
        assert_eq!(*premap_chunks.lock().unwrap(), vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            *mapped_chunks.lock().unwrap(),
            BTreeSet::from([0, 1, 2, 3, 4, 5, 6, 7])
        );

        active_epochs.remove(&pred_key);
        drop(_entered);
        drop(active_epochs);
        drop(pred_tx);
        drop(target_tx);
        pred_sched.join().unwrap();
        target_sched.join().unwrap();
        drop(binding);
        remote.close();
        peer_thread.join().unwrap();
        drop(target);
        drop(server);
    });
}
