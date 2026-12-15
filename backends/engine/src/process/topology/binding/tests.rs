use super::*;
use crate::executor::messages::{
    FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
};
use crate::executor::peers::{Liveness, accept, register};
use crate::storage::pool::StepChunks;
use crate::storage::pool::info::{CacheSegment, DualLayout, SegmentReach};
use std::thread::JoinHandle;
use storage::StorageTag;

use testkit::LONG;

/// A peer's link, with the groups it holds ranks of, and the thread that plays the peer.
type Peer = ((Vec<GroupId>, Arc<Remote>), JoinHandle<Vec<DataOperation>>);

/// The link to a peer engine process whose ranks are of the groups `held` and whose binding
/// responds to each operation it is sent with the typed reply `response` gives; the peer's thread
/// returns the operations in the order they arrived, once the link closes.
fn peer(
    rank: u32,
    held: Vec<GroupId>,
    response: impl Fn(&DataOperation) -> OperatedReply + Send + 'static,
) -> Peer {
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let thread = std::thread::spawn(move || {
        let mut channel = register(&address, rank, 1, LONG).unwrap();
        let mut operated = Vec::new();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            match request {
                MainProcessRequest::Data { operation } => {
                    let reply = response(&operation);
                    operated.push(operation);
                    let response = MainProcessResponse::Operated { reply };
                    channel.deliver(&FromPeer { id, response }).unwrap();
                }
                MainProcessRequest::Close => return operated,
                other => panic!("the scheduler node sent {other:?}"),
            }
        }
    });

    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let liveness = Liveness::new(Arc::new(|| {}));
    let remote = Remote::spawn(accepted, channel, liveness).unwrap();
    ((held, remote), thread)
}

/// The scheduler node's binding, whose own ranks hold no device (a meta start's), over the
/// links of `peers`; and the operations each peer ran, once the links closed.
fn over(peers: Vec<Peer>, check: impl FnOnce(&WeightBinding)) -> Vec<Vec<DataOperation>> {
    let (remotes, threads): (Vec<_>, Vec<_>) = peers.into_iter().unzip();
    let links: Vec<Arc<Remote>> = remotes
        .iter()
        .map(|(_, remote)| Arc::clone(remote))
        .collect();
    let target = Target::of(
        &testkit::serving::launch().engine_config,
        std::collections::BTreeMap::new(),
    );
    let binding = WeightBinding::new(Vec::new(), target, remotes);

    check(&binding);
    drop(binding);
    for link in links {
        link.close();
    }
    threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect()
}

/// The segment table of a rank whose planes are made of three segments of 16 units, of which
/// it holds the first `held`.
fn table(held: u32) -> CacheTable {
    let segment = |ordinal| CacheSegment {
        epoch: 1,
        ordinal,
        units: 16,
    };
    CacheTable {
        segments: (0..3).map(segment).collect(),
        held,
        mapped: held,
    }
}

/// `Room::of` reflects exact quota reservations without any speculative headroom.
#[test]
fn a_device_s_room_reflects_exact_quota_reservations() {
    const GIB: u64 = 1 << 30;
    let reservation = |tag, bytes| storage::protocol::Reservation {
        tag,
        scope: None,
        epochs: Vec::new(),
        segment: None,
        bytes,
    };
    let quota = |reservations| storage::Quota {
        gpu: [0; 16],
        deployment: Some("model".into()),
        total: 2 * 70 * GIB,
        limit: Some(70 * GIB),
        reservations,
        host_link_bytes_per_second: None,
    };

    // 60 GiB of weights leaves 10 GiB when TransferContext is not held, and 9 GiB once held.
    let idle = quota(vec![reservation(StorageTag::Weights, 60 * GIB)]);
    assert_eq!(Room::of(&idle, 100 * GIB, 1).quota, 10 * GIB);
    let held = quota(vec![
        reservation(StorageTag::Weights, 60 * GIB),
        reservation(StorageTag::TransferContext, GIB),
    ]);
    assert_eq!(Room::of(&held, 100 * GIB, 1).quota, 9 * GIB);

    // The device's free bytes bound a load too, and a quota of no limit leaves those alone.
    assert!(!Room::of(&idle, 8 * GIB, 1).holds(9 * GIB, 0));
    let unlimited = storage::Quota {
        limit: None,
        ..idle
    };
    assert_eq!(Room::of(&unlimited, 8 * GIB, 1).quota, 8 * GIB);

    // When actual usage exceeds the quota limit, `holds` requires `given_back` to clear the
    // deficit on top of the requested room.
    let over_limit = quota(vec![
        reservation(StorageTag::Weights, 70 * GIB),
        reservation(StorageTag::TransferContext, GIB),
    ]);
    let over_room = Room::of(&over_limit, 100 * GIB, 1);
    assert_eq!(over_room.quota, 0);
    assert_eq!(over_room.quota_deficit, GIB);
    assert!(over_room.holds(0, 0));
    assert!(!over_room.holds(8 * GIB, 8 * GIB));
    assert!(over_room.holds(8 * GIB, 9 * GIB));
}

#[test]
fn the_segments_that_fit_are_the_fewest_any_rank_a_peer_s_included_has_room_for() {
    const PREFILL: GroupId = GroupId(0);
    const DECODE: GroupId = GroupId(1);
    let fitting = |reach: Option<SegmentReach>| {
        move |operation: &DataOperation| match operation {
            DataOperation::FittingSegments { .. } => OperatedReply::Reach(reach),
            other => panic!("the peer was sent {other:?}"),
        }
    };

    let operated = over(
        vec![
            // A peer of the prefill group whose ranks split no plane states none.
            peer(1, vec![PREFILL], fitting(None)),
            peer(
                2,
                vec![PREFILL, DECODE],
                fitting(Some(SegmentReach::of(2, 3))),
            ),
            // A peer of the decode group alone has no room, which binds no prefill rank.
            peer(3, vec![DECODE], fitting(Some(SegmentReach::of(1, 0)))),
        ],
        |binding| {
            assert_eq!(
                binding.fitting_segments(&[PREFILL], 0).unwrap(),
                Some(SegmentReach::of(2, 3))
            );
            // The decode ranks hold one and two segments, and one of them has room for no more.
            let decode = binding.fitting_segments(&[DECODE], 0).unwrap().unwrap();
            assert_eq!((decode.fewest, decode.most, decode.reach), (1, 2, 1));
        },
    );

    // Each link was asked about the groups it holds ranks of only.
    let asked: Vec<usize> = operated.iter().map(Vec::len).collect();
    assert_eq!(asked, [1, 2, 1]);
}

#[test]
fn segments_created_on_ranks_whose_tables_disagree_are_refused_and_given_back() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);
        // Two peers of a single arena that hold no segment create as many as asked; one of them
        // holds one more than asked once asked for one.
        let created = |behind: bool| {
            move |operation: &DataOperation| match operation {
                DataOperation::DualLayout { .. } => OperatedReply::DualLayout(None),
                DataOperation::SegmentTables { .. } => OperatedReply::Tables(vec![Some(table(0))]),
                DataOperation::CreateSegments { to: Some(to), .. } => {
                    let held = if behind && *to == 1 { 2 } else { *to };
                    OperatedReply::Tables(vec![Some(table(held))])
                }
                DataOperation::ReleaseSegments { .. } => OperatedReply::Devices(Vec::new()),
                other => panic!("the peer was sent {other:?}"),
            }
        };

        let operated = over(
            vec![
                peer(1, vec![GROUP], created(false)),
                peer(2, vec![GROUP], created(true)),
            ],
            |binding| {
                // Tables that agree are every rank's, in rank order.
                let tables = binding
                    .create_segments(background, &[GROUP], 0, Some(2))
                    .unwrap();
                assert_eq!(tables, [Some(table(2)), Some(table(2))]);

                // The head grants a segment only once every rank that maps the region holds it.
                let refused = binding
                    .create_segments(background, &[GROUP], 0, Some(1))
                    .unwrap_err();
                assert!(
                    refused.to_string().contains("different segment tables"),
                    "{refused}"
                );
            },
        );

        // Each peer gives back what the refused create made, down to the segments held before it.
        let given_back = DataOperation::ReleaseSegments {
            groups: vec![GROUP],
            region: 0,
            from: 0,
            bounded_mapped: Some(0),
        };
        for peer in &operated {
            assert_eq!(peer.last(), Some(&given_back), "{peer:?}");
        }
    });
}

/// A peer rank's arena of three segments: it holds the first `held` and has room for those
/// before `room` (never fewer than it holds), and creates or gives back segments as asked.
fn arena(held: u32, room: u32) -> impl Fn(&DataOperation) -> OperatedReply + Send + 'static {
    let held = Mutex::new(held);
    move |operation: &DataOperation| {
        let mut held = held.lock().unwrap();
        match operation {
            DataOperation::DualLayout { .. } => OperatedReply::DualLayout(None),
            DataOperation::SegmentTables { .. } => OperatedReply::Tables(vec![Some(table(*held))]),
            DataOperation::FittingSegments { .. } => {
                OperatedReply::Reach(Some(SegmentReach::of(*held, room.saturating_sub(*held))))
            }
            DataOperation::ReleaseSegments { from, .. } => {
                *held = (*held).min(*from);
                OperatedReply::Devices(Vec::new())
            }
            DataOperation::CreateSegments { to, .. } => {
                *held = (*held).max(to.unwrap_or(3).min(room));
                OperatedReply::Tables(vec![Some(table(*held))])
            }
            other => panic!("the peer was sent {other:?}"),
        }
    }
}

/// Ranks found holding different segments hold the same ones again after the next grow: those
/// behind create up to
/// the segment the others reached, and when one of them has no room for it, the ranks ahead give
/// back what it cannot hold. Their tables then agree, so the head grants again.
#[test]
fn ranks_that_hold_different_segments_hold_the_same_after_a_grow() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);

        // One rank is one segment behind; both have room for every segment. A round of one
        // segment past the most any rank holds brings both to all three.
        over(
            vec![
                peer(1, vec![GROUP], arena(1, 3)),
                peer(2, vec![GROUP], arena(2, 3)),
            ],
            |binding| {
                let tables = binding
                    .grow_segments(background, &[GROUP], 0, Some(1))
                    .unwrap();
                assert_eq!(tables, Some(vec![Some(table(3)), Some(table(3))]));

                // Ranks that hold every segment they have room for create none.
                assert_eq!(
                    binding
                        .grow_segments(background, &[GROUP], 0, Some(1))
                        .unwrap(),
                    None
                );
            },
        );

        // The rank behind has no room for the segment the other holds past it: the rank ahead
        // gives it back.
        over(
            vec![
                peer(1, vec![GROUP], arena(1, 1)),
                peer(2, vec![GROUP], arena(2, 3)),
            ],
            |binding| {
                let tables = binding
                    .grow_segments(background, &[GROUP], 0, None)
                    .unwrap();
                assert_eq!(tables, Some(vec![Some(table(1)), Some(table(1))]));
            },
        );
    });
}

#[test]
fn a_sleep_releases_every_peer_s_segments() {
    platform::background::run(platform::Admission::Immediate, |background| {
        // A peer's ranks suspend their graph pools and give every segment back.
        let sleeping = |operation: &DataOperation| match operation {
            DataOperation::Sleep => OperatedReply::Tables(vec![Some(table(0))]),
            other => panic!("the peer was sent {other:?}"),
        };

        let operated = over(
            vec![
                peer(1, vec![GroupId(0)], sleeping),
                peer(2, vec![GroupId(1)], sleeping),
            ],
            |binding| {
                let tables = binding.sleep(background).unwrap();
                assert_eq!(tables, [Some(table(0)), Some(table(0))]);
            },
        );
        assert_eq!(operated, [[DataOperation::Sleep], [DataOperation::Sleep]]);
    });
}

#[test]
fn a_load_fits_both_the_quota_and_the_device() {
    let room = Room {
        quota: 100,
        quota_deficit: 0,
        free: 60,
        elsewhere: 0,
    };
    assert!(room.holds(60, 0));
    assert!(!room.holds(61, 0));
    // The graph storage gives back device storage and quota alike.
    assert!(room.holds(100, 40));
    assert!(!room.holds(101, 40));
}

#[test]
fn one_set_of_weights_has_one_identity_whatever_loads_it() {
    let first = identity_of(["a", "b"]);
    assert_eq!(first, identity_of(["a", "b"]));
    assert_ne!(first, identity_of(["a", "c"]));
}

/// A peer's opening of admission, which holds no session head, restores and reserves nothing:
/// the scheduler node's opening restores and reserves every peer's ranks over their links, and a
/// target's settle reserves every peer's warm process the same way.
#[test]
fn an_opening_without_the_session_head_restores_and_reserves_nothing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);
        let operated = over(
            vec![peer(1, vec![GROUP], |operation| match operation {
                DataOperation::RestoreGraphs | DataOperation::ReserveServing => OperatedReply::Unit,
                other => panic!("the peer was sent {other:?}"),
            })],
            |binding| {
                crate::process::updates::epoch::promote(background, &[], None, binding, false)
                    .unwrap();
            },
        );
        assert_eq!(operated, [Vec::<DataOperation>::new()]);
    });
}

#[test]
fn ledger_unaccounted_step_ignores_overcounting_narrowing_and_catches_real_leaks() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    // Co-resident double-count: ledger exceeds driver usage by 8.87 GiB -> 0 unaccounted.
    let (diff0, unacc0, grown0) = ledger_unaccounted_step(164 * GIB, 173 * GIB, None);
    assert_eq!(diff0, -(9 * GIB as i64));
    assert_eq!(unacc0, 0);
    assert_eq!(grown0, None);

    // Predecessor exits and removes 6.62 GiB of its own reservation, leaving ledger still 2.25 GiB
    // above driver usage: narrowing a negative over-count must report 0 unaccounted growth.
    let (diff1, unacc1, grown1) = ledger_unaccounted_step(164 * GIB, 166 * GIB, Some(unacc0));
    assert_eq!(diff1, -(2 * GIB as i64));
    assert_eq!(unacc1, 0);
    assert_eq!(grown1, Some(0));

    // After solo process settlement establishes the fixed +28 MiB driver baseline:
    let (diff_solo, unacc_solo, _) = ledger_unaccounted_step(164 * GIB + 28 * MIB, 164 * GIB, None);
    assert_eq!(diff_solo, 28 * MIB as i64);
    assert_eq!(unacc_solo, 28 * MIB as i64);

    // Zero-leak update stays at 0 growth.
    let (_, unacc_same, grown_same) =
        ledger_unaccounted_step(164 * GIB + 28 * MIB, 164 * GIB, Some(unacc_solo));
    assert_eq!(unacc_same, 28 * MIB as i64);
    assert_eq!(grown_same, Some(0));

    // Real +100 MiB leak above the ledger is still caught with exact byte delta.
    let (_, unacc_leak, grown_leak) =
        ledger_unaccounted_step(164 * GIB + 128 * MIB, 164 * GIB, Some(unacc_same));
    assert_eq!(unacc_leak, 128 * MIB as i64);
    assert_eq!(grown_leak, Some(100 * MIB as i64));
}

#[test]
fn settle_process_all_propagates_to_remote_peers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let settling = |operation: &DataOperation| match operation {
            DataOperation::SettleProcess => OperatedReply::Unit,
            other => panic!("unexpected peer operation: {other:?}"),
        };
        let operated = over(
            vec![
                peer(1, vec![GroupId(0)], settling),
                peer(2, vec![GroupId(1)], settling),
            ],
            |binding| {
                binding.settle_process_all(background).unwrap();
            },
        );
        assert_eq!(
            operated,
            [
                [DataOperation::SettleProcess],
                [DataOperation::SettleProcess]
            ]
        );
    });
}

#[test]
fn mesh_agree_on_enforces_cross_host_equality() {
    assert_eq!(
        mesh::agree_on("test", Some((1, 2)), vec![None, Some((1, 2))]).unwrap(),
        Some((1, 2))
    );
    assert_eq!(
        mesh::agree_on("test", None, vec![Some(7_u32), Some(7)]).unwrap(),
        Some(7)
    );
    assert!(mesh::agree_on("test", Some(7_u32), vec![Some(8)]).is_err());
}

/// `collect_segment_facts` must release every per-rank cache mutex BEFORE invoking blocking room
/// queries (`client.usage` / `cuMemGetInfo_v2`), run concurrently across threads without any
/// per-rank lock convoy, and coalesce duplicate room queries for ranks sharing the same `DeviceId`.
#[test]
fn segment_facts_drops_cache_lock_before_room_query_coalesces_devices_and_runs_concurrently() {
    use std::sync::atomic::AtomicUsize;

    struct FakeRank {
        device: DeviceId,
        gpu: [u8; 16],
        cache: Mutex<Option<(CacheTable, u64)>>,
    }

    let ranks = vec![
        FakeRank {
            device: DeviceId(0),
            gpu: [1; 16],
            cache: Mutex::new(Some((table(2), 1024))),
        },
        FakeRank {
            device: DeviceId(0),
            gpu: [1; 16],
            cache: Mutex::new(Some((table(3), 2048))),
        },
        FakeRank {
            device: DeviceId(1),
            gpu: [2; 16],
            cache: Mutex::new(Some((table(1), 4096))),
        },
        FakeRank {
            device: DeviceId(2),
            gpu: [3; 16],
            cache: Mutex::new(None),
        },
    ];

    let rendezvous = (Mutex::new(0usize), Condvar::new());
    let device0_queries = AtomicUsize::new(0);
    let device1_queries = AtomicUsize::new(0);
    let room_for = |device: DeviceId| Room {
        quota: (device.0 as u64 + 1) * 100,
        quota_deficit: 0,
        free: (device.0 as u64 + 1) * 200,
        elsewhere: 0,
    };

    // First verify on a single thread (zero cross-thread lock noise) that every cache mutex is
    // strictly dropped BEFORE `query_room` executes.
    let single = segments::collect_segment_facts(
        &ranks,
        |rank| rank.device,
        |rank| rank.cache.lock().unwrap().clone(),
        |rank| {
            assert!(
                rank.cache.try_lock().is_ok(),
                "cache mutex remained locked during blocking room query"
            );
            Ok((rank.gpu, room_for(rank.device)))
        },
    )
    .unwrap();

    let run_sweep = || {
        segments::collect_segment_facts(
            &ranks,
            |rank| rank.device,
            |rank| rank.cache.lock().unwrap().clone(),
            |rank| {
                if rank.device == DeviceId(0) {
                    device0_queries.fetch_add(1, Ordering::Relaxed);
                    // Wait until BOTH threads enter `query_room` simultaneously on DeviceId(0),
                    // proving zero per-rank lock serializes concurrent room queries.
                    let (lock, cvar) = &rendezvous;
                    let mut entered = lock.lock().unwrap();
                    *entered += 1;
                    cvar.notify_all();
                    // Reaching two entries also shows that neither sweep holds a cache mutex
                    // across `query_room`: the second sweep must lock `ranks[0]`'s cache in
                    // `snapshot_table` while the first waits here. The wait ends on that event;
                    // `LONG` bounds it only when a defect serializes the sweeps.
                    let (guard, timeout) = cvar
                        .wait_timeout_while(entered, testkit::LONG, |count| *count < 2)
                        .unwrap();
                    assert!(
                        !timeout.timed_out() && *guard >= 2,
                        "concurrent segment_facts calls serialized behind a per-rank lock"
                    );
                } else if rank.device == DeviceId(1) {
                    device1_queries.fetch_add(1, Ordering::Relaxed);
                }
                Ok((rank.gpu, room_for(rank.device)))
            },
        )
        .unwrap()
    };

    let (first, second) = std::thread::scope(|scope| {
        let t1 = scope.spawn(run_sweep);
        let t2 = scope.spawn(run_sweep);
        (t1.join().unwrap(), t2.join().unwrap())
    });

    // Two concurrent threads each queried DeviceId(0) ONCE (coalesced across its two ranks) and
    // DeviceId(1) ONCE, and skipped DeviceId(2) which had no split segment table.
    assert_eq!(device0_queries.load(Ordering::Relaxed), 2);
    assert_eq!(device1_queries.load(Ordering::Relaxed), 2);

    let expected = vec![
        ([1; 16], room_for(DeviceId(0)), table(2), 1024),
        ([1; 16], room_for(DeviceId(0)), table(3), 2048),
        ([2; 16], room_for(DeviceId(1)), table(1), 4096),
    ];
    assert_eq!(single, expected);
    assert_eq!(first, expected);
    assert_eq!(second, expected);
}

/// `run_two_phase_dual_vmm` drops `cache`'s mutex before invoking blocking VMM work so concurrent
/// foreground `page_work` acquires the cache mutex immediately with zero contention, and invokes
/// `on_error` rollback cleanly if the out-of-lock VMM call fails.
#[test]
fn dual_vmm_two_phase_helper_releases_cache_lock_during_vmm_work() {
    use std::sync::{Arc, Barrier, Mutex};

    struct FakeCache {
        in_flight: bool,
        committed: u32,
        rolled_back: u32,
    }

    let cache = Arc::new(Mutex::new(FakeCache {
        in_flight: false,
        committed: 0,
        rolled_back: 0,
    }));
    let entered_vmm = Arc::new(Barrier::new(2));
    let foreground_done = Arc::new(Barrier::new(2));

    let result = std::thread::scope(|scope| {
        let fg_cache = Arc::clone(&cache);
        let fg_entered = Arc::clone(&entered_vmm);
        let fg_done = Arc::clone(&foreground_done);
        let fg = scope.spawn(move || {
            fg_entered.wait();
            // Foreground `page_work` must acquire `cache` immediately while `run_vmm` is blocked.
            let guard = fg_cache.lock().unwrap();
            assert!(
                guard.in_flight,
                "prepare phase must have completed before VMM phase started"
            );
            assert_eq!(
                guard.committed, 0,
                "commit must not run until VMM phase completes"
            );
            drop(guard);
            fg_done.wait();
        });

        let out = segments::run_two_phase_dual_vmm(
            &cache,
            |guard| {
                guard.in_flight = true;
                Ok(Some(7u32))
            },
            |&token| {
                assert_eq!(token, 7);
                assert!(
                    cache.try_lock().is_ok(),
                    "cache mutex must NOT be held during VMM driver call"
                );
                entered_vmm.wait();
                foreground_done.wait();
                Ok(())
            },
            |guard, token| {
                guard.in_flight = false;
                guard.committed += token;
                Ok(guard.committed)
            },
            |guard, _error| {
                guard.in_flight = false;
                guard.rolled_back += 1;
            },
        )
        .unwrap();
        fg.join().unwrap();
        out
    });

    assert_eq!(result, Some(7));
    {
        let guard = cache.lock().unwrap();
        assert!(!guard.in_flight);
        assert_eq!(guard.committed, 7);
        assert_eq!(guard.rolled_back, 0);
    }

    // Simulated VMM driver failure invokes `on_error` under lock and leaves `committed` unchanged.
    let failed = segments::run_two_phase_dual_vmm(
        &cache,
        |guard| {
            guard.in_flight = true;
            Ok(Some(9u32))
        },
        |_token| {
            assert!(cache.try_lock().is_ok());
            Err(Error::Invariant("simulated VMM failure".into()))
        },
        |guard, token| {
            guard.committed += token;
            Ok(guard.committed)
        },
        |guard, error| {
            if !error.is_partial_unmap() {
                guard.in_flight = false;
                guard.rolled_back += 1;
            }
        },
    );
    assert!(failed.is_err());
    {
        let guard = cache.lock().unwrap();
        assert!(!guard.in_flight);
        assert_eq!(guard.committed, 7);
        assert_eq!(guard.rolled_back, 1);
    }

    // Partial unmap divergence must NOT trigger rollback in `on_error` (retaining shrunk extent
    // and pending retire state until engine failure).
    let partial = segments::run_two_phase_dual_vmm(
        &cache,
        |guard| {
            guard.in_flight = true;
            Ok(Some(11u32))
        },
        |_token| {
            Err(Error::Cuda(platform::Error::PartialUnmap {
                detached: 1,
                partial: 1,
                cause: Box::new(platform::Error::Driver {
                    call: "cuMemUnmap",
                    code: 1,
                    name: "CUDA_ERROR_INVALID_VALUE",
                    message: "injected cuMemUnmap failure",
                }),
            }))
        },
        |guard, token| {
            guard.committed += token;
            Ok(guard.committed)
        },
        |guard, error| {
            if !error.is_partial_unmap() {
                guard.in_flight = false;
                guard.rolled_back += 1;
            }
        },
    );
    let partial_err = partial.expect_err("partial unmap must surface error");
    assert!(partial_err.is_partial_unmap());
    let guard = cache.lock().unwrap();
    assert!(
        guard.in_flight,
        "partial unmap must leave pending retire active instead of rolling back"
    );
    assert_eq!(guard.committed, 7);
    assert_eq!(guard.rolled_back, 1);
}

/// `fitting_step_chunks` picks the lowest unmapped step-page chunks, wherever the mapped ones
/// lie, that fit together in live `quota` and `free` memory (also while another epoch coexists
/// with `room.elsewhere > 0`), and stops cleanly when quota or free room is exhausted.
#[test]
fn fitting_step_chunks_picks_the_lowest_unmapped_chunks_that_fit_with_or_without_coexistence() {
    let chunk = 1_545_601_024_u64;
    let lengths = vec![chunk; 16];
    let unmapped_from = |first: usize| (first..lengths.len()).collect::<Vec<_>>();

    // Coexisting (`elsewhere > 0`): still maps the chunks fitting in live `quota` and `free`,
    // never dipping into `elsewhere`, because worker hot paths never map step pages on demand.
    let coexisting_tight = Room {
        quota: 2 * chunk + chunk / 2,
        quota_deficit: 0,
        free: 20 * chunk,
        elsewhere: 20 * chunk,
    };
    assert_eq!(
        segments::fitting_step_chunks(&unmapped_from(1), &lengths, coexisting_tight),
        (vec![1, 2], 2 * chunk)
    );
    assert_eq!(
        segments::fitting_step_chunks(&unmapped_from(0), &lengths, coexisting_tight),
        (vec![0, 1], 2 * chunk)
    );
    // The unmapped chunks need not be a trailing run: those an epoch gave back between mapped
    // ones are picked lowest first.
    assert_eq!(
        segments::fitting_step_chunks(&[1, 4, 6], &lengths, coexisting_tight),
        (vec![1, 4], 2 * chunk)
    );

    let coexisting_exhausted = Room {
        quota: chunk / 2,
        quota_deficit: 0,
        free: 20 * chunk,
        elsewhere: 20 * chunk,
    };
    assert_eq!(
        segments::fitting_step_chunks(&unmapped_from(0), &lengths, coexisting_exhausted),
        (Vec::new(), 0)
    );

    // Solo (`elsewhere == 0`): maps every unmapped chunk fitting in `room`, honoring `quota`,
    // `quota_deficit`, and `free`.
    let solo_partial = Room {
        quota: 3 * chunk + chunk / 2,
        quota_deficit: 0,
        free: 20 * chunk,
        elsewhere: 0,
    };
    assert_eq!(
        segments::fitting_step_chunks(&unmapped_from(1), &lengths, solo_partial),
        (vec![1, 2, 3], 3 * chunk)
    );

    let solo_deficit = Room {
        quota: 0,
        quota_deficit: chunk,
        free: 20 * chunk,
        elsewhere: 0,
    };
    assert_eq!(
        segments::fitting_step_chunks(&unmapped_from(1), &lengths, solo_deficit),
        (Vec::new(), 0)
    );

    let solo_full = Room {
        quota: 20 * chunk,
        quota_deficit: 0,
        free: 20 * chunk,
        elsewhere: 0,
    };
    assert_eq!(
        segments::fitting_step_chunks(&unmapped_from(1), &lengths, solo_full),
        (unmapped_from(1), 15 * chunk)
    );
}

/// Mapping step-page chunks asks exactly the peers holding ranks of the groups named, each to map
/// those chunks, and succeeds once every one of them did.
#[test]
fn map_step_chunks_asks_the_peers_of_the_groups_to_map_those_chunks() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mapped = |operation: &DataOperation| {
            assert!(matches!(operation, DataOperation::MapStepChunks { .. }));
            OperatedReply::Unit
        };
        let operated = over(
            vec![
                peer(1, vec![GroupId(0)], mapped),
                peer(3, vec![GroupId(1)], mapped),
                peer(5, vec![GroupId(1)], mapped),
            ],
            |binding| {
                binding
                    .map_step_chunks(background, &[GroupId(1)], &[3, 6])
                    .unwrap();
            },
        );
        let asked = DataOperation::MapStepChunks {
            groups: vec![GroupId(1)],
            chunks: vec![3, 6],
        };
        assert_eq!(operated, [vec![], vec![asked.clone()], vec![asked]]);
    });
}

/// Releasing step-page chunks asks exactly the peers holding ranks of the groups named, and
/// answers with the devices each of them freed memory on and the most bytes freed on one device.
#[test]
fn release_step_chunks_asks_the_peers_of_the_groups_and_joins_freed_devices() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let released_reply = |devices: Vec<u32>, bytes: u64| {
            move |operation: &DataOperation| {
                assert!(matches!(operation, DataOperation::ReleaseStepChunks { .. }));
                OperatedReply::StepReleased {
                    devices: devices.clone(),
                    bytes,
                }
            }
        };
        let mut out = None;
        let operated = over(
            vec![
                peer(1, vec![GroupId(0)], released_reply(vec![0, 1], 3 << 20)),
                peer(3, vec![GroupId(1)], released_reply(vec![2, 3], 5 << 20)),
                peer(5, vec![GroupId(0)], released_reply(vec![4], 4 << 20)),
            ],
            |binding| {
                out = Some(
                    binding
                        .release_step_chunks(background, &[GroupId(0)], &[2, 5])
                        .unwrap(),
                );
            },
        );
        let asked = DataOperation::ReleaseStepChunks {
            groups: vec![GroupId(0)],
            chunks: vec![2, 5],
        };
        assert_eq!(operated, [vec![asked.clone()], vec![], vec![asked]]);
        let (released, bytes) = out.unwrap();
        assert_eq!(released, vec![(Some(1), vec![0, 1]), (Some(5), vec![4])]);
        assert_eq!(bytes, 4 << 20);
    });
}

/// `release_free_slabs_on_runtime` returns parked free physical slabs in `SlabPool` back to the
/// driver up to `target_bytes` (or all free slabs for `u64::MAX`), deduplicates repeated device
/// ordinals, and never revokes slabs held by live epoch `SlabLease`s.
#[test]
fn release_free_slabs_on_runtime_reclaims_parked_slabs_and_preserves_live_leases() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use platform::runtime::{DeviceKind, DeviceRuntime, EpochId, MockRuntime, RuntimeConfig};

        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        let mib = 1usize << 20;
        let slab = 64 * mib;
        let slab_u64 = slab as u64;
        let rt = MockRuntime::open_with_capacity(
            background,
            DeviceKind::Cpu,
            &RuntimeConfig {
                devices: vec![dev0, dev1],
                slab_bytes: Some(slab),
                preallocate_bytes: vec![(dev0, 4 * slab), (dev1, 2 * slab)],
            },
            64 << 30,
            2 * mib,
        )
        .expect("open MockRuntime");

        let pool = rt.slab_pool();
        // Hold 1 live slab on dev0; 3 slabs (192 MiB) stay parked free on dev0, 2 (128 MiB) on
        // dev1.
        let live_lease = pool
            .acquire_slabs(background, EpochId(1), dev0, 1)
            .expect("acquire live slab");
        assert_eq!(pool.stats(dev0).free_bytes, 3 * slab_u64);
        assert_eq!(pool.stats(dev1).free_bytes, 2 * slab_u64);

        // Bounded release of 100 MiB on duplicated `[dev0, dev0]` releases 2 slabs (128 MiB) once,
        // leaving 1 free slab + 1 active lease on dev0 and touching nothing on dev1.
        let bounded =
            segments::release_free_slabs_on_runtime(&rt, &[dev0, dev0], 100 * (mib as u64));
        assert_eq!(bounded, 2 * slab_u64);
        assert_eq!(pool.stats(dev0).free_bytes, slab_u64);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), slab_u64);
        assert_eq!(pool.stats(dev1).free_bytes, 2 * slab_u64);

        // Unbounded release (`u64::MAX`) drains all remaining parked slabs across both devices
        // while preserving the live lease.
        let all = segments::release_free_slabs_on_runtime(&rt, &[dev0, dev1], u64::MAX);
        assert_eq!(all, 3 * slab_u64);
        assert_eq!(pool.stats(dev0).free_bytes, 0);
        assert_eq!(pool.stats(dev1).free_bytes, 0);
        assert_eq!(pool.epoch_bytes(EpochId(1), dev0), slab_u64);

        // Zero target releases nothing.
        drop(live_lease);
        assert_eq!(pool.stats(dev0).free_bytes, slab_u64);
        assert_eq!(segments::release_free_slabs_on_runtime(&rt, &[dev0], 0), 0);
        assert_eq!(pool.stats(dev0).free_bytes, slab_u64);
    });
}

/// The step-page chunks of a group are those every rank of it maps, wherever the ranks lie: a
/// group spread over several peers maps the chunks all of them map, a group whose ranks all lie
/// on one peer maps that peer's chunks (none at all, which bounds its new owners to no row), and
/// a group whose ranks keep no step pages backs every slot.
#[test]
fn step_chunks_are_those_every_rank_of_the_groups_maps() {
    let stating = |chunks: StepChunks| {
        move |operation: &DataOperation| {
            assert!(matches!(operation, DataOperation::StepChunks { .. }));
            OperatedReply::StepChunks(chunks.clone())
        }
    };
    let chunked = |mapped: &[u32]| StepChunks {
        slots_per_chunk: 8,
        total: 8,
        mapped: mapped.iter().copied().collect(),
    };

    let mut spread = None;
    let mut remote_only = None;
    let operated = over(
        vec![
            peer(1, vec![GroupId(0)], stating(chunked(&[0, 1, 2, 5]))),
            peer(4, vec![GroupId(0)], stating(chunked(&[0, 1, 3, 5]))),
            peer(8, vec![GroupId(1)], stating(chunked(&[]))),
        ],
        |binding| {
            spread = Some(binding.step_chunks(&[GroupId(0)]).unwrap());
            remote_only = Some(binding.step_chunks(&[GroupId(1)]).unwrap());
        },
    );
    assert_eq!(spread, Some(chunked(&[0, 1, 5])));
    assert_eq!(spread.map(|chunks| chunks.leading_slots()), Some(16));
    assert_eq!(remote_only, Some(chunked(&[])));
    assert_eq!(remote_only.map(|chunks| chunks.leading_slots()), Some(0));
    assert_eq!(
        operated,
        [
            vec![DataOperation::StepChunks {
                groups: vec![GroupId(0)],
            }],
            vec![DataOperation::StepChunks {
                groups: vec![GroupId(0)],
            }],
            vec![DataOperation::StepChunks {
                groups: vec![GroupId(1)],
            }],
        ]
    );

    let mut unchunked = None;
    let _ = over(
        vec![
            peer(1, vec![GroupId(0)], stating(StepChunks::unchunked())),
            peer(2, vec![GroupId(0)], stating(StepChunks::unchunked())),
        ],
        |binding| unchunked = Some(binding.step_chunks(&[GroupId(0)]).unwrap()),
    );
    assert_eq!(unchunked, Some(StepChunks::unchunked()));
    assert_eq!(
        unchunked.map(|chunks| chunks.leading_slots()),
        Some(u32::MAX)
    );
}

/// Regression for `#2211` P0-2 and P0-3a:
/// 1. Concurrent multi-rank dual-pool operations executed through `run_serialized_rank_ops`
///    acquire all `vmm_gate`s in ascending rank order before spawning, so two non-commutative
///    operations ALWAYS observe the exact same order across every rank (zero cross-rank `DualPool`
///    divergence) while preserving per-rank parallelism within each operation.
/// 2. When rank 0 fails with a non-fatal error and rank 1 fails with `PartialUnmap` (or
///    vice-versa), the fatal partial-unmap error always wins.
#[test]
fn run_serialized_rank_ops_serializes_concurrent_multi_rank_ops_and_preserves_partial_unmap() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::Barrier;

        let gate0 = Arc::new(Mutex::new(()));
        let gate1 = Arc::new(Mutex::new(()));

        // 1. Intra-operation parallelism: both ranks execute concurrently inside one call (verified
        //    via a 2-party `Barrier` that would deadlock under sequential execution).
        let intra = Arc::new(Barrier::new(2));
        let parallel_res = segments::run_serialized_rank_ops(
            background,
            vec![(0usize, Arc::clone(&gate0)), (1usize, Arc::clone(&gate1))],
            |(_, gate)| Arc::clone(gate),
            |_, (rank, _)| {
                intra.wait();
                Ok(rank)
            },
        )
        .expect("single multi-rank op runs ranks concurrently");
        assert_eq!(parallel_res, vec![0, 1]);

        // 2. Cross-operation atomicity: 64 rounds of two concurrent non-commutative ops (`'A'` and
        //    `'B'`) racing across 2 ranks MUST apply in the identical order on both ranks every
        //    time.
        for round in 0..64 {
            let log0 = Arc::new(Mutex::new(Vec::<char>::new()));
            let log1 = Arc::new(Mutex::new(Vec::<char>::new()));
            let start = Arc::new(Barrier::new(2));

            let g0_a = Arc::clone(&gate0);
            let g1_a = Arc::clone(&gate1);
            let l0_a = Arc::clone(&log0);
            let l1_a = Arc::clone(&log1);
            let s_a = Arc::clone(&start);
            let t_a = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    s_a.wait();
                    segments::run_serialized_rank_ops(
                        background,
                        vec![(0usize, g0_a, l0_a), (1usize, g1_a, l1_a)],
                        |(_, gate, _)| Arc::clone(gate),
                        |_, (_, _, log)| {
                            log.lock().unwrap().push('A');
                            Ok(())
                        },
                    )
                    .unwrap();
                },
            )
            .expect("the operating system starts a thread");

            let g0_b = Arc::clone(&gate0);
            let g1_b = Arc::clone(&gate1);
            let l0_b = Arc::clone(&log0);
            let l1_b = Arc::clone(&log1);
            let s_b = Arc::clone(&start);
            let t_b = platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| {
                    s_b.wait();
                    segments::run_serialized_rank_ops(
                        background,
                        vec![(0usize, g0_b, l0_b), (1usize, g1_b, l1_b)],
                        |(_, gate, _)| Arc::clone(gate),
                        |_, (_, _, log)| {
                            log.lock().unwrap().push('B');
                            Ok(())
                        },
                    )
                    .unwrap();
                },
            )
            .expect("the operating system starts a thread");

            t_a.join().unwrap();
            t_b.join().unwrap();

            let seq0 = log0.lock().unwrap().clone();
            let seq1 = log1.lock().unwrap().clone();
            assert_eq!(seq0.len(), 2);
            assert_eq!(
                seq0, seq1,
                "round {round}: concurrent dual-pool ops diverged across ranks ({seq0:?} vs {seq1:?})"
            );
        }

        // 3. Fatal PartialUnmap overrides an earlier non-fatal error regardless of rank order.
        let partial_err = || {
            Error::Cuda(platform::Error::PartialUnmap {
                detached: 1,
                partial: 1,
                cause: Box::new(platform::Error::Driver {
                    call: "cuMemUnmap",
                    code: 1,
                    name: "CUDA_ERROR_INVALID_VALUE",
                    message: "injected partial unmap",
                }),
            })
        };
        let rank1_fatal = segments::run_serialized_rank_ops(
            background,
            vec![(0usize, Arc::clone(&gate0)), (1usize, Arc::clone(&gate1))],
            |(_, gate)| Arc::clone(gate),
            |_, (rank, _)| -> Result<()> {
                if rank == 0 {
                    Err(Error::Invalid("rank 0 non-fatal timeout".into()))
                } else {
                    Err(partial_err())
                }
            },
        )
        .expect_err("must fail with rank 1 fatal error");
        assert!(
            rank1_fatal.is_partial_unmap(),
            "rank 0 non-fatal error must not mask rank 1 PartialUnmap: {rank1_fatal}"
        );
    });
}

/// Regression for `#2211` P0-3a & P0-3c:
/// - `mesh::both` and `mesh::collect_replies` preserve a fatal peer/local `PartialUnmap` /
///   `Error::Fatal` over any earlier non-fatal error.
/// - `crate::error::merge_error` and `crate::error::rollback_error` never downgrade a fatal
///   partial-unmap fault to `Error::Invariant` or a non-fatal error.
#[test]
fn cross_host_and_rollback_errors_preserve_fatal_partial_unmap_over_non_fatal() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::executor::messages::MainProcessResponseError;

        let partial = || {
            Error::Cuda(platform::Error::PartialUnmap {
                detached: 1,
                partial: 0,
                cause: Box::new(platform::Error::Driver {
                    call: "cuMemUnmap",
                    code: 1,
                    name: "CUDA_ERROR_INVALID_VALUE",
                    message: "injected cuMemUnmap failure",
                }),
            })
        };

        // 1. `mesh::both`: non-fatal local + fatal peer => fatal wins; fatal local + non-fatal peer
        //    => fatal wins.
        let err = mesh::both::<(), ()>(
            Err(Error::Invalid("local timeout".into())),
            Err(Error::Fatal("peer partial unmap".into())),
        )
        .unwrap_err();
        assert!(err.is_partial_unmap(), "both() masked peer Fatal: {err}");

        let err = mesh::both::<(), ()>(Err(partial()), Err(Error::Invalid("peer timeout".into())))
            .unwrap_err();
        assert!(
            err.is_partial_unmap(),
            "both() masked local PartialUnmap: {err}"
        );

        // 2. `crate::error::rollback_error` preserves `Error::Fatal` when primary or undo is fatal.
        let fatal_rb = crate::error::rollback_error(true, "rollback also failed".into());
        assert!(fatal_rb.is_partial_unmap());
        let nonfatal_rb = crate::error::rollback_error(false, "non-fatal rollback".into());
        assert!(!nonfatal_rb.is_partial_unmap());

        // 3. `mesh::collect_replies` over real TCP peer links: Peer 1 returns a non-fatal error
        //    while Peer 2 returns `MainProcessResponseError::fatal(...)` -> fatal MUST win.
        let spawn_err_peer = |rank: u32, resp_err: MainProcessResponseError| -> Peer {
            let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.endpoint().to_string();
            let thread = std::thread::spawn(move || {
                let mut channel = register(&address, rank, 1, LONG).unwrap();
                let mut operated = Vec::new();
                loop {
                    let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                        continue;
                    };
                    match request {
                        MainProcessRequest::Data { operation } => {
                            operated.push(operation);
                            channel
                                .deliver(&FromPeer {
                                    id,
                                    response: MainProcessResponse::failed_error(
                                        resp_err.clone(),
                                        &[],
                                        0,
                                    ),
                                })
                                .unwrap();
                        }
                        MainProcessRequest::Close => return operated,
                        other => panic!("unexpected peer request: {other:?}"),
                    }
                }
            });
            let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
            let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();
            ((vec![GroupId(0)], remote), thread)
        };

        let _ = over(
            vec![
                spawn_err_peer(
                    1,
                    MainProcessResponseError::non_fatal("peer 1 non-fatal quota refusal"),
                ),
                spawn_err_peer(
                    2,
                    MainProcessResponseError::fatal("peer 2 partial VMM unmap divergence"),
                ),
            ],
            |binding| {
                let err = binding
                    .release_step_chunks(background, &[GroupId(0)], &[0])
                    .expect_err("peer 2 fatal error must surface");
                assert!(
                    err.is_partial_unmap(),
                    "peer 1 non-fatal error must not mask peer 2 fatal PartialUnmap: {err}"
                );
            },
        );
    });
}

/// A peer link that can return either `Operated` or `Error` responses per operation.
fn peer_fallible(
    rank: u32,
    held: Vec<GroupId>,
    response: impl Fn(&DataOperation) -> std::result::Result<OperatedReply, String> + Send + 'static,
) -> Peer {
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let thread = std::thread::spawn(move || {
        let mut channel = register(&address, rank, 1, LONG).unwrap();
        let mut operated = Vec::new();
        loop {
            let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                continue;
            };
            match request {
                MainProcessRequest::Data { operation } => {
                    let reply = response(&operation);
                    operated.push(operation);
                    let response = match reply {
                        Ok(reply) => MainProcessResponse::Operated { reply },
                        Err(message) => MainProcessResponse::Error {
                            error: crate::executor::messages::MainProcessResponseError::non_fatal(
                                message,
                            ),
                            requests: Vec::new(),
                            ended: 0,
                        },
                    };
                    channel.deliver(&FromPeer { id, response }).unwrap();
                }
                MainProcessRequest::Close => return operated,
                other => panic!("the scheduler node sent {other:?}"),
            }
        }
    });

    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let liveness = Liveness::new(Arc::new(|| {}));
    let remote = Remote::spawn(accepted, channel, liveness).unwrap();
    ((held, remote), thread)
}

#[test]
fn suspend_and_restore_graphs_roll_back_succeeded_peers_and_preserve_flag_on_split_failure() {
    // 1. `suspend_graphs`: Peer 1 succeeds, Peer 2 fails -> Peer 1 must automatically receive
    //    `RestoreGraphs`, and local `graphs.suspended` must remain `false`.
    let operated = over(
        vec![
            peer_fallible(1, vec![GroupId(0)], |op| match op {
                DataOperation::SuspendGraphs | DataOperation::RestoreGraphs => {
                    Ok(OperatedReply::Unit)
                }
                other => panic!("unexpected op on peer 1: {other:?}"),
            }),
            peer_fallible(2, vec![GroupId(0)], |op| match op {
                DataOperation::SuspendGraphs => Err("peer 2 suspend failed".to_owned()),
                other => panic!("peer 2 failed suspend and must not receive undo: {other:?}"),
            }),
        ],
        |binding| {
            let err = binding.suspend_graphs().unwrap_err();
            assert!(err.to_string().contains("peer 2 suspend failed"), "{err}");
            assert!(
                !binding.graphs_suspended.load(Ordering::Acquire),
                "local suspended flag must remain false after split suspend failure"
            );
        },
    );
    assert_eq!(
        operated[0],
        vec![DataOperation::SuspendGraphs, DataOperation::RestoreGraphs],
        "succeeded peer 1 must be rolled back via RestoreGraphs"
    );
    assert_eq!(operated[1], vec![DataOperation::SuspendGraphs]);

    // 2. `restore_graphs`: Peer 1 succeeds, Peer 2 fails -> Peer 1 must automatically receive
    //    `SuspendGraphs`, and local `graphs.suspended` + `derived_stale` must stay restored to
    //    their pre-call values.
    let operated = over(
        vec![
            peer_fallible(1, vec![GroupId(0)], |op| match op {
                DataOperation::RestoreGraphs | DataOperation::SuspendGraphs => {
                    Ok(OperatedReply::Unit)
                }
                other => panic!("unexpected op on peer 1: {other:?}"),
            }),
            peer_fallible(2, vec![GroupId(0)], |op| match op {
                DataOperation::RestoreGraphs => Err("peer 2 restore failed".to_owned()),
                other => panic!("peer 2 failed restore and must not receive undo: {other:?}"),
            }),
        ],
        |binding| {
            binding.graphs_suspended.store(true, Ordering::Release);
            binding.derived_stale.store(true, Ordering::Release);
            let err = binding.restore_graphs().unwrap_err();
            assert!(err.to_string().contains("peer 2 restore failed"), "{err}");
            assert!(
                binding.graphs_suspended.load(Ordering::Acquire),
                "local suspended flag must roll back to true on split restore failure"
            );
            assert!(
                binding.derived_stale.load(Ordering::Acquire),
                "derived_stale flag must roll back to true on split restore failure"
            );
        },
    );
    assert_eq!(
        operated[0],
        vec![DataOperation::RestoreGraphs, DataOperation::SuspendGraphs],
        "succeeded peer 1 must be rolled back via SuspendGraphs"
    );
    assert_eq!(operated[1], vec![DataOperation::RestoreGraphs]);
}

#[test]
fn map_free_and_park_dual_segments_roll_back_succeeded_peers_on_split_failure_or_disagreement() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const G0: GroupId = GroupId(0);

        // 1. `map_free_segments`: Peer 1 maps 2 segments, Peer 2 fails -> Peer 1 rolled back via
        //    `ParkDualSegments { count: 2 }`.
        let operated = over(
            vec![
                peer_fallible(1, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => Ok(OperatedReply::MappedFree {
                        pool: Some((64, 32, 0, 16)),
                        mapped: 2,
                    }),
                    DataOperation::ParkDualSegments { .. } => {
                        Ok(OperatedReply::DualPool(Some((64, 0, 32, 16))))
                    }
                    other => panic!("unexpected op on peer 1: {other:?}"),
                }),
                peer_fallible(2, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => {
                        Err("peer 2 map_free failed".to_owned())
                    }
                    other => panic!("unexpected op on peer 2: {other:?}"),
                }),
            ],
            |binding| {
                let err = binding
                    .map_free_segments(background, &[G0], 0, 2)
                    .unwrap_err();
                assert!(err.to_string().contains("peer 2 map_free failed"), "{err}");
            },
        );
        assert_eq!(
            operated[0],
            vec![
                DataOperation::MapFreeSegments {
                    groups: vec![G0],
                    region: 0,
                    count: 2,
                },
                DataOperation::ParkDualSegments {
                    groups: vec![G0],
                    region: 0,
                    count: 2,
                },
            ]
        );

        // 2. `map_free_segments`: Peer 1 and Peer 2 both return `Ok` with disagreeing pool states
        //    -> BOTH peers rolled back via `ParkDualSegments` for their exact mapped count.
        let operated = over(
            vec![
                peer_fallible(1, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => Ok(OperatedReply::MappedFree {
                        pool: Some((64, 32, 0, 16)),
                        mapped: 2,
                    }),
                    DataOperation::ParkDualSegments { .. } => {
                        Ok(OperatedReply::DualPool(Some((64, 0, 32, 16))))
                    }
                    other => panic!("unexpected op on peer 1: {other:?}"),
                }),
                peer_fallible(2, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => Ok(OperatedReply::MappedFree {
                        pool: Some((48, 48, 0, 16)),
                        mapped: 2,
                    }),
                    DataOperation::ParkDualSegments { .. } => {
                        Ok(OperatedReply::DualPool(Some((48, 16, 32, 16))))
                    }
                    other => panic!("unexpected op on peer 2: {other:?}"),
                }),
            ],
            |binding| {
                let err = binding
                    .map_free_segments(background, &[G0], 0, 2)
                    .unwrap_err();
                assert!(err.to_string().contains("hosts disagree"), "{err}");
            },
        );
        assert_eq!(operated[0].len(), 2);
        assert_eq!(operated[1].len(), 2);
        assert!(matches!(
            operated[0][1],
            DataOperation::ParkDualSegments { count: 2, .. }
        ));
        assert!(matches!(
            operated[1][1],
            DataOperation::ParkDualSegments { count: 2, .. }
        ));

        // 3. `map_free_segments` with `free_held == 0` (`mapped: 0`): Peer 1 maps 0, Peer 2 fails
        //    -> Peer 1 MUST NOT receive any `ParkDualSegments` (must never park active segments).
        let operated = over(
            vec![
                peer_fallible(1, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => Ok(OperatedReply::MappedFree {
                        pool: Some((64, 32, 0, 16)),
                        mapped: 0,
                    }),
                    other => panic!("peer 1 with mapped=0 must not be rolled back: {other:?}"),
                }),
                peer_fallible(2, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => {
                        Err("peer 2 map_free failed".to_owned())
                    }
                    other => panic!("unexpected op on peer 2: {other:?}"),
                }),
            ],
            |binding| {
                let err = binding
                    .map_free_segments(background, &[G0], 0, 3)
                    .unwrap_err();
                assert!(err.to_string().contains("peer 2 map_free failed"), "{err}");
            },
        );
        assert_eq!(
            operated[0],
            vec![DataOperation::MapFreeSegments {
                groups: vec![G0],
                region: 0,
                count: 3,
            }]
        );

        // 4. `map_free_segments` with `free_held == 1 < count == 3` (`mapped: 1`): Peer 2 fails ->
        //    Peer 1 rolls back ONLY `count: 1`, never `count: 3`.
        let operated = over(
            vec![
                peer_fallible(1, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => Ok(OperatedReply::MappedFree {
                        pool: Some((64, 48, 0, 16)),
                        mapped: 1,
                    }),
                    DataOperation::ParkDualSegments { count: 1, .. } => {
                        Ok(OperatedReply::DualPool(Some((64, 32, 16, 16))))
                    }
                    other => panic!("unexpected op on peer 1: {other:?}"),
                }),
                peer_fallible(2, vec![G0], |op| match op {
                    DataOperation::MapFreeSegments { .. } => {
                        Err("peer 2 map_free failed".to_owned())
                    }
                    other => panic!("unexpected op on peer 2: {other:?}"),
                }),
            ],
            |binding| {
                let err = binding
                    .map_free_segments(background, &[G0], 0, 3)
                    .unwrap_err();
                assert!(err.to_string().contains("peer 2 map_free failed"), "{err}");
            },
        );
        assert_eq!(
            operated[0],
            vec![
                DataOperation::MapFreeSegments {
                    groups: vec![G0],
                    region: 0,
                    count: 3,
                },
                DataOperation::ParkDualSegments {
                    groups: vec![G0],
                    region: 0,
                    count: 1,
                },
            ]
        );

        // 5. `park_dual_segments`: Peer 1 succeeds, Peer 2 fails -> Peer 1 rolled back via exact
        //    `UnparkDualSegments` (NOT owner-first `MapFreeSegments`).
        let operated = over(
            vec![
                peer_fallible(1, vec![G0], |op| match op {
                    DataOperation::ParkDualSegments { .. } => {
                        Ok(OperatedReply::DualPool(Some((32, 32, 32, 16))))
                    }
                    DataOperation::UnparkDualSegments { .. } => {
                        Ok(OperatedReply::DualPool(Some((64, 32, 0, 16))))
                    }
                    other => panic!("unexpected op on peer 1: {other:?}"),
                }),
                peer_fallible(2, vec![G0], |op| match op {
                    DataOperation::ParkDualSegments { .. } => Err("peer 2 park failed".to_owned()),
                    other => panic!("unexpected op on peer 2: {other:?}"),
                }),
            ],
            |binding| {
                let err = binding
                    .park_dual_segments(background, &[G0], 1, 2)
                    .unwrap_err();
                assert!(err.to_string().contains("peer 2 park failed"), "{err}");
            },
        );
        assert_eq!(
            operated[0],
            vec![
                DataOperation::ParkDualSegments {
                    groups: vec![G0],
                    region: 1,
                    count: 2,
                },
                DataOperation::UnparkDualSegments {
                    groups: vec![G0],
                    region: 1,
                    count: 2,
                },
            ]
        );
    });
}

#[test]
fn set_fractions_first_call_rolls_back_succeeded_peer_on_split_failure() {
    use std::collections::BTreeMap;

    const G0: GroupId = GroupId(0);
    let initial_peer1 = BTreeMap::from([(1u32, 0.70_f64)]);
    let requested = BTreeMap::from([(1u32, 0.45_f64), (2u32, 0.45_f64)]);

    // On the very first `set_fractions` call of an epoch (no prior cluster cache), Peer 1
    // succeeds and reports its authoritative pre-update fractions `{1: 0.70}` while Peer 2 fails:
    // Peer 1 MUST receive an immediate rollback `SetFractions({1: 0.70})`.
    let initial_for_peer1 = initial_peer1.clone();
    let peer1_calls = std::sync::atomic::AtomicUsize::new(0);
    let operated = over(
        vec![
            peer_fallible(1, vec![G0], move |op| match op {
                DataOperation::SetFractions { .. } => {
                    if peer1_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                        Ok(OperatedReply::PreviousFractions(initial_for_peer1.clone()))
                    } else {
                        Ok(OperatedReply::PreviousFractions(BTreeMap::from([(
                            1u32, 0.45_f64,
                        )])))
                    }
                }
                other => panic!("unexpected op on peer 1: {other:?}"),
            }),
            peer_fallible(2, vec![G0], |op| match op {
                DataOperation::SetFractions { .. } => {
                    Err("peer 2 quota reservation refused".to_owned())
                }
                other => panic!("unexpected op on peer 2: {other:?}"),
            }),
        ],
        |binding| {
            let err = binding.set_fractions(&requested).unwrap_err();
            assert!(
                err.to_string().contains("peer 2 quota reservation refused"),
                "{err}"
            );
        },
    );
    assert_eq!(
        operated[0],
        vec![
            DataOperation::SetFractions {
                fractions: requested,
            },
            DataOperation::SetFractions {
                fractions: initial_peer1,
            },
        ]
    );
}

/// The dual layout a peer's ranks state of their `Mutable` subregion when they map `mapped`
/// segments and own `owned`.
fn mutable_layout(mapped: u32, owned: u32) -> crate::storage::pool::info::DualLayout {
    crate::storage::pool::info::DualLayout {
        peer_region: 1,
        mapped,
        peer_mapped: 4,
        peer_borrowed: 0,
        peer_borrowed_floor: 0,
        peer_borrowed_slots: Vec::new(),
        peer_relocation_aliases: Vec::new(),
        parked_owned: owned.saturating_sub(mapped),
        peer_parked_owned: 0,
        borrowed_tail: 0,
        owned,
        seg_units: 16,
    }
}

/// A create that one host's quota refuses is given back on the hosts where it succeeded, down to
/// the segments every rank owned and mapped before it, so the hosts' arenas stay alike: a single
/// arena down to the segments it held, a dual-arena subregion down to the segments it owned with
/// the scheduler's bound at those it mapped.
#[test]
fn a_create_refused_on_one_host_is_given_back_on_the_others() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::storage::pool::info::DualLayout;

        const GROUP: GroupId = GroupId(0);
        // What a peer's ranks state before the create: their dual layout of the region (none for a
        // single arena) and their segment table.
        let stated =
            |operation: &DataOperation, layout: Option<DualLayout>, held: u32| match operation {
                DataOperation::DualLayout { .. } => Some(OperatedReply::DualLayout(layout)),
                DataOperation::SegmentTables { .. } => {
                    Some(OperatedReply::Tables(vec![Some(table(held))]))
                }
                _ => None,
            };
        let refused = move |layout: Option<DualLayout>, held: u32| {
            move |operation: &DataOperation| {
                if let Some(reply) = stated(operation, layout.clone(), held) {
                    return Ok(reply);
                }
                match operation {
                    DataOperation::CreateSegments { .. } => {
                        Err("the GPU's quota holds no segment".into())
                    }
                    other => panic!("the refusing peer was sent {other:?}"),
                }
            }
        };
        let creating = move |layout: Option<DualLayout>, held: u32| {
            move |operation: &DataOperation| {
                if let Some(reply) = stated(operation, layout.clone(), held) {
                    return Ok(reply);
                }
                match operation {
                    DataOperation::CreateSegments { .. } => {
                        Ok(OperatedReply::Tables(vec![Some(table(held + 1))]))
                    }
                    DataOperation::ReleaseSegments { .. } => Ok(OperatedReply::Devices(Vec::new())),
                    other => panic!("the creating peer was sent {other:?}"),
                }
            }
        };
        let release = |from, bounded| DataOperation::ReleaseSegments {
            groups: vec![GROUP],
            region: 0,
            from,
            bounded_mapped: Some(bounded),
        };

        // A single arena whose ranks hold one segment.
        let operated = over(
            vec![
                peer_fallible(1, vec![GROUP], creating(None, 1)),
                peer_fallible(2, vec![GROUP], refused(None, 1)),
            ],
            |binding| {
                let error = binding
                    .create_segments(background, &[GROUP], 0, Some(2))
                    .unwrap_err();
                assert!(error.to_string().contains("quota"), "{error}");
                assert!(!error.is_partial_unmap(), "{error}");
            },
        );
        assert_eq!(operated[0].last(), Some(&release(1, 1)));
        assert!(
            !operated[1]
                .iter()
                .any(|op| matches!(op, DataOperation::ReleaseSegments { .. })),
            "the refusing peer created nothing and gives nothing back: {:?}",
            operated[1]
        );

        // A dual-arena `Mutable` subregion that owns five segments and maps three of them.
        let layout = Some(mutable_layout(3, 5));
        let operated = over(
            vec![
                peer_fallible(1, vec![GROUP], creating(layout.clone(), 2)),
                peer_fallible(2, vec![GROUP], refused(layout, 2)),
            ],
            |binding| {
                binding
                    .create_segments(background, &[GROUP], 0, Some(6))
                    .unwrap_err();
            },
        );
        assert_eq!(operated[0].last(), Some(&release(5, 3)));
    });
}

/// A give-back that fails after a create refused elsewhere leaves the hosts' arenas different,
/// which no later operation reconciles: the create's error is fatal, so the engine fails.
#[test]
fn a_failed_give_back_after_a_refused_create_is_fatal() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);
        let held = || Ok(OperatedReply::Tables(vec![Some(table(1))]));
        over(
            vec![
                peer_fallible(1, vec![GROUP], move |operation| match operation {
                    DataOperation::SegmentTables { .. } => held(),
                    DataOperation::DualLayout { .. } => Ok(OperatedReply::DualLayout(None)),
                    DataOperation::CreateSegments { .. } => {
                        Ok(OperatedReply::Tables(vec![Some(table(2))]))
                    }
                    DataOperation::ReleaseSegments { .. } => Err("the unmap failed".into()),
                    other => panic!("the creating peer was sent {other:?}"),
                }),
                peer_fallible(2, vec![GROUP], move |operation| match operation {
                    DataOperation::SegmentTables { .. } => held(),
                    DataOperation::DualLayout { .. } => Ok(OperatedReply::DualLayout(None)),
                    DataOperation::CreateSegments { .. } => {
                        Err("the GPU's quota holds no segment".into())
                    }
                    other => panic!("the refusing peer was sent {other:?}"),
                }),
            ],
            |binding| {
                let error = binding
                    .create_segments(background, &[GROUP], 0, Some(2))
                    .unwrap_err();
                assert!(error.is_partial_unmap(), "{error}");
            },
        );
    });
}

/// A snapshot of the dual arenas taken under the structural lock never sees another structural
/// operation's change applied on some hosts and not yet on the others. One operation parks a
/// segment, which the first peer applies at once and the second only once the test lets it; a
/// second operation, which starts to read the layout after the first peer applied the park, reads
/// it after both did, and the hosts agree.
#[test]
fn a_snapshot_under_the_structural_lock_never_sees_a_change_half_applied_across_hosts() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::AtomicU32;

        const GROUP: GroupId = GroupId(0);
        let (applied_tx, applied_rx) = crossbeam_channel::bounded::<()>(1);
        let (gate_tx, gate_rx) = crossbeam_channel::bounded::<()>(1);

        // Each peer maps four segments of the subregion until it parks one.
        let arena = |applied: Option<crossbeam_channel::Sender<()>>,
                     gate: Option<crossbeam_channel::Receiver<()>>| {
            let mapped = AtomicU32::new(4);
            move |operation: &DataOperation| match operation {
                DataOperation::DualLayout { .. } => OperatedReply::DualLayout(Some(
                    mutable_layout(mapped.load(Ordering::Acquire), 4),
                )),
                DataOperation::ParkDualSegments { count, .. } => {
                    if let Some(gate) = &gate {
                        gate.recv().unwrap();
                    }
                    let now = mapped.fetch_sub(*count, Ordering::AcqRel) - *count;
                    if let Some(applied) = &applied {
                        applied.send(()).unwrap();
                    }
                    OperatedReply::DualPool(Some((64, now * 16, 16, 16)))
                }
                other => panic!("the peer was sent {other:?}"),
            }
        };

        over(
            vec![
                peer(1, vec![GROUP], arena(Some(applied_tx), None)),
                peer(2, vec![GROUP], arena(None, Some(gate_rx))),
            ],
            |binding| {
                std::thread::scope(|scope| {
                    let park = background.spawn_in(scope, |background| {
                        let _held = binding.restructuring();
                        binding.park_dual_segments(background, &[GROUP], 0, 1)
                    });

                    // The first peer parked; the second waits for the gate.
                    applied_rx.recv_timeout(LONG).unwrap();
                    let (read_tx, read_rx) = crossbeam_channel::bounded(1);
                    scope.spawn(move || {
                        let _held = binding.restructuring();
                        read_tx.send(binding.dual_layout(&[GROUP], 0)).unwrap();
                    });

                    // The read waits behind the park for as long as the second peer has not parked.
                    assert!(
                        read_rx
                            .recv_timeout(std::time::Duration::from_millis(200))
                            .is_err(),
                        "a snapshot ran while a park held the structural lock"
                    );
                    gate_tx.send(()).unwrap();
                    park.join().unwrap().unwrap();

                    let layout = read_rx.recv_timeout(LONG).unwrap().unwrap();
                    assert_eq!(layout, Some(mutable_layout(3, 4)));
                });
            },
        );
    });
}

/// An operation that holds the structural lock while a peer's link closes under its request
/// returns the error and lets the lock go: the operation waiting behind it runs.
#[test]
fn a_peer_link_that_closes_under_an_operation_releases_the_structural_lock() {
    const GROUP: GroupId = GroupId(0);
    let (gate_tx, gate_rx) = crossbeam_channel::bounded::<()>(1);

    // The peer receives the first operation and closes its link once the test lets it.
    let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.endpoint().to_string();
    let thread = std::thread::spawn(move || {
        let mut channel = register(&address, 1, 1, LONG).unwrap();
        loop {
            if channel.recv::<ToPeer>(LONG).unwrap().is_some() {
                break;
            }
        }
        gate_rx.recv().unwrap();
        drop(channel);
        Vec::new()
    });
    let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
    let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

    over(vec![((vec![GROUP], remote), thread)], |binding| {
        std::thread::scope(|scope| {
            let read = scope.spawn(|| {
                let _held = binding.restructuring();
                binding.dual_layout(&[GROUP], 0)
            });
            let (waiting_tx, waiting_rx) = crossbeam_channel::bounded(1);
            scope.spawn(move || {
                let _held = binding.restructuring();
                waiting_tx.send(()).unwrap();
            });

            gate_tx.send(()).unwrap();
            assert!(read.join().unwrap().is_err());
            waiting_rx
                .recv_timeout(LONG)
                .expect("the operation waiting behind the failed one takes the lock");
        });
    });
}

/// Disjoint worker groups (such as independent DP ranks) acquire independent structural locks so
/// a long operation on group 0 never stalls group 1, while same-group and whole-epoch operations
/// still serialize cleanly in canonical ascending `GroupId` order.
#[test]
fn restructuring_groups_allows_disjoint_groups_concurrently_without_deadlock() {
    const GROUP_A: GroupId = GroupId(0);
    const GROUP_B: GroupId = GroupId(1);
    let (entered_tx, entered_rx) = crossbeam_channel::bounded::<()>(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(1);

    let layout_peer = |mapped: u32| {
        move |operation: &DataOperation| match operation {
            DataOperation::DualLayout { .. } => {
                OperatedReply::DualLayout(Some(mutable_layout(mapped, 4)))
            }
            other => panic!("unexpected operation {other:?}"),
        }
    };

    over(
        vec![
            peer(1, vec![GROUP_A], layout_peer(4)),
            peer(2, vec![GROUP_B], layout_peer(6)),
        ],
        |binding| {
            std::thread::scope(|scope| {
                // Hold GROUP_A's structural lock until `release_tx` fires.
                let holder_a = scope.spawn(|| {
                    let _held = binding.restructuring_groups(&[GROUP_A]);
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                });
                entered_rx.recv_timeout(LONG).unwrap();

                // Disjoint GROUP_B acquires its own structural lock and runs immediately.
                let (b_tx, b_rx) = crossbeam_channel::bounded(1);
                scope.spawn(move || {
                    let _held = binding.restructuring_groups(&[GROUP_B]);
                    b_tx.send(binding.dual_layout(&[GROUP_B], 0)).unwrap();
                });
                let layout_b = b_rx
                    .recv_timeout(LONG)
                    .expect("disjoint group must not wait behind GROUP_A")
                    .unwrap();
                assert_eq!(layout_b, Some(mutable_layout(6, 4)));

                // A whole-epoch `restructuring()` waits for GROUP_A without deadlocking.
                let (all_tx, all_rx) = crossbeam_channel::bounded(1);
                scope.spawn(move || {
                    let _held = binding.restructuring();
                    all_tx.send(()).unwrap();
                });
                assert!(
                    all_rx
                        .recv_timeout(std::time::Duration::from_millis(50))
                        .is_err(),
                    "whole-epoch lock must wait while GROUP_A is held"
                );

                release_tx.send(()).unwrap();
                holder_a.join().unwrap();
                all_rx
                    .recv_timeout(LONG)
                    .expect("whole-epoch lock proceeds once GROUP_A releases");
            });
        },
    );
}

/// A release that one host fails is undone on the hosts where it succeeded: their ranks create
/// again the segments past those every rank owned before it, and the release's error is returned
/// once the hosts state the same dual layout again. When the layouts still differ after the
/// give-back, the error is fatal and the engine fails.
#[test]
fn a_release_that_fails_on_one_host_is_created_again_on_the_others() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::atomic::AtomicU32;

        const GROUP: GroupId = GroupId(0);
        // A peer whose `Mutable` subregion owns and maps five segments until it releases one, and
        // whose ranks map `recreated` segments once they create the released one again.
        let releasing = |recreated: u32| {
            let mapped = AtomicU32::new(5);
            move |operation: &DataOperation| match operation {
                DataOperation::DualLayout { .. } => {
                    let mapped = mapped.load(Ordering::Acquire);
                    Ok(OperatedReply::DualLayout(Some(mutable_layout(
                        mapped, mapped,
                    ))))
                }
                DataOperation::ReleaseSegments { .. } => {
                    mapped.store(4, Ordering::Release);
                    Ok(OperatedReply::Devices(vec![0]))
                }
                DataOperation::CreateSegments { .. } => {
                    mapped.store(recreated, Ordering::Release);
                    Ok(OperatedReply::Tables(vec![Some(table(3))]))
                }
                other => panic!("the releasing peer was sent {other:?}"),
            }
        };
        // A peer whose worker fails the release, leaving its five segments.
        let failing = |operation: &DataOperation| match operation {
            DataOperation::DualLayout { .. } => {
                Ok(OperatedReply::DualLayout(Some(mutable_layout(5, 5))))
            }
            DataOperation::ReleaseSegments { .. } => {
                Err("cuEventSynchronize failed with CUDA_ERROR_CAPTURED_EVENT".into())
            }
            other => panic!("the failing peer was sent {other:?}"),
        };

        let operated = over(
            vec![
                peer_fallible(1, vec![GROUP], releasing(5)),
                peer_fallible(2, vec![GROUP], failing),
            ],
            |binding| {
                let error = binding
                    .release_segments_bounded(background, &[GROUP], 0, 4, 4)
                    .unwrap_err();
                assert!(error.to_string().contains("CAPTURED_EVENT"), "{error}");
                assert!(!error.is_partial_unmap(), "{error}");
            },
        );
        let recreate = DataOperation::CreateSegments {
            groups: vec![GROUP],
            region: 0,
            to: Some(5),
        };
        assert!(operated[0].contains(&recreate), "{:?}", operated[0]);

        // The give-back maps one segment fewer than the failed host keeps: the hosts differ.
        over(
            vec![
                peer_fallible(1, vec![GROUP], releasing(4)),
                peer_fallible(2, vec![GROUP], failing),
            ],
            |binding| {
                let error = binding
                    .release_segments_bounded(background, &[GROUP], 0, 4, 4)
                    .unwrap_err();
                assert!(error.is_partial_unmap(), "{error}");
            },
        );
    });
}

/// An import that one host fails is undone on the hosts where it succeeded: they give back the
/// imported segments past those every rank owned and mapped before it.
#[test]
fn an_import_that_fails_on_one_host_is_given_back_on_the_others() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);
        let stated = |operation: &DataOperation| match operation {
            DataOperation::DualLayout { .. } => Some(OperatedReply::DualLayout(None)),
            DataOperation::SegmentTables { .. } => {
                Some(OperatedReply::Tables(vec![Some(table(1))]))
            }
            _ => None,
        };

        let operated = over(
            vec![
                peer_fallible(1, vec![GROUP], move |operation| {
                    if let Some(reply) = stated(operation) {
                        return Ok(reply);
                    }
                    match operation {
                        DataOperation::ImportSegments { .. } => {
                            Ok(OperatedReply::Tables(vec![Some(table(3))]))
                        }
                        DataOperation::ReleaseSegments { .. } => {
                            Ok(OperatedReply::Devices(Vec::new()))
                        }
                        other => panic!("the importing peer was sent {other:?}"),
                    }
                }),
                peer_fallible(2, vec![GROUP], move |operation| {
                    if let Some(reply) = stated(operation) {
                        return Ok(reply);
                    }
                    match operation {
                        DataOperation::ImportSegments { .. } => Err("the import failed".into()),
                        other => panic!("the failing peer was sent {other:?}"),
                    }
                }),
            ],
            |binding| {
                let error = binding
                    .import_segments(background, &[GROUP], 0, 3)
                    .unwrap_err();
                assert!(error.to_string().contains("the import failed"), "{error}");
                assert!(!error.is_partial_unmap(), "{error}");
            },
        );
        assert_eq!(
            operated[0].last(),
            Some(&DataOperation::ReleaseSegments {
                groups: vec![GROUP],
                region: 0,
                from: 1,
                bounded_mapped: Some(1),
            })
        );
    });
}

/// A structural operation that succeeds on some hosts and fails on another, whose inverse this
/// process cannot derive (it holds no rank of the groups to read the arena's state from, or the
/// pool has no inverse of the operation), leaves no hosts that differ silently: the failure is
/// fatal, so the engine fails.
#[test]
fn a_split_operation_without_an_inverse_is_fatal() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);
        let pool = || OperatedReply::DualPool(Some((64, 32, 16, 16)));
        let split = |operation: fn(&Background, &WeightBinding) -> Result<()>| {
            over(
                vec![
                    peer_fallible(1, vec![GROUP], move |op| match op {
                        DataOperation::SetDualRwDemand { .. } => Ok(OperatedReply::Unit),
                        DataOperation::Sleep => Ok(OperatedReply::Tables(vec![Some(table(0))])),
                        _ => Ok(pool()),
                    }),
                    peer_fallible(2, vec![GROUP], |_| Err("the device call failed".into())),
                ],
                |binding| {
                    let error = operation(background, binding).unwrap_err();
                    assert!(error.is_partial_unmap(), "{error}");
                },
            );
        };

        split(|background, binding| {
            binding
                .migrate_dual_segments(background, &[GROUP], 0, 1)
                .map(drop)
        });
        split(|background, binding| {
            binding
                .premap_dual_buffers(background, &[GROUP], 0)
                .map(drop)
        });
        split(|background, binding| {
            binding
                .rehome_dual_segments(background, &[GROUP], 0)
                .map(drop)
        });
        split(|_, binding| binding.set_dual_rw_demand(&[GROUP], 0, 3));
        split(|background, binding| binding.sleep(background).map(drop));
    });
}

/// Read-only `dual_pool_units_here` reads the leaf `published_dual_pool` snapshot without ever
/// blocking on heavy per-rank `vmm_gates` while a multi-rank VMM op is in flight, sees zero torn
/// mid-VMM state across ranks, atomically observes the new agreed snapshot once `settle` commits
/// under `vmm_gates`, falls back (`Ok(None)`) on invalidation after failure, and reports
/// `Error::Invariant` on cross-group disagreement.
#[test]
fn published_dual_pool_decouples_reads_from_vmm_gates_with_atomic_multi_rank_publication() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const G0: GroupId = GroupId(0);
        const G1: GroupId = GroupId(1);
        const RO: u8 = 5;
        const RW: u8 = 6;
        let initial = (64, 32, 16, 16);
        let after = (48, 48, 16, 16);
        let mk_layout = |peer_region: u8, mapped: u32, peer_mapped: u32| DualLayout {
            peer_region,
            mapped,
            peer_mapped,
            peer_borrowed: 0,
            peer_borrowed_floor: peer_mapped,
            peer_borrowed_slots: Vec::new(),
            peer_relocation_aliases: Vec::new(),
            parked_owned: 1,
            peer_parked_owned: 0,
            borrowed_tail: 0,
            owned: mapped + 1,
            seg_units: 16,
        };
        let initial_ro = PublishedDualEntry {
            units: initial,
            layout: mk_layout(RW, 4, 2),
        };
        let initial_rw = PublishedDualEntry {
            units: initial,
            layout: mk_layout(RO, 2, 4),
        };
        let after_ro = PublishedDualEntry {
            units: after,
            layout: mk_layout(RW, 3, 3),
        };
        let after_rw = PublishedDualEntry {
            units: after,
            layout: mk_layout(RO, 3, 3),
        };

        let published: Arc<Mutex<PublishedDualPools>> = Arc::new(Mutex::new(BTreeMap::from([
            ((G0, RO), initial_ro.clone()),
            ((G0, RW), initial_rw.clone()),
        ])));
        let gates = [Arc::new(Mutex::new(())), Arc::new(Mutex::new(()))];
        let rank_pools = [Arc::new(Mutex::new(initial)), Arc::new(Mutex::new(initial))];

        let (entered_tx, entered_rx) = crossbeam_channel::bounded(2);
        let (release_tx, release_rx) = crossbeam_channel::bounded(1);
        let published_bg = Arc::clone(&published);
        let after_ro_bg = after_ro.clone();
        let after_rw_bg = after_rw.clone();
        let selected: Vec<_> = gates
            .iter()
            .cloned()
            .zip(rank_pools.iter().cloned())
            .enumerate()
            .collect();

        std::thread::scope(|scope| {
            let writer = background.spawn_in(scope, |background| {
                segments::run_serialized_rank_ops_settled(
                    background,
                    selected,
                    |(_, (gate, _))| Arc::clone(gate),
                    |_, (idx, (_, pool))| {
                        // Rank 0 mutates immediately while rank 1 blocks on `release_rx`: if a
                        // reader bypassed `published_dual_pool` without `vmm_gates`, it would
                        // observe a torn state (`after` vs `initial`).
                        if idx == 0 {
                            *lock(&pool) = after;
                            entered_tx.send(()).unwrap();
                        } else {
                            entered_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                            *lock(&pool) = after;
                        }
                        Ok(after)
                    },
                    |outcome| {
                        let results = outcome?;
                        assert_eq!(results, vec![after, after]);
                        // `vmm_gates` are STILL held inside `settle`.
                        assert!(gates[0].try_lock().is_err());
                        assert!(gates[1].try_lock().is_err());
                        let mut map = lock(&published_bg);
                        map.insert((G0, RO), after_ro_bg);
                        map.insert((G0, RW), after_rw_bg);
                        Ok(())
                    },
                )
            });

            // Wait until both ranks are inside the VMM op (holding BOTH `vmm_gates`, rank 0
            // already mutated to `after`, rank 1 still at `initial`).
            entered_rx.recv_timeout(LONG).unwrap();
            entered_rx.recv_timeout(LONG).unwrap();
            assert!(
                gates[0].try_lock().is_err() && gates[1].try_lock().is_err(),
                "both vmm_gates must be held during VMM work"
            );

            // Reader completes immediately without touching `vmm_gates` and observes the clean
            // pre-commit agreed snapshot for BOTH pool units and `DualLayout` (zero blocking,
            // zero torn multi-rank read).
            let g0_only = BTreeSet::from([G0]);
            assert_eq!(
                segments::read_published_dual_pool(&published, &g0_only, RW).unwrap(),
                Some(initial)
            );
            assert_eq!(
                segments::read_published_dual_pool(&published, &g0_only, RO).unwrap(),
                Some(initial)
            );
            assert_eq!(
                segments::read_published_dual_layout(&published, &g0_only, RW).unwrap(),
                Some(initial_rw.layout.clone())
            );
            assert_eq!(
                segments::read_published_dual_layout(&published, &g0_only, RO).unwrap(),
                Some(initial_ro.layout.clone())
            );

            // Release rank 1 so VMM commits and publishes `after` atomically under `vmm_gates`.
            release_tx.send(()).unwrap();
            writer.join().unwrap().unwrap();
            assert_eq!(
                segments::read_published_dual_pool(&published, &g0_only, RW).unwrap(),
                Some(after)
            );
            assert_eq!(
                segments::read_published_dual_layout(&published, &g0_only, RW).unwrap(),
                Some(after_rw.layout.clone())
            );
            assert_eq!(
                segments::read_published_dual_layout(&published, &g0_only, RO).unwrap(),
                Some(after_ro.layout.clone())
            );

            // Invalidation returns `Ok(None)` so readers fall back to live `vmm_gates` scan.
            lock(&published).remove(&(G0, RW));
            assert_eq!(
                segments::read_published_dual_pool(&published, &g0_only, RW).unwrap(),
                None
            );
            assert_eq!(
                segments::read_published_dual_layout(&published, &g0_only, RW).unwrap(),
                None
            );

            // Cross-group disagreement surfaces `Error::Invariant` for both pool units and layout.
            lock(&published).insert((G0, RW), after_rw);
            lock(&published).insert((G1, RW), initial_rw);
            let both_groups = BTreeSet::from([G0, G1]);
            let err = segments::read_published_dual_pool(&published, &both_groups, RW)
                .expect_err("disagreeing groups must surface Error::Invariant");
            assert!(matches!(err, Error::Invariant(_)), "{err:?}");
            let layout_err = segments::read_published_dual_layout(&published, &both_groups, RW)
                .expect_err("disagreeing groups must surface Error::Invariant for DualLayout");
            assert!(matches!(layout_err, Error::Invariant(_)), "{layout_err:?}");
        });
    });
}

/// `grow_step_pages_bounded` propagates `max_chunks` to every peer host so multi-host `grow_round`
/// ramps step pages symmetrically across hosts instead of flooding peers with all remaining chunks.
#[test]
fn grow_step_pages_bounded_propagates_max_chunks_to_peers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        const GROUP: GroupId = GroupId(0);
        let operated = over(
            vec![peer(1, vec![GROUP], |op| match op {
                DataOperation::GrowStepPages { max_chunks } => {
                    OperatedReply::Count(max_chunks.unwrap_or(16))
                }
                other => panic!("unexpected peer op: {other:?}"),
            })],
            |binding| {
                assert_eq!(
                    binding
                        .grow_step_pages_bounded(background, Some(2))
                        .unwrap(),
                    2
                );
                assert_eq!(binding.grow_step_pages(background).unwrap(), 16);
            },
        );
        assert_eq!(
            operated[0],
            vec![
                DataOperation::GrowStepPages {
                    max_chunks: Some(2)
                },
                DataOperation::GrowStepPages { max_chunks: None },
            ]
        );
    });
}
