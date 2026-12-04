use super::*;
use crate::executor::messages::{
    FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
};
use crate::executor::peers::{Liveness, accept, register};
use crate::memory::pool::info::{CacheSegment, SegmentReach};
use std::thread::JoinHandle;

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
    }
}

/// An update's room is the quota's room with both parts of the standing update room its
/// device's ranks reserved, within what the device has free beside the graphs part (which the
/// driver holds for instantiations, so the device's free bytes do not count it); an update
/// that passes the room lacks the difference, which the KV cache never gives.
#[test]
fn an_update_takes_only_its_standing_room_and_the_quota_s() {
    const MIB: u64 = 1 << 20;
    let room = Room {
        quota: 30 * MIB,
        quota_deficit: 0,
        free: 8 * 1024 * MIB,
        elsewhere: 0,
    };

    // 40 MiB of graphs and 20 MiB of storage beside 30 MiB of quota room fit 90 MiB.
    let fits = UpdateRoom::of([0; 16], 90 * MIB, &room, (40 * MIB, 20 * MIB));
    assert_eq!((fits.room, fits.lacking()), (90 * MIB, 0));

    // Without the standing room, 60 MiB of the same update lie past the quota's room.
    let lacks = UpdateRoom::of([0; 16], 90 * MIB, &room, (0, 0));
    assert_eq!((lacks.room, lacks.lacking()), (30 * MIB, 60 * MIB));

    // A device with 50 MiB free holds the graphs part, which the driver holds, beside them: the
    // room is 90 MiB, not the 50 MiB the device states free.
    let tight = Room {
        free: 50 * MIB,
        ..room
    };
    let bounded = UpdateRoom::of([0; 16], 100 * MIB, &tight, (40 * MIB, 20 * MIB));
    assert_eq!((bounded.room, bounded.lacking()), (90 * MIB, 10 * MIB));
}

/// The room a grow creates segments in leaves the Transfer Server's context, which the server
/// reserves again before its next task on the GPU, whether it holds it now or not: segments of
/// one allocation granularity a column fill the quota to within one of them, so a room that counted an idle
/// context as free would have the quota refuse the context afterwards.
#[test]
fn a_device_s_room_leaves_the_transfer_server_s_context_held_or_not() {
    const GIB: u64 = 1 << 30;
    let reservation = |item, bytes| storage::protocol::Reservation {
        item,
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
        transfer_context: GIB,
        transfer_staging: 0,
    };

    // 60 GiB of weights: the 1 GiB context leaves 9 GiB of the quota's other 10 whether it is
    // idle or held, when it is among the reservations and counted once.
    let idle = quota(vec![reservation(Item::Weights, 60 * GIB)]);
    assert_eq!(Room::of(&idle, 100 * GIB, 1).quota, 9 * GIB);
    let held = quota(vec![
        reservation(Item::Weights, 60 * GIB),
        reservation(Item::TransferContext, GIB),
    ]);
    assert_eq!(Room::of(&held, 100 * GIB, 1).quota, 9 * GIB);

    // The device's free bytes bound a load too, and a quota of no limit leaves those alone.
    assert!(!Room::of(&idle, 8 * GIB, 1).holds(9 * GIB, 0));
    let unlimited = storage::Quota {
        limit: None,
        ..idle
    };
    assert_eq!(Room::of(&unlimited, 8 * GIB, 1).quota, 8 * GIB);

    // When the usage and the Transfer Server's headroom exceed the quota limit, `holds` must require `given_back`
    // to clear the deficit on top of the requested room.
    let over_limit = quota(vec![reservation(Item::Weights, 70 * GIB)]);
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
fn segments_created_on_ranks_whose_tables_disagree_are_refused() {
    const GROUP: GroupId = GroupId(0);
    // Two peers create as many segments as asked; one of them holds one more than asked
    // once asked for one.
    let created = |behind: bool| {
        move |operation: &DataOperation| match operation {
            DataOperation::CreateSegments { to: Some(to), .. } => {
                let held = if behind && *to == 1 { 2 } else { *to };
                OperatedReply::Tables(vec![Some(table(held))])
            }
            other => panic!("the peer was sent {other:?}"),
        }
    };

    over(
        vec![
            peer(1, vec![GROUP], created(false)),
            peer(2, vec![GROUP], created(true)),
        ],
        |binding| {
            // Tables that agree are every rank's, in rank order.
            let tables = binding.create_segments(&[GROUP], 0, Some(2)).unwrap();
            assert_eq!(tables, [Some(table(2)), Some(table(2))]);

            // The head grants a segment only once every rank that maps the region holds it.
            let refused = binding.create_segments(&[GROUP], 0, Some(1)).unwrap_err();
            assert!(
                refused.to_string().contains("different segment tables"),
                "{refused}"
            );
        },
    );
}

/// A peer rank's arena of three segments: it holds the first `held` and has room for those
/// before `room` (never fewer than it holds), and creates or gives back segments as asked.
fn arena(held: u32, room: u32) -> impl Fn(&DataOperation) -> OperatedReply + Send + 'static {
    let held = Mutex::new(held);
    move |operation: &DataOperation| {
        let mut held = held.lock().unwrap();
        match operation {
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

/// Ranks a create left holding different segments, as when one GPU's quota refused a segment
/// the others created, hold the same ones again after the next grow: those behind create up to
/// the segment the others reached, and when one of them has no room for it, the ranks ahead give
/// back what it cannot hold. Their tables then agree, so the head grants again.
#[test]
fn ranks_that_hold_different_segments_hold_the_same_after_a_grow() {
    const GROUP: GroupId = GroupId(0);

    // One rank is one segment behind; both have room for every segment. A round of one
    // segment past the most any rank holds brings both to all three.
    over(
        vec![
            peer(1, vec![GROUP], arena(1, 3)),
            peer(2, vec![GROUP], arena(2, 3)),
        ],
        |binding| {
            let tables = binding.grow_segments(&[GROUP], 0, Some(1)).unwrap();
            assert_eq!(tables, Some(vec![Some(table(3)), Some(table(3))]));

            // Ranks that hold every segment they have room for create none.
            assert_eq!(binding.grow_segments(&[GROUP], 0, Some(1)).unwrap(), None);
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
            let tables = binding.grow_segments(&[GROUP], 0, None).unwrap();
            assert_eq!(tables, Some(vec![Some(table(1)), Some(table(1))]));
        },
    );
}

#[test]
fn a_sleep_releases_every_peer_s_segments() {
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
            let tables = binding.sleep().unwrap();
            assert_eq!(tables, [Some(table(0)), Some(table(0))]);
        },
    );
    assert_eq!(operated, [[DataOperation::Sleep], [DataOperation::Sleep]]);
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
    const GROUP: GroupId = GroupId(0);
    let operated = over(
        vec![peer(1, vec![GROUP], |operation| match operation {
            DataOperation::RestoreGraphs | DataOperation::ReserveServing => OperatedReply::Unit,
            other => panic!("the peer was sent {other:?}"),
        })],
        |binding| {
            crate::process::epoch::promote(&[], None, binding, None).unwrap();
        },
    );
    assert_eq!(operated, [Vec::<DataOperation>::new()]);
}

/// The head of an epoch update's target of epoch 2 at `server`, its session open over the
/// fixture's layout on the meta device: what its settle sizes the KV regions from.
fn target_head(server: &testkit::serving::StorageServer) -> Mutex<StorageClient> {
    let mut launch = testkit::serving::launch();
    launch.engine_config.device.device = proto::config::DeviceKind::Meta;
    launch.epoch = 2;
    launch.engine = 2;
    let open =
        crate::process::ranks::layout(&launch, &crate::process::ranks::tests::loaded(&launch))
            .unwrap();
    let mut head = StorageClient::connect_head(
        &server.socket,
        testkit::serving::DEPLOYMENT,
        launch.epoch,
        launch.engine,
        server.claim(launch.epoch),
    )
    .unwrap();
    let _pairs = head.open(open).unwrap();
    Mutex::new(head)
}

/// What an epoch update's target of epoch 2 settles once its predecessor of epoch 1 exited.
fn settling() -> Arc<crate::process::epoch::Settle> {
    Arc::new(crate::process::epoch::Settle {
        predecessor: 1,
        fractions: [(1, 0.5)].into(),
        arena: None,
        room: Arc::new(crate::memory::room::NoRoom),
        abandoned: std::sync::atomic::AtomicBool::new(false),
        keeps_lend: std::sync::atomic::AtomicBool::new(false),
    })
}

/// A peer of an epoch update's target whose GPU its predecessor's processes hold for the first
/// `polls` reads (`PredecessorGpus`), calling `polled` at each of them, and whose ranks then
/// settle: they instantiate their graphs, need no room, reserve their warm process and hold every
/// segment they have room for, and their KV cache holds `owed` bytes past its share beside the
/// rest, which the lend covers until it is given back.
fn successor_peer(
    polls: usize,
    owed: u64,
    polled: impl Fn(usize) + Send + 'static,
) -> impl Fn(&DataOperation) -> OperatedReply + Send + 'static {
    let read = Mutex::new(0_usize);
    move |operation: &DataOperation| match operation {
        DataOperation::PredecessorGpus { epoch: 1 } => {
            let mut read = read.lock().unwrap();
            *read += 1;
            polled(*read);
            if *read <= polls {
                OperatedReply::Gpus(vec![[7; 16]])
            } else {
                OperatedReply::Gpus(Vec::new())
            }
        }
        DataOperation::SetFractions { .. }
        | DataOperation::InstantiateGraphs
        | DataOperation::ReserveServing => OperatedReply::Unit,
        DataOperation::WarmRooms { .. } => OperatedReply::WarmRooms(Vec::new()),
        DataOperation::FittingSegments { .. } => OperatedReply::Reach(Some(SegmentReach::of(1, 0))),
        DataOperation::DeviceRooms { .. } => OperatedReply::DeviceRooms(vec![(
            [7; 16],
            crate::memory::room::Room {
                quota: 0,
                quota_deficit: owed,
                free: 1 << 30,
                elsewhere: 0,
            },
            1 << 20,
        )]),
        other => panic!("the peer was sent {other:?}"),
    }
}

/// An epoch update's target instantiates no graph and reserves nothing while any process of its
/// predecessor holds memory on any of its GPUs, a peer's included: its first operation past the
/// predecessor's reads is the instantiation, then the warm processes' room and reservation under
/// the limit it started with, its share with the lend; and once its KV cache fits its share,
/// it states that share alone, returning the lend, and keeps none.
#[test]
fn a_target_instantiates_its_graphs_only_once_its_predecessor_exited() {
    const GROUP: GroupId = GroupId(0);
    let server = testkit::serving::StorageServer::start();
    let head = target_head(&server);
    let settle = settling();

    let operated = over(
        vec![peer(1, vec![GROUP], successor_peer(3, 0, |_| {}))],
        |binding| {
            let exited = crate::process::epoch::settle(&head, binding, &settle).unwrap();
            assert!(exited.is_some());
        },
    );

    let operated = &operated[0];
    let reads = operated
        .iter()
        .take_while(|operation| matches!(operation, DataOperation::PredecessorGpus { .. }))
        .count();
    // Three reads found the predecessor's processes; the fourth found none.
    assert_eq!(reads, 4, "{operated:?}");
    assert_eq!(
        operated[reads],
        DataOperation::InstantiateGraphs,
        "{operated:?}"
    );
    assert!(
        matches!(operated[reads + 1], DataOperation::WarmRooms { .. })
            && operated[reads + 2] == DataOperation::ReserveServing,
        "{operated:?}"
    );
    assert_eq!(
        operated.last(),
        Some(&DataOperation::SetFractions {
            fractions: [(1, 0.5)].into(),
            lent: 0.0,
        }),
        "{operated:?}"
    );
    assert!(settle.kept_lend().is_none());
}

/// A target whose KV cache holds more than its own share beside its warm processes (a cache its
/// predecessor sized beside a smaller process) admits with the lend: it states no share without
/// it, since a give-back frees nothing of the quota while its predecessor's epoch shares the
/// segments, and keeps the lend for the first grow after that epoch is retired.
#[test]
fn a_target_whose_cache_passes_its_share_keeps_the_lend() {
    const GROUP: GroupId = GroupId(0);
    let server = testkit::serving::StorageServer::start();
    let head = target_head(&server);
    let settle = settling();

    let operated = over(
        vec![peer(1, vec![GROUP], successor_peer(0, 8 << 20, |_| {}))],
        |binding| {
            let exited = crate::process::epoch::settle(&head, binding, &settle).unwrap();
            assert!(exited.is_some());
        },
    );

    assert!(
        !operated[0]
            .iter()
            .any(|operation| matches!(operation, DataOperation::SetFractions { .. })),
        "{:?}",
        operated[0]
    );
    let lend = settle.kept_lend().expect("the target keeps the lend");
    assert_eq!((lend.predecessor, lend.fractions), (1, [(1, 0.5)].into()));
}

/// A target drained or ended while its predecessor still holds its GPUs (a rollback, a stop)
/// settles nothing: its wait ends, and no graph is instantiated.
#[test]
fn an_abandoned_target_settles_nothing() {
    const GROUP: GroupId = GroupId(0);
    let server = testkit::serving::StorageServer::start();
    let head = target_head(&server);
    let settle = settling();

    // The predecessor never exits; the target is abandoned as its second read is answered.
    let abandoning = Arc::clone(&settle);
    let operated = over(
        vec![peer(
            1,
            vec![GROUP],
            successor_peer(usize::MAX, 0, move |read| {
                if read == 2 {
                    abandoning.abandon();
                }
            }),
        )],
        |binding| {
            let exited = crate::process::epoch::settle(&head, binding, &settle).unwrap();
            assert!(exited.is_none());
        },
    );
    assert!(
        operated[0]
            .iter()
            .all(|operation| matches!(operation, DataOperation::PredecessorGpus { epoch: 1 })),
        "{:?}",
        operated[0]
    );
}
