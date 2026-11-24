use super::*;
use crate::executor::messages::{
    FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
};
use crate::executor::peers::{Liveness, accept, register};
use crate::memory::pool::info::CacheSegment;
use crate::process::generation;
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

/// An update's graphs take the standing update room its device's ranks reserved before any KV
/// unit: a generation whose graphs fit the reserve and the quota's room beside it gives up no
/// unit, and one that outgrows them gives up the fewest units that cover the rest, never more
/// than the device has free allows for.
#[test]
fn an_update_takes_its_standing_room_before_any_kv_unit() {
    const MIB: u64 = 1 << 20;
    let room = Room {
        quota: 30 * MIB,
        quota_deficit: 0,
        free: 8 * 1024 * MIB,
        elsewhere: 0,
    };

    // 40 MiB of graphs in a 40 MiB reserve beside 30 MiB of quota room: no unit.
    let fits = UpdateRoom::of([0; 16], 40 * MIB, (&room, 40 * MIB), 2 * MIB);
    assert_eq!((fits.room, fits.kv_units), (70 * MIB, 0));

    // With no reserve, the 10 MiB the quota's room lacks are five units of 2 MiB.
    let lacks = UpdateRoom::of([0; 16], 40 * MIB, (&room, 0), 2 * MIB);
    assert_eq!((lacks.room, lacks.kv_units), (30 * MIB, 5));

    // A device with less free than the reserve holds the update to what it has.
    let tight = Room {
        free: 50 * MIB,
        ..room
    };
    let bounded = UpdateRoom::of([0; 16], 60 * MIB, (&tight, 40 * MIB), 2 * MIB);
    assert_eq!((bounded.room, bounded.kv_units), (50 * MIB, 5));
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

/// A warm rank keeps the segments its quota holds beside its warm process: it gives back the
/// fewest of its own at the tail whose bytes cover the excess, and never a segment another
/// epoch created, whose storage stays that epoch's and frees nothing of the quota.
#[test]
fn a_warm_rank_gives_back_the_fewest_tail_segments_that_cover_its_excess() {
    const UNIT: u64 = 1 << 20;
    let segment = 16 * UNIT;

    // Nothing past the limit: every held segment stays.
    assert_eq!(kept_beside(&table(3), UNIT, 1, 0), 3);
    // A byte past the limit takes a whole segment back, and a segment's bytes exactly one.
    assert_eq!(kept_beside(&table(3), UNIT, 1, 1), 2);
    assert_eq!(kept_beside(&table(3), UNIT, 1, segment), 2);
    assert_eq!(kept_beside(&table(3), UNIT, 1, segment + 1), 1);
    // A segment given back already is not given back again.
    assert_eq!(kept_beside(&table(2), UNIT, 1, segment + 1), 0);
    // Segments another epoch created stay, whatever the excess.
    assert_eq!(kept_beside(&table(3), UNIT, 2, 3 * segment), 3);
}

/// What a warm rank can give back of its own before it asks the serving epoch for room: the
/// segments it created past the first it serves from, from the tail to the first another
/// epoch created, and none it gave back already.
#[test]
fn a_warm_rank_counts_its_own_tail_segments_past_the_first() {
    const UNIT: u64 = 1 << 20;
    let segment = 16 * UNIT;

    assert_eq!(own_tail_bytes(&table(3), UNIT, 1, 0), 2 * segment);
    assert_eq!(own_tail_bytes(&table(1), UNIT, 1, 0), 0);
    assert_eq!(own_tail_bytes(&table(0), UNIT, 1, 0), 0);
    // Another epoch's segments stay that epoch's storage.
    assert_eq!(own_tail_bytes(&table(3), UNIT, 2, 0), 0);
    let mut mixed = table(3);
    mixed.segments[1].epoch = 2;
    assert_eq!(own_tail_bytes(&mixed, UNIT, 1, 0), segment);

    // Hybrid stateful models whose single-request working state spans multiple segments protect
    // those leading segments so `ask_warm_room` asks the serving epoch instead of shrinking below
    // one runnable request.
    assert_eq!(own_tail_bytes(&table(3), UNIT, 1, 17), segment);
    assert_eq!(own_tail_bytes(&table(3), UNIT, 1, 33), 0);
}

/// The ranks of a region keep, once warm, the fewest segments any of them, a peer's included,
/// holds beside its warm process; a peer whose ranks split no plane states none.
#[test]
fn a_warm_region_keeps_the_fewest_segments_any_rank_holds_beside_its_process() {
    const PREFILL: GroupId = GroupId(0);
    const DECODE: GroupId = GroupId(1);
    let kept = |kept: Option<u32>| {
        move |operation: &DataOperation| match operation {
            DataOperation::WarmSegments { .. } => OperatedReply::Count(kept),
            other => panic!("the peer was sent {other:?}"),
        }
    };

    let operated = over(
        vec![
            peer(1, vec![PREFILL], kept(None)),
            peer(2, vec![PREFILL, DECODE], kept(Some(40))),
            peer(3, vec![DECODE], kept(Some(38))),
        ],
        |binding| {
            assert_eq!(binding.warm_segments(&[PREFILL], 0).unwrap(), Some(40));
            assert_eq!(binding.warm_segments(&[DECODE], 0).unwrap(), Some(38));
        },
    );

    // Each region asked only the peers that hold its ranks.
    let asked: Vec<usize> = operated.iter().map(Vec::len).collect();
    assert_eq!(asked, [1, 2, 1]);
}

#[test]
fn the_segments_that_fit_are_the_fewest_any_rank_a_peer_s_included_has_room_for() {
    const PREFILL: GroupId = GroupId(0);
    const DECODE: GroupId = GroupId(1);
    let fitting = |fits: Option<u32>| {
        move |operation: &DataOperation| match operation {
            DataOperation::FittingSegments { .. } => OperatedReply::Count(fits),
            other => panic!("the peer was sent {other:?}"),
        }
    };

    let operated = over(
        vec![
            // A peer of the prefill group whose ranks split no plane states none.
            peer(1, vec![PREFILL], fitting(None)),
            peer(2, vec![PREFILL, DECODE], fitting(Some(3))),
            // A peer of the decode group alone has no room, which binds no prefill rank.
            peer(3, vec![DECODE], fitting(Some(0))),
        ],
        |binding| {
            assert_eq!(binding.fitting_segments(&[PREFILL], 0).unwrap(), 3);
            assert_eq!(binding.fitting_segments(&[DECODE], 0).unwrap(), 0);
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
            DataOperation::CreateSegments {
                count: Some(count), ..
            } => {
                let held = if behind && *count == 1 { 2 } else { *count };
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
fn a_preparation_reports_what_peers_ranks_did_not_compare_once_the_shadow_pass_ended() {
    const GENERATION: u64 = 3;
    let entry = "operator `softmax` is new in generation 3".to_owned();
    // A peer's preparation responds once it ended; what its ranks could not compare, the shadow
    // batches that reached them included, it states when asked.
    let response = {
        let entry = entry.clone();
        move |operation: &DataOperation| match operation {
            DataOperation::Prepared {
                generation: GENERATION,
            } => OperatedReply::Changed(Vec::new()),
            DataOperation::Uncompared => OperatedReply::Uncompared(vec![entry.clone()]),
            other => panic!("the peer was sent {other:?}"),
        }
    };

    let operated = over(
        vec![
            peer(1, vec![GroupId(0)], response.clone()),
            peer(2, vec![GroupId(1)], response),
        ],
        |binding| {
            // An update that replaced an operator: every peer's ranks are asked once the pass
            // ended, and each entry is reported once.
            let changed = ["softmax".to_owned()];
            let uncompared =
                generation::compare(&[], &[], binding, GENERATION, &changed, LONG, None).unwrap();
            assert_eq!(uncompared, [entry.as_str()]);

            // An update that replaced none compares nothing.
            let none = generation::compare(&[], &[], binding, GENERATION, &[], LONG, None).unwrap();
            assert!(none.is_empty());
        },
    );

    // Each peer held the generation before any shadow batch, and was asked what its ranks did
    // not compare only after the pass.
    let prepared = DataOperation::Prepared {
        generation: GENERATION,
    };
    let asked = vec![prepared.clone(), DataOperation::Uncompared, prepared];
    assert_eq!(operated, [asked.clone(), asked]);
}

/// A function a peer's preparation found changed on its ranks is compared, though the scheduler
/// node's own ranks changed none: the shadow pass runs, and what the peers could not compare is
/// asked once it ended.
#[test]
fn a_function_a_peer_s_preparation_changed_is_compared() {
    const GENERATION: u64 = 4;
    let entry = "the changed functions in bucket decode: no paired step".to_owned();
    let response = {
        let entry = entry.clone();
        move |operation: &DataOperation| match operation {
            DataOperation::Prepared {
                generation: GENERATION,
            } => OperatedReply::Changed(vec!["gemm/bf16".to_owned()]),
            DataOperation::Uncompared => OperatedReply::Uncompared(vec![entry.clone()]),
            other => panic!("the peer was sent {other:?}"),
        }
    };

    let operated = over(vec![peer(1, vec![GroupId(0)], response)], |binding| {
        let uncompared =
            generation::compare(&[], &[], binding, GENERATION, &[], LONG, None).unwrap();
        assert_eq!(uncompared, [entry.as_str()]);
    });

    let prepared = DataOperation::Prepared {
        generation: GENERATION,
    };
    assert_eq!(operated, [vec![prepared, DataOperation::Uncompared]]);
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
