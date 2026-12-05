//! The host tiers' share of the host's memory: which host regions keep their parts when no
//! session names them, and which retire, as the sessions and their buffer pool decide it. The
//! host's memory is the room each case states ([`Sessions::fit_host_tiers`]); the parts are
//! numbers, of storages the main loop would hold. Which pool table entries nothing live holds
//! after an exec takes the pools over, as the sessions decide it from what the ledger records.

use storage::ServerSettings;
use storage::protocol::Segment;
use storage::runtime::{Class, Context, Group, GroupId, Medium, Open, Region, VERSIONS};

use std::sync::{Arc, Mutex};

use super::super::holders::{SegmentHolders, SegmentIndex};
use super::{Engine, Sessions, StorageId};

const DEPLOYMENT: &str = "deployment";

/// The bytes one part of a unit of each layout's host region holds.
const PART: u64 = 16;

/// The units of each layout's host region.
const UNITS: u32 = 4;

/// What the two parts of one host region take on the host.
const REGION: u64 = 2 * PART * UNITS as u64;

/// The layout of epoch `epoch`, whose one group copies its KV pages with the host region `host`:
/// its arena and slot rows are its own, its host region of [`UNITS`] units in two parts of
/// [`PART`] bytes is named by its page layout, as an engine names it.
fn layout(epoch: u64, host: &str) -> Open {
    let region = |name: String, tier, (unit_bytes, part_bytes), reserved, units| Region {
        space: name.clone(),
        name,
        tier,
        unit_bytes,
        part_bytes,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: String::new(),
    };
    Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch,
        trial: false,
        regions: vec![
            region(format!("units {epoch}"), Medium::Device, (64, 64), 0, 4),
            region(format!("rows {epoch}"), Medium::Device, (8, 8), 1, 2),
            region(host.to_owned(), Medium::Host, (2 * PART, PART), 0, UNITS),
        ],
        classes: vec![Class {
            units: 1,
            host: Some((2, 1)),
            tensors: [0; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 64 }),
            pages: vec![(64, 64)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: format!("gpu {epoch}"),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    }
}

/// Opens the session of epoch `epoch` over `host`, whose ranks take both parts of the region if
/// no session took them before, the storages numbered from `10 × epoch`. Returns its engine.
fn open(sessions: &mut Sessions, epoch: u64, host: &str) -> Engine {
    sessions
        .open_pool(1, (DEPLOYMENT, epoch, epoch), &layout(epoch, host))
        .unwrap();
    for part in 0..2 {
        match sessions
            .check_host_part(DEPLOYMENT, (host, part), PART)
            .unwrap()
        {
            Ok(_) => {}
            Err(limit) => {
                assert_eq!(limit, UNITS);
                let storage: StorageId = 10 * epoch + u64::from(part);
                sessions.insert_host_part(DEPLOYMENT, (host, part), storage, PART);
            }
        }
    }
    (DEPLOYMENT.to_owned(), epoch, epoch)
}

/// The storages `fit_host_tiers` released, in order.
fn storages(released: Vec<(StorageId, u64)>) -> Vec<StorageId> {
    released.into_iter().map(|(storage, _)| storage).collect()
}

/// Within the host tiers' share, a host region no session names keeps its parts, and a session
/// of its layout that opens later, as after a stop and a start of the same packages, takes them.
#[test]
fn an_unnamed_host_region_keeps_its_parts_while_the_tiers_fit_their_share() {
    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let first = open(&mut sessions, 1, "host a");
    open(&mut sessions, 2, "host b");
    sessions.close_engine(&first);

    // Both regions fit half the room.
    assert_eq!(
        storages(sessions.fit_host_tiers(0, 4 * REGION)),
        Vec::<u64>::new()
    );
    assert_eq!(
        sessions.unnamed,
        vec![(DEPLOYMENT.to_owned(), "host a".to_owned())]
    );

    // A later session of the first layout names the region again and finds its parts.
    open(&mut sessions, 3, "host a");
    assert!(sessions.unnamed.is_empty());
    assert_eq!(
        sessions
            .check_host_part(DEPLOYMENT, ("host a", 0), PART)
            .unwrap(),
        Ok((UNITS, 10))
    );
    // A region every session names stays whatever the room.
    assert_eq!(storages(sessions.fit_host_tiers(0, 0)), Vec::<u64>::new());
}

/// Beyond their share, the host tiers retire the host region unnamed longest first, and no more
/// of them than the share needs; a region a session names stays. A retired region's parts are
/// released, and a session that names it again creates them anew.
#[test]
fn the_tiers_beyond_their_share_retire_the_oldest_unnamed_region_and_keep_a_named_one() {
    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let first = open(&mut sessions, 1, "host a");
    let second = open(&mut sessions, 2, "host b");
    // A third layout's session, which names a region of its own, and stays open.
    open(&mut sessions, 3, "host c");
    sessions.close_engine(&first);
    sessions.close_engine(&second);

    // The three regions outgrow a share one region short of them: the first layout's retires.
    let room = 2 * (3 * REGION - 1);
    assert_eq!(storages(sessions.fit_host_tiers(0, room)), vec![10, 11]);
    assert_eq!(
        sessions.unnamed,
        vec![(DEPLOYMENT.to_owned(), "host b".to_owned())]
    );

    // A part the third layout adds beyond a share of two regions retires the second layout's.
    assert_eq!(
        storages(sessions.fit_host_tiers(REGION, 2 * 2 * REGION)),
        vec![20, 21]
    );
    // Nothing is left to retire: the third layout's region is named.
    assert_eq!(
        storages(sessions.fit_host_tiers(REGION, 0)),
        Vec::<u64>::new()
    );
    assert!(
        sessions
            .check_host_part(DEPLOYMENT, ("host c", 0), PART)
            .unwrap()
            .is_ok()
    );

    // The first layout's region, named again, has parts to create.
    open(&mut sessions, 4, "host a");
    assert_eq!(
        sessions
            .check_host_part(DEPLOYMENT, ("host a", 0), PART)
            .unwrap(),
        Ok((UNITS, 40))
    );
}

/// The layout of the pool takeover case below: its arena's units are the ranks' segments, which
/// the head grants once its ranks created them, so the session asks for none of them.
fn segmented_layout() -> Open {
    let mut open = layout(1, "host");
    open.regions[0].units = 0;
    open.regions[0].limit = 8;
    open
}

/// The segment `ordinal` of epoch 1's numbering.
fn segment(ordinal: u32) -> Segment {
    Segment { epoch: 1, ordinal }
}

/// What the server's ledger records as holding the memory of the pool tables of the
/// deployment the ledger numbers `deployment`: epoch 1 is live and holds storage for `held`.
fn held_by_epoch_1(deployment: u32, held: &[u32]) -> SegmentHolders {
    let mut index = SegmentIndex::default();
    for &ordinal in held {
        index.add(deployment, segment(ordinal), &[1]);
    }
    SegmentHolders::new([1].into(), deployment, Arc::new(Mutex::new(index)))
}

/// A Storage Server whose predecessor image recorded no granters takes over two pools: one of a
/// deployment whose ranks lie on another host, whose segments this host's ledger never held, and
/// one of a deployment whose ranks lie here, of which an engine that ended left one entry behind.
/// The first pool's entries stay, held for all this host can tell; the second's orphan leaves
/// while the entry its live epoch holds stays.
#[test]
fn a_takeover_without_granters_reclaims_only_entries_whose_storage_this_host_sees() {
    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let (remote, local) = ("remote", "local");
    let region = "units 1";
    for (id, deployment) in [(1, remote), (2, local)] {
        sessions
            .open_pool(id, (deployment, 1, 1), &segmented_layout())
            .unwrap();
    }

    // Both heads grant two segments; only the local deployment's are this host's storage.
    for (id, deployment, holders) in [
        (1, remote, held_by_epoch_1(1, &[])),
        (2, local, held_by_epoch_1(2, &[0, 1])),
    ] {
        let run = vec![(segment(0), 4), (segment(1), 4)];
        sessions
            .grant(id, (deployment, 1), region, (0, run), holders)
            .unwrap();
    }

    // The next image takes the pools over from a predecessor that recorded no granters.
    let (mut handoff, queues) = sessions.hand_over().unwrap();
    handoff.granters.clear();
    handoff.seen.clear();
    let mut sessions = Sessions::resume(
        handoff,
        crate::buffer_pool::FORMATS.newest(),
        queues,
        &ServerSettings::default(),
    )
    .unwrap();

    // This host's ledger holds none of the remote deployment's storage, and only the local
    // deployment's first segment: the local engine's second segment ended without its withdrawal.
    sessions.reclaim(remote, held_by_epoch_1(1, &[]));
    sessions.reclaim(local, held_by_epoch_1(2, &[0]));

    for ordinal in [1, 0] {
        sessions
            .withdraw(1, (remote, 1), region, segment(ordinal))
            .unwrap();
    }
    let refusal = sessions
        .withdraw(2, (local, 1), region, segment(1))
        .err()
        .map(|(_, message)| message);
    assert!(
        refusal
            .as_deref()
            .is_some_and(|message| message.ends_with("segment 1/1 is not in the table")),
        "the orphan stayed: {refusal:?}"
    );
    sessions
        .withdraw(2, (local, 1), region, segment(0))
        .unwrap();
}
