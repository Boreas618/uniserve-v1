//! Which host regions keep their parts when no session names them, and which retire when new
//! host storage is short of what the host admits, by the shortfall each case states
//! ([`Sessions::make_host_room`]); the parts are numbers, of storages the main loop would hold.
//! Which pool table entries nothing live holds, as the sessions decide it from what the ledger
//! records.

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

/// Daemons on either side of an update exchange named MessagePack
/// records. A peer that does not track reservations still needs every
/// region name and the limits of its backing memory on rollback.
#[test]
fn host_attachments_survive_handover_in_both_directions() {
    use super::{EngineSession, HostRegionRecord};
    use service::msgpack::{decode_lenient, encode};

    #[derive(serde::Deserialize)]
    struct Names {
        host_regions: Vec<String>,
    }

    #[derive(serde::Deserialize)]
    struct Capacity {
        limit: u32,
        unit_bytes: u64,
    }

    let session = serde_json::json!({
        "pool": 1,
        "version": null,
        "lifecycle": "Closing",
        "host_regions": ["kv"],
        "remote_parts": [],
    });
    let region = serde_json::json!({
        "limit": UNITS,
        "unit_bytes": 2 * PART,
        "part_bytes": PART,
        "retiring": false,
        "parts": {},
    });
    let head: EngineSession = decode_lenient(&encode(&session).unwrap()).unwrap();
    let mut host: HostRegionRecord = decode_lenient(&encode(&region).unwrap()).unwrap();
    assert!(host.reservations.is_empty());
    host.reservations.insert(head.pool, UNITS);

    let names: Names = decode_lenient(&encode(&head).unwrap()).unwrap();
    let capacity: Capacity = decode_lenient(&encode(&host).unwrap()).unwrap();
    assert_eq!(names.host_regions, ["kv"]);
    assert_eq!((capacity.limit, capacity.unit_bytes), (UNITS, 2 * PART));
}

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

/// The storages `make_host_room` released, in order, with the bytes it reported returned.
fn storages(made: (Vec<(StorageId, u64)>, u64)) -> (Vec<StorageId>, u64) {
    let (released, returned) = made;
    (
        released.into_iter().map(|(storage, _)| storage).collect(),
        returned,
    )
}

/// A host region no session names keeps its parts while no new host storage is short of what
/// the host admits, and a session of its layout that opens later, as after a stop and a start of
/// the same packages, takes them. A region a session names never retires, whatever the shortfall.
#[test]
fn an_unnamed_host_region_keeps_its_parts_until_new_storage_needs_its_memory() {
    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let first = open(&mut sessions, 1, "host a");
    open(&mut sessions, 2, "host b");
    sessions.close_engine(&first);

    // The unnamed region would return its parts' bytes; no shortfall retires it.
    assert_eq!(sessions.unnamed_bytes(), REGION);
    assert_eq!(storages(sessions.make_host_room(0)), (Vec::new(), 0));
    assert_eq!(
        sessions.persistent.unnamed_host_regions,
        vec![(DEPLOYMENT.to_owned(), "host a".to_owned())]
    );

    // A later session of the first layout names the region again and finds its parts.
    open(&mut sessions, 3, "host a");
    assert!(sessions.persistent.unnamed_host_regions.is_empty());
    assert_eq!(sessions.unnamed_bytes(), 0);
    assert_eq!(
        sessions
            .check_host_part(DEPLOYMENT, ("host a", 0), PART)
            .unwrap(),
        Ok((UNITS, 10))
    );
    // Every region is named: none retires, and none returns a byte.
    assert_eq!(storages(sessions.make_host_room(u64::MAX)), (Vec::new(), 0));
}

/// A shortfall retires the host regions unnamed longest first, exactly as many as the bytes
/// they return need to cover it; a region a session names stays. A shortfall that every unnamed
/// region together cannot cover retires none of them. A retired region's parts are released,
/// and a session that names it again creates them anew.
#[test]
fn a_shortfall_retires_the_oldest_unnamed_regions_that_cover_it_and_keeps_a_named_one() {
    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let first = open(&mut sessions, 1, "host a");
    let second = open(&mut sessions, 2, "host b");
    // A third layout's session, which names a region of its own, and stays open.
    open(&mut sessions, 3, "host c");
    let fourth = open(&mut sessions, 4, "host d");
    sessions.close_engine(&first);
    sessions.close_engine(&second);
    sessions.close_engine(&fourth);

    // Three regions and a byte short: the three unnamed regions cannot cover it, as the third
    // layout's region is named, so none retires and each keeps its parts.
    assert_eq!(sessions.unnamed_bytes(), 3 * REGION);
    assert_eq!(
        storages(sessions.make_host_room(3 * REGION + 1)),
        (Vec::new(), 3 * REGION)
    );
    assert_eq!(sessions.persistent.unnamed_host_regions.len(), 3);

    // A byte short: the first layout's region, unnamed longest, covers it alone.
    assert_eq!(storages(sessions.make_host_room(1)), (vec![10, 11], REGION));
    assert_eq!(
        sessions.persistent.unnamed_host_regions,
        vec![
            (DEPLOYMENT.to_owned(), "host b".to_owned()),
            (DEPLOYMENT.to_owned(), "host d".to_owned()),
        ]
    );

    // A region and a byte short: the second and fourth layouts' regions retire together.
    // Nothing is left to retire.
    assert_eq!(
        storages(sessions.make_host_room(REGION + 1)),
        (vec![20, 21, 40, 41], 2 * REGION)
    );
    assert!(sessions.persistent.unnamed_host_regions.is_empty());
    assert_eq!(sessions.unnamed_bytes(), 0);
    assert_eq!(storages(sessions.make_host_room(1)), (Vec::new(), 0));
    assert!(
        sessions
            .check_host_part(DEPLOYMENT, ("host c", 0), PART)
            .unwrap()
            .is_ok()
    );

    // The first layout's region, named again, has its parts created anew.
    open(&mut sessions, 5, "host a");
    assert_eq!(
        sessions
            .check_host_part(DEPLOYMENT, ("host a", 0), PART)
            .unwrap(),
        Ok((UNITS, 50))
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
/// deployment the ledger numbers `deployment`: epoch `epoch` is live and holds storage for
/// `held`.
fn held_by(epoch: u64, deployment: u32, held: &[u32]) -> SegmentHolders {
    let mut index = SegmentIndex::default();
    for &ordinal in held {
        index.add(deployment, segment(ordinal), &[epoch]);
    }
    SegmentHolders::new([epoch].into(), deployment, Arc::new(Mutex::new(index)))
}

/// Two deployments' pools, each with two segments epoch 1 granted, once epoch 1 retired and
/// epoch 2 serves: one of a deployment whose ranks lie on another host, whose segments this
/// host's ledger never held, and one of a deployment whose ranks lie here, whose epoch 2 holds
/// only the first segment. The first pool's entries stay, held for all this host can tell; the
/// second's orphan leaves while the entry its live epoch holds stays.
#[test]
fn reclaiming_withdraws_only_entries_whose_storage_this_host_sees() {
    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let (remote, local) = ("remote", "local");
    let region = "units 1";
    for (id, deployment) in [(1, remote), (2, local)] {
        sessions
            .open_pool(id, (deployment, 1, 1), &segmented_layout())
            .unwrap();
    }

    let await_pool_reply = |sessions: &mut Sessions, expected_req: u64| -> super::Response {
        let calibration = std::sync::Arc::new(super::CopyCosts::default());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            for notice in sessions.take_notices() {
                if let Some(super::Dispatch::PoolReply {
                    request, response, ..
                }) = sessions.prepare_notice(notice, false, &calibration, None)
                {
                    sessions.note_pool_query_finished();
                    assert_eq!(request, expected_req);
                    return response;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("timed out waiting for PoolReply for request {expected_req}");
    };

    // Both heads grant two segments; only the local deployment's are this host's storage.
    let mut next_req = 1_u64;
    for (id, deployment, holders) in [
        (1, remote, held_by(1, 1, &[])),
        (2, local, held_by(1, 2, &[0, 1])),
    ] {
        let run = vec![(segment(0), 4), (segment(1), 4)];
        let req = next_req;
        next_req += 1;
        assert!(matches!(
            sessions
                .grant((id, req), (deployment, 1), region, (0, run), holders)
                .unwrap(),
            super::Handling::Held
        ));
        assert!(matches!(
            await_pool_reply(&mut sessions, req),
            super::Response::Granted
        ));
    }

    // Epoch 1 retired. This host's ledger holds none of the remote deployment's storage, and
    // only the local deployment's first segment, for epoch 2: the local engine's second segment
    // ended without its withdrawal.
    sessions.reclaim(remote, held_by(2, 1, &[]));
    // The last segment is live. Dropping its predecessor would leave a table starting at unit four.
    sessions.reclaim(local, held_by(2, 2, &[1]));
    let req = next_req;
    next_req += 1;
    assert!(matches!(
        sessions.segments((2, req), (local, 1), region).unwrap(),
        super::Handling::Held
    ));
    let super::Response::Segments { segments, .. } = await_pool_reply(&mut sessions, req) else {
        panic!("reading the local region should return its segment table");
    };
    assert_eq!(segments, [(segment(0), 0, 4), (segment(1), 4, 4)]);

    sessions.reclaim(local, held_by(2, 2, &[0]));

    for ordinal in [1, 0] {
        let req = next_req;
        next_req += 1;
        assert!(matches!(
            sessions
                .withdraw((1, req), (remote, 1), region, segment(ordinal))
                .unwrap(),
            super::Handling::Held
        ));
        assert!(matches!(
            await_pool_reply(&mut sessions, req),
            super::Response::Withdrawn
        ));
    }
    let req = next_req;
    next_req += 1;
    assert!(matches!(
        sessions.segments((2, req), (local, 1), region).unwrap(),
        super::Handling::Held
    ));
    let super::Response::Segments { segments, .. } = await_pool_reply(&mut sessions, req) else {
        panic!("reading the local region should return its segment table");
    };
    assert_eq!(segments, [(segment(0), 0, 4)]);
    let req = next_req;
    assert!(matches!(
        sessions
            .withdraw((2, req), (local, 1), region, segment(0))
            .unwrap(),
        super::Handling::Held
    ));
    assert!(matches!(
        await_pool_reply(&mut sessions, req),
        super::Response::Withdrawn
    ));
    assert!(sessions.prove_empty().is_some());
}

/// Two live epochs that share a device region and memory name (such as dual-arena `kv_rw` on a
/// same-layout update) keep distinct per-epoch placements: epoch 2 placing its own `MutableArena`
/// runs never overwrites epoch 1's, closing epoch 1 clears only epoch 1's device placements, and
/// shared host-region placements stay intact for epoch 2.
#[test]
fn device_places_are_scoped_per_epoch_while_host_places_are_shared() {
    use storage::Location;
    use storage::protocol::{Key, UnitRun};

    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let shared_region = "kv 0 shared";
    let memory = "host/0";
    let host = "host kv";

    let mut open_epoch = |epoch: u64| {
        let mut spec = layout(epoch, host);
        spec.regions[0].name = shared_region.to_owned();
        spec.regions[0].space = shared_region.to_owned();
        spec.groups[0].memory = memory.to_owned();
        sessions
            .open_pool(epoch, (DEPLOYMENT, epoch, epoch), &spec)
            .unwrap();
        if sessions
            .check_host_part(DEPLOYMENT, (host, 0), PART)
            .unwrap()
            .is_err()
        {
            sessions.insert_host_part(DEPLOYMENT, (host, 0), 100, PART);
        }
        (DEPLOYMENT.to_owned(), epoch, epoch)
    };

    let engine1 = open_epoch(1);
    let engine2 = open_epoch(2);

    let run = |tag: u8| UnitRun {
        field: "arena/0".to_owned(),
        key: Key([tag; 32]),
        location: Location::Device { gpu: [tag; 16] },
        first: 0,
        count: 4,
        offset: 0,
        bytes: 64,
    };

    sessions
        .place((DEPLOYMENT, 1), (shared_region, memory, 0), &[run(1)], None)
        .unwrap();
    sessions
        .place((DEPLOYMENT, 1), (host, "node-a", 0), &[], None)
        .unwrap();
    sessions
        .place((DEPLOYMENT, 2), (shared_region, memory, 0), &[run(2)], None)
        .unwrap();

    assert_eq!(
        sessions
            .ranks(DEPLOYMENT, Some(1), shared_region, memory)
            .get(&0)
            .map(|r| r.runs[0].key),
        Some(Key([1; 32]))
    );
    assert_eq!(
        sessions
            .ranks(DEPLOYMENT, Some(2), shared_region, memory)
            .get(&0)
            .map(|r| r.runs[0].key),
        Some(Key([2; 32]))
    );

    // Closing epoch 1 clears epoch 1's device placement while leaving epoch 2's device placement
    // and the shared host-region placement untouched.
    sessions.close_engine(&engine1);
    assert!(
        sessions
            .ranks(DEPLOYMENT, Some(1), shared_region, memory)
            .is_empty()
    );
    assert_eq!(
        sessions
            .ranks(DEPLOYMENT, Some(2), shared_region, memory)
            .get(&0)
            .map(|r| r.runs[0].key),
        Some(Key([2; 32]))
    );
    let (_, host_parts) = sessions.parts_at(DEPLOYMENT, None, host, &[("node-a".to_owned(), 0)]);
    assert_eq!(host_parts.len(), 1);

    sessions.close_engine(&engine2);
    assert!(
        sessions
            .ranks(DEPLOYMENT, Some(2), shared_region, memory)
            .is_empty()
    );
}

#[test]
fn reserve_host_admits_declared_local_bytes_before_host_parts_exist() {
    use super::HostReservation;
    use ::storage::protocol::HOST_RESERVATIONS;
    use ::storage::runtime::HostAttachment;

    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let mut initial = layout(1, "device");
    initial.regions.pop();
    initial.classes[0].host = None;
    let client = 99u64;
    sessions
        .open_pool(client, (DEPLOYMENT, 1, 1), &initial)
        .unwrap();

    // Attach a switch-time host region with 4 rank parts (unit_bytes = 4 * PART) before any rank
    // calls `Request::HostPart` (`record.parts` is still empty).
    let unit_bytes = 4 * PART;
    let attach = HostAttachment {
        region: Region {
            space: "host-switch".to_owned(),
            name: "host-switch".to_owned(),
            tier: Medium::Host,
            units: 0,
            limit: 64,
            reserved: 0,
            unit_bytes,
            part_bytes: PART,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: vec![(GroupId(0), vec![(0, vec![("node-a".to_owned(), 0)])])],
    };
    sessions
        .attach_host(client, (DEPLOYMENT, 1), &attach, HOST_RESERVATIONS)
        .unwrap();

    // First `reserve_host` with `record.parts.is_empty()` must demand exact bytes for all 4 local
    // parts rather than 0 bytes.
    let res = sessions
        .reserve_host(client, (DEPLOYMENT, 1), ("host-switch", 10, 64), None)
        .unwrap();
    match res {
        HostReservation::Grows { units, bytes } => {
            assert_eq!(units, 10);
            assert_eq!(bytes, 10 * unit_bytes);
        }
        HostReservation::Reserved(_) => {
            panic!("expected Grows(10, {}), got Reserved", 10 * unit_bytes)
        }
    }

    // When 2 of the 4 parts live on a remote host, `reserve_host` must demand only the 2 local
    // parts' bytes on this host.
    let engine_key = (DEPLOYMENT.to_owned(), 1u64, 1u64);
    let session = sessions.persistent.engines.get_mut(&engine_key).unwrap();
    session.remote_parts.insert((2, "peer-b:41001".to_owned()));
    session.remote_parts.insert((3, "peer-b:41001".to_owned()));
    let res_multi = sessions
        .reserve_host(client, (DEPLOYMENT, 1), ("host-switch", 10, 64), None)
        .unwrap();
    match res_multi {
        HostReservation::Grows { units, bytes } => {
            assert_eq!(units, 10);
            assert_eq!(bytes, 10 * (2 * PART));
        }
        HostReservation::Reserved(_) => {
            panic!("expected Grows(10, {}), got Reserved", 10 * (2 * PART))
        }
    }
}

/// Regression for `#1282` (`S7` `handover.rs:2723` `the host lacks 1310720 bytes` TOCTOU race):
/// when a concurrent reservation/store consumes an unreserved free host unit between pass 1
/// (`admitted = None`) and pass 2 (`admitted = Some(lacking_1)`), `reserve_host` must return a
/// strictly larger `HostReservation::Grows { units: lacking_2, .. }` (as long as
/// `lacking_2 <= in_range`) rather than spuriously failing with `Response::HostShort`, so
/// `dispatch.rs` admits the monotonic increase and grants the reservation cleanly.
#[test]
fn reserve_host_re_admits_when_unreserved_units_shrink_between_passes() {
    use super::{Handling, HostReservation};
    use ::storage::protocol::{HOST_RESERVATIONS, Response};
    use ::storage::runtime::HostAttachment;

    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let mut initial = layout(1, "device");
    initial.regions.pop();
    initial.classes[0].host = None;
    let client = 100u64;
    sessions
        .open_pool(client, (DEPLOYMENT, 1, 1), &initial)
        .unwrap();

    // Attach a switch-time host region (`limit = 64`), then grow & release 5 units so the pool
    // holds 5 active free unreserved units.
    let attach = HostAttachment {
        region: Region {
            space: "host-toctou".to_owned(),
            name: "host-toctou".to_owned(),
            tier: Medium::Host,
            units: 0,
            limit: 64,
            reserved: 0,
            unit_bytes: PART,
            part_bytes: PART,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: vec![(GroupId(0), vec![(0, vec![("node-a".to_owned(), 0)])])],
    };
    sessions
        .attach_host(client, (DEPLOYMENT, 1), &attach, HOST_RESERVATIONS)
        .unwrap();
    let seed = sessions
        .reserve_host(client, (DEPLOYMENT, 1), ("host-toctou", 5, 64), Some(5))
        .unwrap();
    let seed_id = match seed {
        HostReservation::Reserved(Handling::Response(
            Response::HostReserved {
                reservation,
                units: 5,
            },
            _,
        )) => reservation,
        _ => panic!("expected seed HostReserved(units=5)"),
    };
    sessions
        .end_reservation(client, (DEPLOYMENT, 1), seed_id)
        .unwrap();

    // Pass 1 (`admitted = None`): asking for 10 units with 5 unreserved -> needs `lacking = 5`.
    let pass1 = sessions
        .reserve_host(client, (DEPLOYMENT, 1), ("host-toctou", 10, 64), None)
        .unwrap();
    let lacking_1 = match pass1 {
        HostReservation::Grows { units, bytes } => {
            assert_eq!(units, 5);
            assert_eq!(bytes, 5 * PART);
            units
        }
        HostReservation::Reserved(_) => panic!("expected Grows(5), got Reserved"),
    };

    // Concurrent consumer takes 1 of the 5 free unreserved units before pass 2 runs.
    let concurrent = sessions
        .reserve_host(client, (DEPLOYMENT, 1), ("host-toctou", 1, 64), None)
        .unwrap();
    assert!(matches!(
        concurrent,
        HostReservation::Reserved(Handling::Response(Response::HostReserved { .. }, _))
    ));

    // Pass 2 (`admitted = Some(5)`): only 4 unreserved remain (`lacking = 6 > 5`, still `<= 59`
    // in_range). Must ask to re-admit `Grows(6)` instead of returning `HostShort(1)`.
    let pass2 = sessions
        .reserve_host(
            client,
            (DEPLOYMENT, 1),
            ("host-toctou", 10, 64),
            Some(lacking_1),
        )
        .unwrap();
    let lacking_2 = match pass2 {
        HostReservation::Grows { units, bytes } => {
            assert_eq!(units, 6);
            assert_eq!(bytes, 6 * PART);
            units
        }
        HostReservation::Reserved(_) => {
            panic!("concurrent 1-unit shrink within range must re-admit Grows(6), not HostShort")
        }
    };

    // Pass 3 (`admitted = Some(6)`): grows by 6 (to 11 active units) and grants the reservation.
    let pass3 = sessions
        .reserve_host(
            client,
            (DEPLOYMENT, 1),
            ("host-toctou", 10, 64),
            Some(lacking_2),
        )
        .unwrap();
    match pass3 {
        HostReservation::Reserved(Handling::Response(Response::HostReserved { units, .. }, _)) => {
            assert_eq!(units, 11)
        }
        _ => panic!("expected HostReserved(units=11)"),
    }
}

/// A lend transferred to the session that imports it is read after its lender's epoch closed:
/// the transfer records the lender's ranks of the host region its blocks lie in, as the lender's
/// arena describes their pages, and those ranks stay once the lender's places are gone. The
/// record ends when the importing session closes, and a handover carries it, an empty table
/// leaving nothing a predecessor reads.
#[test]
fn a_transferred_lend_keeps_its_lenders_host_layout_until_its_importer_closes() {
    use service::msgpack::{decode_lenient, encode};
    use storage::Location;
    use storage::protocol::{ArenaClass, ArenaPage, Key, UnitLayout, UnitRun};
    use storage::runtime::OwnerId;

    use super::{SessionsState, polling};

    let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
    let host = "switch kv";
    let lender = open(&mut sessions, 1, host);
    let importer = open(&mut sessions, 2, host);
    let pool = |sessions: &Sessions, engine: &Engine| sessions.persistent.engines[engine].pool;
    let (lending, importing) = (pool(&sessions, &lender), pool(&sessions, &importer));

    // The lender's arena describes the pages of class 0: one page of 64 bytes a block of 64
    // positions.
    let class = ArenaClass {
        class: 0,
        positions: 64,
        pages: vec![ArenaPage {
            bytes: 64,
            parts: Vec::new(),
        }],
        scales: Vec::new(),
    };
    let arena = UnitRun {
        field: "arena/0".to_owned(),
        key: Key([1; 32]),
        location: Location::Device { gpu: [1; 16] },
        first: 0,
        count: 4,
        offset: 0,
        bytes: 64,
    };
    let layout = UnitLayout {
        paged: vec![class.clone()],
    };
    sessions
        .place(
            (DEPLOYMENT, 1),
            ("units 1", "gpu 1", 0),
            &[arena],
            Some(layout),
        )
        .unwrap();

    let lend = polling::Transferred {
        lender: lending,
        owner: OwnerId(5),
        importer: importing,
        memory: Some("gpu 1".to_owned()),
        hosted: vec![(host.to_owned(), 0)],
    };
    sessions.record_transferred(DEPLOYMENT, 1, std::slice::from_ref(&lend));
    let key = (DEPLOYMENT.to_owned(), lending, 5);

    sessions.close_engine(&lender);
    assert!(
        sessions
            .ranks(DEPLOYMENT, Some(1), "units 1", "gpu 1")
            .is_empty()
    );
    let recorded = &sessions.persistent.transferred[&key];
    assert_eq!(recorded.importer, importing);
    let part = &recorded.regions[host][&0];
    assert_eq!(part.host_part.as_deref(), Some(host));
    assert!(matches!(part.runs[0].location, Location::Host { .. }));
    assert_eq!((part.runs[0].count, part.runs[0].bytes), (UNITS, PART));
    assert_eq!(part.layout.as_ref().unwrap().paged, [class]);

    // A handover carries the record whole.
    let carried: SessionsState = decode_lenient(&encode(&sessions.persistent).unwrap()).unwrap();
    assert_eq!(carried.transferred, sessions.persistent.transferred);

    sessions.close_engine(&importer);
    assert!(sessions.persistent.transferred.is_empty());
    #[derive(serde::Deserialize)]
    struct Fields {
        transferred: Option<serde::de::IgnoredAny>,
    }
    let fields: Fields = decode_lenient(&encode(&sessions.persistent).unwrap()).unwrap();
    assert!(
        fields.transferred.is_none(),
        "no record leaves no table a predecessor reads"
    );
}
