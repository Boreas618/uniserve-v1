use super::*;

#[test]
fn versions_window_agreement_and_bounds() {
    let a = Versions::new(10, 13);
    let b = Versions::new(12, 15);
    assert_eq!(a.agree(b), Some(13));
    assert_eq!(b.agree(a), Some(13));
    assert!(a.speaks(10));
    assert!(a.speaks(13));
    assert!(!a.speaks(14));
    assert_eq!(Versions::stated(0, 0), None);
    assert_eq!(Versions::stated(5, 3), None);
    assert_eq!(Versions::stated(5, 0), Some(Versions::one(5)));
    assert_eq!(Versions::stated(5, 7), Some(Versions::new(5, 7)));
    assert_eq!(Versions::new(1, 2).agree(Versions::new(3, 4)), None);
}

#[test]
fn group_id_bit_handles_in_and_out_of_range() {
    assert_eq!(GroupId(0).bit(), 1);
    assert_eq!(GroupId(63).bit(), 1u64 << 63);
    assert_eq!(GroupId(64).bit(), 0);
    assert_eq!(GroupId(255).bit(), 0);
}

#[test]
fn wire_records_round_trip() {
    let req = Request::Import {
        owner: OwnerId(9),
        tables: vec![(0, 1, 2)],
        lender: Lender {
            endpoint: Some("host:1234".into()),
            session: 42,
            owner: OwnerId(7),
        },
        follow: true,
        transport: TransportCode(1),
        trace: 99,
    };
    let mut buf = Vec::new();
    req.encode(RequestId(55), &mut buf);
    assert_eq!(number(&buf), Some(RequestId(55)));
    assert_eq!(Request::decode(&buf).unwrap(), (RequestId(55), req));

    let comp = Completion::Copy {
        group: GroupId(2),
        keys: vec![Key([3; 32])],
        from: vec![Page {
            arena: 1,
            offset: 2 << 20,
            bytes: 4096,
        }],
        to: vec![Page {
            arena: 4,
            offset: 5,
            bytes: 6,
        }],
        encodings: Some(([5; 32], [6; 32])),
        parts: vec![7, 8],
    };
    let mut cbuf = Vec::new();
    comp.encode(RequestId(77), &mut cbuf);
    assert_eq!(number(&cbuf), Some(RequestId(77)));
    assert_eq!(Completion::decode(&cbuf).unwrap(), (RequestId(77), comp));
}

/// A host store names its reservation in a record of its own, which reads back with it; a store
/// naming none keeps the record it always had, and a host eviction and a swap, naming
/// reservations or not, read back as written.
#[test]
fn reserved_store_and_host_eviction_round_trip() {
    let key = Key([5; 32]);
    let unreserved = Request::Store {
        group: GroupId(1),
        keys: vec![key],
        tier: Medium::Host,
        reservation: None,
    };
    let reserved = Request::Store {
        group: GroupId(1),
        keys: vec![key],
        tier: Medium::Host,
        reservation: Some(u64::MAX - 3),
    };
    let mut plain = Vec::new();
    unreserved.encode(RequestId(30), &mut plain);
    assert_eq!(plain[8], 11);
    let mut named = Vec::new();
    reserved.encode(RequestId(31), &mut named);
    assert_eq!(named[8], 30);
    assert_eq!(named.len(), plain.len() + 8);
    // A swap naming reservations is its own record, which states at least one; a swap naming
    // none keeps its record.
    let mut swap = Vec::new();
    Request::SwapOut {
        owner: OwnerId(4),
        reservations: vec![(1, 9)],
    }
    .encode(RequestId(35), &mut swap);
    assert_eq!(swap[8], 32);
    let mut empty = swap[..17].to_vec();
    empty.extend_from_slice(&0u32.to_le_bytes());
    assert!(
        Request::decode(&empty).is_err(),
        "a reserved swap states a reservation"
    );
    for (id, request) in [
        (RequestId(30), unreserved),
        (RequestId(31), reserved),
        (
            RequestId(32),
            Request::EvictHost {
                keys: vec![key, Key([6; 32])],
            },
        ),
        (
            RequestId(33),
            Request::SwapOut {
                owner: OwnerId(4),
                reservations: Vec::new(),
            },
        ),
        (
            RequestId(34),
            Request::SwapOut {
                owner: OwnerId(4),
                reservations: vec![(0, 7), (2, u64::MAX)],
            },
        ),
    ] {
        let mut buf = Vec::new();
        request.encode(id, &mut buf);
        assert_eq!(Request::decode(&buf).unwrap(), (id, request));
    }
}

/// The records of the arena's questions, placements and moves read back as written.
#[test]
fn arena_records_round_trip() {
    let page = Page {
        arena: 3,
        offset: 128 << 10,
        bytes: 128 << 10,
    };
    let requests = [
        Request::Grow {
            group: GroupId(1),
            stamp: 9,
            items: vec![
                (OwnerId(4), vec![(0, 8192), (1, 8192)]),
                (OwnerId(5), vec![(0, 64)]),
            ],
        },
        Request::Reply {
            question: 11,
            offsets: vec![Some(0), None, Some(u64::MAX)],
            moves: vec![(page, Location::Page(page)), (page, Location::Tier(2))],
        },
        Request::Moved {
            id: 12,
            ok: false,
            after: vec![(GroupId(0), 3)],
        },
        Request::Instance,
        Request::Lease { arena: 3 },
        Request::Admission { open: false },
        Request::Admission { open: true },
        Request::SetTarget {
            arena: 3,
            bytes: 8_523_776_000,
        },
        Request::Take {
            owner: OwnerId(4),
            session: 2,
            lent: OwnerId(9),
            class: 1,
            at: 0,
            count: 5,
        },
    ];
    for request in requests {
        let mut buf = Vec::new();
        request.encode(RequestId(21), &mut buf);
        assert_eq!(Request::decode(&buf).unwrap(), (RequestId(21), request));
    }

    let demand = Demand {
        owner: OwnerId(4),
        context: 1,
        position: 8256,
        arena: 3,
        bytes: 2 << 20,
        align: 256,
        optional: true,
        copy_of: Some(Location::Page(page)),
    };
    let completions = [
        Completion::Upcall {
            question: 11,
            migrate: false,
            demands: vec![
                demand,
                Demand {
                    copy_of: None,
                    ..demand
                },
            ],
            held: Some(vec![page]),
            arena: None,
        },
        Completion::Upcall {
            question: 12,
            migrate: true,
            demands: Vec::new(),
            held: None,
            arena: None,
        },
        Completion::Upcall {
            question: 13,
            migrate: true,
            demands: Vec::new(),
            held: Some(vec![page]),
            arena: Some(3),
        },
        Completion::Place {
            owner: OwnerId(4),
            through: 8192,
            blocks: vec![(0, 127, vec![page; 10]), (1, 0, Vec::new())],
        },
        Completion::Move {
            id: 12,
            page,
            to: Location::Tier(1),
            after: vec![(GroupId(0), 3), (GroupId(1), 2)],
        },
        Completion::Freed { pages: vec![page] },
        Completion::Undone { pages: vec![page] },
        Completion::Fixed {
            pages: vec![page, page],
            fixed: true,
        },
        Completion::Fixed {
            pages: vec![page],
            fixed: false,
        },
        Completion::Shortage {
            owner: Some(OwnerId(4)),
            rollback_pages: vec![page],
        },
        Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        },
        Completion::Resized { bytes: 1 << 33 },
        Completion::Taken {
            blocks: vec![vec![page], vec![page, page]],
        },
        Completion::Taken { blocks: Vec::new() },
    ];
    for completion in completions {
        let mut buf = Vec::new();
        completion.encode(RequestId(0), &mut buf);
        assert_eq!(
            Completion::decode(&buf).unwrap(),
            (RequestId(0), completion)
        );
    }

    // Retired Keys tags (request 27, completion 29) are rejected as unspoken.
    let mut retired_req = Vec::new();
    retired_req.extend_from_slice(&1u64.to_le_bytes());
    retired_req.push(27);
    assert!(Request::decode(&retired_req).is_err());

    let mut retired_comp = Vec::new();
    retired_comp.extend_from_slice(&1u64.to_le_bytes());
    retired_comp.push(29);
    assert!(Completion::decode(&retired_comp).is_err());
}

#[test]
fn wire_codec_validates_group_id_store_tier_and_transport_symmetrically() {
    // Max valid GroupId (63) and offload tiers (Host, Remote) round-trip cleanly.
    for tier in [Medium::Host, Medium::Remote] {
        let req = Request::Store {
            group: GroupId(GROUPS - 1),
            keys: vec![Key([9; 32])],
            tier,
            reservation: None,
        };
        let mut buf = Vec::new();
        req.encode(RequestId(100), &mut buf);
        assert_eq!(Request::decode(&buf).unwrap(), (RequestId(100), req));
    }

    // Raw Store wire record with tier byte 0 (Device) or group byte >= GROUPS is rejected.
    let mut bad_tier = Vec::new();
    Request::Store {
        group: GroupId(0),
        keys: vec![],
        tier: Medium::Host,
        reservation: None,
    }
    .encode(RequestId(101), &mut bad_tier);
    let last = bad_tier.len() - 1;
    bad_tier[last] = 0;
    assert!(Request::decode(&bad_tier).is_err());

    let mut bad_group_attach = Vec::new();
    Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    }
    .encode(RequestId(102), &mut bad_group_attach);
    let last = bad_group_attach.len() - 1;
    bad_group_attach[last] = GROUPS;
    assert!(Request::decode(&bad_group_attach).is_err());

    let mut bad_group_stamp = Vec::new();
    Request::Detach {
        owner: OwnerId(1),
        after: vec![(GroupId(0), 7)],
    }
    .encode(RequestId(103), &mut bad_group_stamp);
    // Layout: id(8) + tag(1) + owner(8) + len(4) + group(1) + seq(8)
    bad_group_stamp[8 + 1 + 8 + 4] = 255;
    assert!(Request::decode(&bad_group_stamp).is_err());

    let mut bad_group_copy = Vec::new();
    Completion::Copy {
        group: GroupId(0),
        keys: vec![],
        from: vec![],
        to: vec![],
        encodings: None,
        parts: vec![],
    }
    .encode(RequestId(104), &mut bad_group_copy);
    // Layout: id(8) + tag(1) + group(1) + ...
    bad_group_copy[9] = GROUPS;
    assert!(Completion::decode(&bad_group_copy).is_err());

    // Raw Import wire record with transport code > MAX_TRANSPORT_CODE is rejected.
    let mut bad_transport = Vec::new();
    Request::Import {
        owner: OwnerId(1),
        tables: vec![],
        lender: Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(2),
        },
        follow: false,
        transport: TransportCode(0),
        trace: 0,
    }
    .encode(RequestId(105), &mut bad_transport);
    let transport_idx = bad_transport.len() - 9;
    bad_transport[transport_idx] = MAX_TRANSPORT_CODE + 1;
    assert!(Request::decode(&bad_transport).is_err());

    // Unknown request tag reports the newest version of the runtime interface.
    let mut bad_tag = Vec::new();
    bad_tag.extend_from_slice(&1u64.to_le_bytes());
    bad_tag.push(200);
    let err = Request::decode(&bad_tag).unwrap_err();
    let newest = crate::storage::VERSIONS.newest().to_string();
    assert!(err.0.contains(&newest), "unexpected error: {}", err.0);

    // Completion::Followed round-trips both incremental (`done: false`) and terminal (`done: true`).
    for done in [false, true] {
        let followed = Completion::Followed {
            blocks: vec![(0, 3)],
            pages: vec![Page {
                arena: 2,
                offset: 4096,
                bytes: 4096,
            }],
            done,
        };
        let mut encoded = Vec::new();
        followed.encode(RequestId(77), &mut encoded);
        assert_eq!(
            Completion::decode(&encoded).unwrap(),
            (RequestId(77), followed)
        );
    }

    // Completion::Repoint round-trips with zero-copy target page and stamps.
    let repoint = Completion::Repoint {
        id: 42,
        page: Page {
            arena: 3,
            offset: 8192,
            bytes: 4096,
        },
        to: Page {
            arena: 1,
            offset: 4096,
            bytes: 4096,
        },
        after: vec![(GroupId(0), 17)],
    };
    let mut encoded = Vec::new();
    repoint.encode(RequestId(0), &mut encoded);
    assert_eq!(encoded[8], 34);
    assert_eq!(
        Completion::decode(&encoded).unwrap(),
        (RequestId(0), repoint)
    );
}

#[test]
#[should_panic(expected = "store tier must be Host or Remote")]
fn store_encode_rejects_device_tier_fail_closed() {
    let mut buf = Vec::new();
    Request::Store {
        group: GroupId(0),
        keys: vec![],
        tier: Medium::Device,
        reservation: None,
    }
    .encode(RequestId(1), &mut buf);
}

#[test]
#[should_panic(expected = "group id exceeds GROUPS")]
fn attach_encode_rejects_out_of_range_group_fail_closed() {
    let mut buf = Vec::new();
    Request::Attach {
        owner: OwnerId(1),
        group: GroupId(GROUPS),
    }
    .encode(RequestId(1), &mut buf);
}

#[test]
#[should_panic(expected = "transport code out of range")]
fn import_encode_rejects_out_of_range_transport_fail_closed() {
    let mut buf = Vec::new();
    Request::Import {
        owner: OwnerId(1),
        tables: vec![],
        lender: Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(2),
        },
        follow: false,
        transport: TransportCode(MAX_TRANSPORT_CODE + 1),
        trace: 0,
    }
    .encode(RequestId(1), &mut buf);
}
