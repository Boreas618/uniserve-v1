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
        push: true,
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
        Request::Resize {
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
        },
        Completion::Shortage { owner: None },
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
