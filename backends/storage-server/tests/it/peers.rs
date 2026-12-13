//! What another host reaches of a server: a connection from another host is served only once it
//! proved its deployment's peer secret; an exposure reaches exactly the byte ranges it names,
//! each within its region, and writes none it was not checked for; and a lend's blocks that
//! another host borrowed are given to no other request until whatever may still read them was
//! revoked, also once the borrower's connection closed.
//!
//! A server here runs the real Transfer Server, copying host storage alone; no case needs NIXL:
//! each is decided before a range is registered, or whatever its registration comes to.

use std::os::fd::AsFd;
use std::time::{Duration, Instant};

use ::storage::protocol::{
    self, ClientMessage, ErrorKind, Extent, Hello, Lent, PeerSecret, Refusal, Region, Response,
    Role, ServerMessage, VERSIONS, Welcome,
};
use ::storage::runtime::{Completion, Lender, OwnerId, Request};
use ::storage::{Claimant, Client, Error, Sharing};
use service::Connection;

use crate::PATIENCE;
use crate::server::PutWhole as _;
use crate::server::{
    PEER_SECRET, Running, engine_head, host, key, memfd, peer_head, publish, scope, server_error,
    tensor, whole, worker,
};
use crate::sessions::{DECODE, PREFILL, Scheduler, attach, handoff_ranks, layout};
use crate::transfer::{Gpus, serving, span, tensor_region, transfer_pid};

/// A head of the deployment of another host, as a buffer pool's helper connects.
fn remote_head() -> Role {
    Role::Head {
        deployment: "model".into(),
        epoch: 0,
        generation: 0,
        claim: None,
    }
}

/// A raw connection to the TCP endpoint of `server` that said `hello`, and the server's answer.
fn hello_at(server: &Running, hello: Hello) -> (Connection, ServerMessage) {
    let stream = std::net::TcpStream::connect(&server.tcp).unwrap();
    let mut connection = Connection::new(stream).unwrap();
    connection.send(&ClientMessage::Hello(hello)).unwrap();
    let answer = connection.recv(PATIENCE).unwrap().unwrap();
    (connection, answer)
}

/// Whether the server closed `connection`, which reads nothing more.
fn closed(connection: &mut Connection) -> bool {
    matches!(
        connection.recv::<ServerMessage>(PATIENCE),
        Ok(None) | Err(_)
    )
}

/// A connection from another host is served only once it proved the deployment's peer secret:
/// before its proof it has no role, so a `Submit`, an `Expose` and a `Close` it sends are each
/// refused; a wrong proof, a hello of a version before proofs, and a deployment whose secret no
/// head of the host stated are refused at the hello, and the connection closed; the right
/// proof is welcomed, and reaches its own deployment's storage alone.
#[test]
fn an_unproven_connection_from_another_host_is_served_nothing() {
    let server = serving(Gpus::Hidden);

    // No head of this host stated the deployment's secret yet.
    let refused = Client::connect_remote(&server.tcp, remote_head(), &PEER_SECRET);
    assert!(
        matches!(refused, Err(Error::Refused(Refusal::Unproven { .. }))),
        "{:?}",
        refused.err()
    );

    let mut daemon = peer_head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut source = worker(&server.socket, scope("text", 0), 1, claim);
    let storage = memfd(&[7; 64]);
    source
        .put_whole(
            vec![tensor(key(1), "cache", 0, 0, Sharing::Private)],
            &[(host(64), storage.as_fd())],
        )
        .unwrap();

    // A connection that answers the challenge with requests instead of its proof: each is
    // refused, and changes nothing.
    let (mut unproven, answer) = hello_at(&server, Hello::new(VERSIONS, remote_head()));
    assert!(
        matches!(answer, ServerMessage::Challenge { .. }),
        "{answer:?}"
    );
    let requests = [
        protocol::Request::Submit {
            spans: vec![span(tensor_region(1), 0, tensor_region(1), 32, 16)],
            priority: protocol::Priority::Background,
            update: 0,
            token: None,
        },
        protocol::Request::Expose {
            deployment: "model".into(),
            ranges: vec![Extent {
                region: tensor_region(1),
                offset: 0,
                bytes: 64,
            }],
            transport: hlse::kv::Transport::Nixl,
            reader: None,
            fabric_only: false,
        },
        protocol::Request::Close,
    ];
    for (id, request) in requests.into_iter().enumerate() {
        let name = <&str>::from(&request);
        unproven
            .send(&ClientMessage::Request {
                id: id as u64,
                request,
            })
            .unwrap();
        match unproven.recv(PATIENCE).unwrap().unwrap() {
            ServerMessage::Response {
                response: Response::Error { kind, .. },
                ..
            } => assert_eq!(kind, ErrorKind::Invalid, "{name}"),
            other => panic!("an unproven connection's {name} was answered {other:?}"),
        }
    }

    // A wrong proof is refused, and the connection closed.
    let wrong = Client::connect_remote(&server.tcp, remote_head(), &PeerSecret([1; 32]));
    assert!(
        matches!(wrong, Err(Error::Refused(Refusal::Unproven { .. }))),
        "{:?}",
        wrong.err()
    );
    let (mut proving, answer) = hello_at(&server, Hello::new(VERSIONS, remote_head()));
    let ServerMessage::Challenge { nonce } = answer else {
        panic!("no challenge: {answer:?}");
    };
    let proof = Hello::new(VERSIONS, remote_head())
        .proof(&PeerSecret([1; 32]), &nonce)
        .unwrap();
    proving.send(&ClientMessage::Proof(proof)).unwrap();
    assert!(matches!(
        proving.recv(PATIENCE).unwrap().unwrap(),
        ServerMessage::Welcome(Welcome::Refused { .. })
    ));
    assert!(closed(&mut proving), "a refused connection stays open");

    // A peer of a version before proofs (36) is refused at its hello: the server speaks none.
    let old = Hello::new(service::Versions::one(36), remote_head());
    let (mut old, answer) = hello_at(&server, old);
    assert!(
        matches!(
            answer,
            ServerMessage::Welcome(Welcome::Refused {
                refusal: Refusal::Version(_)
            })
        ),
        "{answer:?}"
    );
    assert!(closed(&mut old));

    // The right proof is welcomed; the peer reaches its own deployment alone.
    let mut peer = Client::connect_peer(&server.tcp, "model", &PEER_SECRET).unwrap();
    let other = Extent {
        region: tensor_region(1),
        offset: 0,
        bytes: 4,
    };
    let reached = peer.expose("other".into(), vec![other], hlse::kv::Transport::Nixl);
    assert_eq!(server_error(reached), ErrorKind::Invalid);
    let mut head = Client::connect_remote(&server.tcp, remote_head(), &PEER_SECRET).unwrap();
    head.copy(
        vec![span(tensor_region(1), 0, tensor_region(1), 32, 16)],
        protocol::Priority::Background,
        0,
    )
    .unwrap();
}

/// The extent a read of `bytes` from `offset` of tensor `key`'s region names.
fn extent(byte: u8, offset: u64, bytes: u64) -> Extent {
    Extent {
        region: tensor_region(byte),
        offset,
        bytes,
    }
}

/// An exposure reaches exactly the ranges it names, each within its region: a range of a tensor
/// that reaches past the tensor's own bytes, into the tensor packed after it in its storage or
/// into the rest of its storage, is refused, and so is a span of a task that does.
#[test]
fn an_exposure_reaches_its_ranges_alone() {
    let server = serving(Gpus::Hidden);
    let claim = peer_head(&server.socket)
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut source = worker(&server.socket, scope("text", 0), 1, claim);
    // One storage of 64 bytes holds the read-only weights, 32 bytes, then 32 bytes of read-only
    // norms, packed; an exclusive cache of 32 bytes lies alone in a storage of 64.
    let weights = whole(tensor(key(1), "weights", 0, 0, Sharing::Shared), 32);
    let norms = whole(tensor(key(3), "norms", 0, 32, Sharing::Shared), 32);
    let cache = whole(tensor(key(2), "cache", 1, 0, Sharing::Private), 32);
    let storages = [memfd(&[7; 64]), memfd(&[7; 64])];
    publish(
        &mut source,
        vec![weights, norms, cache],
        &[
            (host(64), storages[0].as_fd()),
            (host(64), storages[1].as_fd()),
        ],
    )
    .unwrap();

    let mut peer = Client::connect_peer(&server.tcp, "model", &PEER_SECRET).unwrap();
    let mut expose =
        |ranges: Vec<Extent>| peer.expose("model".into(), ranges, hlse::kv::Transport::Nixl);
    // Past the weights' 32 bytes, into the norms packed after them, and past the cache's.
    assert_eq!(
        server_error(expose(vec![extent(1, 16, 32)])),
        ErrorKind::Invalid
    );
    assert_eq!(
        server_error(expose(vec![extent(2, 0, 33)])),
        ErrorKind::Invalid
    );
    // Within their tensors, the ranges pass the server's checks: registering them is the
    // Transfer Server's, which on a host without NIXL fails as the agent does.
    for ranges in [vec![extent(1, 0, 32)], vec![extent(2, 8, 24)]] {
        match expose(ranges) {
            Ok(_) => {}
            Err(Error::Server {
                kind: ErrorKind::Resource,
                ..
            }) => {}
            other => panic!("an exposure within its tensor was answered {other:?}"),
        }
    }
    // A task's span reaches its tensor's bytes alone, too.
    let copied = source.copy(
        vec![span(tensor_region(2), 0, tensor_region(2), 16, 32)],
        protocol::Priority::Background,
        1,
    );
    assert_eq!(server_error(copied), ErrorKind::Invalid);
}

/// The byte ranges of the lent blocks of `lent`, as the borrower's host's Transfer Server
/// exposes them to READ them: each lent page's bytes on each rank of this host, in the runs that
/// hold them (a page's bytes are counted in the rank's one field of its region).
fn lent_extents(lent: &Lent) -> Vec<Extent> {
    let mut extents = Vec::new();
    for (_, _, pages) in &lent.pages {
        for (region, offset, bytes) in pages {
            for rank in lent.ranks.iter().filter(|rank| &rank.region == region) {
                for run in &rank.runs {
                    let (start, end) = (
                        u64::from(run.first) * run.bytes,
                        u64::from(run.first + run.count) * run.bytes,
                    );
                    let (from, to) = ((*offset).max(start), (offset + bytes).min(end));
                    if from < to {
                        extents.push(Extent {
                            region: Region::Tensor {
                                key: run.key,
                                at: Some(run.location),
                            },
                            offset: run.offset + (from - start),
                            bytes: to - from,
                        });
                    }
                }
            }
        }
    }
    extents
}

/// Whether `prefill`'s owner `owner` is placed `count` KV pages now: `false` when the arena has
/// fewer free ones and the pool responds with a shortage.
fn allocates(prefill: &mut Scheduler, owner: u64, count: u32) -> bool {
    prefill.grow(owner, PREFILL, 1, count * 64).is_some()
}

/// Sends `signal` to the process `pid`.
fn signal(pid: i32, signal: rustix::process::Signal) {
    let pid = rustix::process::Pid::from_raw(pid).unwrap();
    rustix::process::kill_process(pid, signal).unwrap();
}

/// A borrow whose connection closes while its host may still read the lent blocks (its read's
/// exposure of their bytes is being registered by this host's Transfer Server, which the test
/// holds stopped) keeps them: once the lend's lease passed, no other owner is given them while
/// this host's Transfer Server has not answered for that exposure, and they are given again
/// once it has. On a close the server took for the end of the reads, the lend's units were
/// free again as soon as its lease passed.
#[test]
fn a_borrow_whose_connection_closes_mid_read_keeps_its_blocks_until_the_read_is_revoked() {
    let lender = serving(Gpus::Hidden);
    let claim = peer_head(&lender.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let _ranks = handoff_ranks(&lender.socket, claim);
    let mut engine = engine_head(&lender.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let units = opened.regions[crate::sessions::UNITS].1;
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    // Owner 1 lends two units for a lease that passes within the test.
    attach(prefill, 1, PREFILL);
    assert!(allocates(prefill, 1, 2));
    // The step that writes them ends before they are lent: no batch reads them once the lend
    // passes.
    prefill.complete_batches(0, 1);
    let lease = Duration::from_millis(300);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: lease.as_nanos() as u64,
        after: Vec::new(),
    };
    assert_eq!(prefill.ask(lend), Completion::Done);

    // Another host's server borrows the lend, and its read asks for the lent blocks' bytes
    // while this host's Transfer Server is stopped: the exposure waits for its registration.
    // The borrower's connection then closes, the read still in flight.
    let transfer = transfer_pid(&lender.socket, None);
    let mut borrower = Client::connect_peer(&lender.tcp, "model", &PEER_SECRET).unwrap();
    let lent = borrower.borrow("model".into(), opened.session, 1).unwrap();
    let ranges = lent_extents(&lent);
    assert!(!ranges.is_empty());
    signal(transfer, rustix::process::Signal::STOP);
    let read = protocol::Request::Expose {
        deployment: "model".into(),
        ranges,
        transport: hlse::kv::Transport::Nixl,
        reader: None,
        fabric_only: false,
    };
    borrower.submit(&read, &[]).unwrap();
    borrower.close().unwrap();

    // The lease passes, which ends the lend: the borrowed units stay held.
    std::thread::sleep(lease * 2);
    // The prefill group keeps completing batches: bytes a release left are free once a batch
    // completes after it, so only the borrow can still hold them.
    let mut completed = 2;
    prefill.complete_batches(0, completed);
    attach(prefill, 3, PREFILL);
    let all_but_one = units - 1;
    let held = !allocates(prefill, 3, all_but_one);
    signal(transfer, rustix::process::Signal::CONT);
    assert!(
        held,
        "a borrowed unit was given while the read of its connection may still run"
    );

    // Once this host's Transfer Server answered for the exposure (its registration and its
    // revocation, or its failure), the units are given again.
    let deadline = Instant::now() + PATIENCE;
    while !allocates(prefill, 3, all_but_one) {
        assert!(
            Instant::now() < deadline,
            "the borrowed units were never released"
        );
        std::thread::sleep(Duration::from_millis(20));
        completed += 1;
        prefill.complete_batches(0, completed);
    }
}

/// Cross-host streaming KV follow over a single peer connection:
/// 1. `Client::follow` borrows a running owner's committed blocks once, returning its memory and
///    all ranks even when only block 0 has committed.
/// 2. Subsequent `Request::Commit`s push `Event::FollowBatch` over the same connection with zero
///    extra `Borrow`s.
/// 3. `Request::Lend` pushes `Event::FollowEnded`.
/// 4. Returning the follow borrow (`give_back`) releases follow holds WITHOUT destroying the
///    lender's final `Lend`, so the final `Borrow` still sees all blocks (including uncommitted
///    tail block 2).
#[test]
fn a_peer_follow_streams_committed_batches_and_return_preserves_final_lend() {
    use ::storage::protocol::Event;

    let lender = serving(Gpus::Hidden);
    let claim = peer_head(&lender.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let _ranks = handoff_ranks(&lender.socket, claim);
    let mut engine = engine_head(&lender.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    // Prefill owner 1 grows 3 blocks (`0..3`) and commits block 0.
    attach(prefill, 1, PREFILL);
    assert!(allocates(prefill, 1, 3));
    prefill.complete_batches(0, 1);
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 0,
            key: crate::server::key(11),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );

    // Peer connects once and subscribes with `follow`.
    let mut follower = Client::connect_peer(&lender.tcp, "model", &PEER_SECRET).unwrap();
    let initial = follower.follow("model".into(), opened.session, 1).unwrap();
    assert!(!initial.ranks.is_empty(), "Follow must return memory ranks");
    let initial_pos: Vec<(u8, u32)> = initial
        .pages
        .iter()
        .map(|(class, position, _)| (*class, *position))
        .collect();
    assert_eq!(initial_pos, vec![(crate::sessions::KV, 0)]);

    // Prefill commits block 1 -> follower receives `Event::FollowBatch` with `(KV, 1)`.
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 1,
            key: crate::server::key(12),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    let next_ev = |client: &mut Client| -> Event {
        match client
            .wait_next_event(None, Some(Instant::now() + PATIENCE))
            .unwrap()
        {
            ::storage::client::Wait::Done((event, _)) => event,
            other => panic!("expected peer follow event, got {other:?}"),
        }
    };
    match next_ev(&mut follower) {
        Event::FollowBatch {
            session,
            owner,
            pages,
            ..
        } => {
            assert_eq!((session, owner), (opened.session, 1));
            let pos: Vec<(u8, u32)> = pages
                .iter()
                .map(|(class, position, _)| (*class, *position))
                .collect();
            assert_eq!(pos, vec![(crate::sessions::KV, 1)]);
        }
        other => panic!("expected Event::FollowBatch, got {other:?}"),
    }

    // Prefill lends owner 1 (position 2 is uncommitted tail) -> follower receives `FollowEnded`.
    assert_eq!(
        prefill.ask(Request::Lend {
            owner: OwnerId(1),
            lease: Duration::from_secs(30).as_nanos() as u64,
            after: Vec::new(),
        }),
        Completion::Done
    );
    match next_ev(&mut follower) {
        Event::FollowEnded { session, owner, .. } => {
            assert_eq!((session, owner), (opened.session, 1));
        }
        other => panic!("expected Event::FollowEnded, got {other:?}"),
    }

    // Returning the follow borrow MUST NOT destroy the lender's final `Lend`.
    follower
        .give_back("model".into(), opened.session, 1)
        .unwrap();
    follower.close().unwrap();

    // Final `Borrow` from a new peer connection still sees all 3 blocks (0, 1, and tail 2)!
    let mut final_borrower = Client::connect_peer(&lender.tcp, "model", &PEER_SECRET).unwrap();
    let final_lent = final_borrower
        .borrow("model".into(), opened.session, 1)
        .unwrap();
    let mut final_pos: Vec<(u8, u32)> = final_lent
        .pages
        .iter()
        .map(|(class, position, _)| (*class, *position))
        .collect();
    final_pos.sort();
    assert_eq!(
        final_pos,
        vec![
            (crate::sessions::KV, 0),
            (crate::sessions::KV, 1),
            (crate::sessions::KV, 2),
        ]
    );
    final_borrower
        .give_back("model".into(), opened.session, 1)
        .unwrap();
    final_borrower.close().unwrap();
}

/// Regression for `#2082` Defect 3 (cross-host E2E): when a decode host's streaming follow already
/// copied every block of a block-aligned prompt (`tables = []`), its final zero-page cross-host
/// `Request::Import { tables: [], follow: false }` must contact the lender Storage Server with
/// `Request::Return`, immediately release the lender's standing `Lend` (even with `lease = u64::MAX`),
/// deliver `Completion::Returned` to the prefill scheduler, and answer `Completion::Imported { pages: [] }`.
#[test]
fn zero_page_cross_host_import_immediately_returns_lender_standing_lend() {
    let lender = serving(Gpus::Hidden);
    let receiver = serving(Gpus::Hidden);

    // Lender opens a session, attaches owner 1, grows + commits 1 block, and lends with u64::MAX.
    let l_claim = peer_head(&lender.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let _l_ranks = handoff_ranks(&lender.socket, l_claim);
    let mut l_engine = engine_head(&lender.socket, 0, l_claim);
    let (l_opened, l_descs) = l_engine.open_pool(layout(0)).unwrap();
    let mut l_scheds = Scheduler::all(&l_opened, l_descs);
    let prefill = &mut l_scheds[0];
    attach(prefill, 1, PREFILL);
    assert!(allocates(prefill, 1, 1));
    prefill.complete_batches(0, 1);
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 0,
            key: crate::server::key(31),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    assert_eq!(
        prefill.ask(Request::Lend {
            owner: OwnerId(1),
            lease: u64::MAX,
            after: Vec::new(),
        }),
        Completion::Done
    );

    // Receiver opens a session, attaches owner 2, and submits a zero-page final cross-host Import.
    let r_claim = peer_head(&receiver.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let _r_ranks = handoff_ranks(&receiver.socket, r_claim);
    let mut r_engine = engine_head(&receiver.socket, 0, r_claim);
    let (r_opened, r_descs) = r_engine.open_pool(layout(0)).unwrap();
    let mut r_scheds = Scheduler::all(&r_opened, r_descs);
    let decode = &mut r_scheds[0];
    attach(decode, 2, DECODE);

    let comp = decode.ask(Request::Import {
        owner: OwnerId(2),
        tables: Vec::new(),
        lender: Lender {
            endpoint: Some(lender.tcp.clone()),
            session: l_opened.session,
            owner: OwnerId(1),
        },
        follow: false,
        transport: ::storage::runtime::TransportCode(0),
        trace: 0,
    });
    assert_eq!(comp, Completion::Imported { pages: Vec::new() });

    // Prefill scheduler on the lender host MUST receive `Completion::Returned { owner: OwnerId(1) }`
    // immediately despite `lease == u64::MAX`, and a fresh peer Borrow must see the lend is gone.
    prefill.wait_returned(OwnerId(1));
    let mut probe = Client::connect_peer(&lender.tcp, "model", &PEER_SECRET).unwrap();
    assert!(
        probe.borrow("model".into(), l_opened.session, 1).is_err(),
        "lender standing Lend must be completely released after zero-page cross-host Import"
    );
}

/// Protocol 65 (`FOLLOW_BATCH_RANKS`): when a lender updates its placed unit runs while a
/// cross-host `Request::Follow` stream is open (for example when a dual arena grows `kv_rw` from
/// 1 segment to 2+ segments mid-prefill), the next `Event::FollowBatch` must carry refreshed
/// `ranks` on version `>= 65` connections, omit `ranks` on steady-state batches with no `Place`
/// change, and omit `ranks` on version `< 65` peers for rolling-upgrade compatibility.
#[test]
fn follow_batch_refreshes_ranks_after_place_update_and_gates_on_protocol_version() {
    use ::storage::protocol::{Event, FOLLOW_BATCH_RANKS, Location, UnitRun};

    let lender = serving(Gpus::Hidden);
    let claim = peer_head(&lender.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let mut ranks = handoff_ranks(&lender.socket, claim);
    let prefill_region = crate::sessions::arena("prefill", 0);
    let prefill_layout = crate::sessions::kv_layout(0, crate::sessions::HEADS);
    let prefill_key = crate::server::key(20);
    let run_unit = |first: u32, count: u32| UnitRun {
        field: "arena/0".into(),
        key: prefill_key,
        location: Location::Host { numa_node: None },
        first,
        count,
        offset: u64::from(first) * crate::sessions::PART,
        bytes: crate::sessions::PART,
    };

    // Start with only unit 0 placed (simulating `kv_rw` shrunk to 1 segment before prefill).
    ranks[0]
        .0
        .place(
            prefill_region.clone(),
            "gpu0".into(),
            0,
            vec![run_unit(0, 1)],
            Some(prefill_layout.clone()),
        )
        .unwrap();

    let mut engine = engine_head(&lender.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
    let mut schedulers = Scheduler::all(&opened, descriptors);
    let prefill = &mut schedulers[0];

    attach(prefill, 1, PREFILL);
    assert!(allocates(prefill, 1, 4));
    prefill.complete_batches(0, 1);
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 0,
            key: crate::server::key(41),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );

    // Peer 1 speaks current protocol (version >= 65).
    let mut follower_v65 = Client::connect_peer(&lender.tcp, "model", &PEER_SECRET).unwrap();
    let initial = follower_v65
        .follow("model".into(), opened.session, 1)
        .unwrap();
    let initial_prefill = initial
        .ranks
        .iter()
        .find(|r| r.region == prefill_region)
        .expect("initial follow must include prefill rank");
    assert_eq!(initial_prefill.runs.len(), 1);
    assert_eq!(initial_prefill.runs[0].first, 0);
    assert_eq!(initial_prefill.runs[0].count, 1);

    // Peer 2 negotiates legacy version 64 (`FOLLOW_BATCH_RANKS - 1`) to verify wire gating.
    let legacy_versions = service::Versions::new(VERSIONS.oldest(), FOLLOW_BATCH_RANKS - 1);
    let legacy_hello = Hello::new(
        legacy_versions,
        Role::Peer {
            deployment: "model".into(),
        },
    );
    let (mut legacy_conn, answer) = hello_at(&lender, legacy_hello.clone());
    let ServerMessage::Challenge { nonce } = answer else {
        panic!("expected challenge for legacy peer, got {answer:?}");
    };
    legacy_conn
        .send(&ClientMessage::Proof(
            legacy_hello.proof(&PEER_SECRET, &nonce).unwrap(),
        ))
        .unwrap();
    match legacy_conn.recv(PATIENCE).unwrap().unwrap() {
        ServerMessage::Welcome(Welcome::Agreed { version: v }) => {
            assert_eq!(v, FOLLOW_BATCH_RANKS - 1)
        }
        ServerMessage::Welcome(Welcome::Accepted) => {}
        other => panic!("unexpected welcome for legacy peer: {other:?}"),
    }
    legacy_conn
        .send(&ClientMessage::Request {
            id: 1,
            request: protocol::Request::Follow {
                deployment: "model".into(),
                session: opened.session,
                owner: 1,
            },
        })
        .unwrap();
    match legacy_conn.recv(PATIENCE).unwrap().unwrap() {
        ServerMessage::Response {
            id: 1,
            response: Response::Following { .. },
        } => {}
        other => panic!("expected Following response for legacy peer, got {other:?}"),
    }

    let next_v65 = |client: &mut Client| -> Event {
        match client
            .wait_next_event(None, Some(Instant::now() + PATIENCE))
            .unwrap()
        {
            ::storage::client::Wait::Done((event, _)) => event,
            other => panic!("expected peer follow event, got {other:?}"),
        }
    };
    let next_legacy = |conn: &mut Connection| -> Event {
        match conn.recv(PATIENCE).unwrap().unwrap() {
            ServerMessage::Event(event) => event,
            other => panic!("expected Event for legacy peer, got {other:?}"),
        }
    };

    // Batch 1 (steady state, no Place change): both peers receive empty `ranks`.
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 1,
            key: crate::server::key(42),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    match next_v65(&mut follower_v65) {
        Event::FollowBatch { pages, ranks, .. } => {
            assert_eq!(pages.len(), 1);
            assert!(
                ranks.is_empty(),
                "steady-state FollowBatch must omit ranks when places_version is unchanged"
            );
        }
        other => panic!("expected FollowBatch on v65, got {other:?}"),
    }
    match next_legacy(&mut legacy_conn) {
        Event::FollowBatch { pages, ranks, .. } => {
            assert_eq!(pages.len(), 1);
            assert!(ranks.is_empty());
        }
        other => panic!("expected FollowBatch on legacy peer, got {other:?}"),
    }

    // Grow prefill's placed runs from [unit 0] to [unit 0, unit 1] (simulating RoToRw mid-prefill).
    ranks[0]
        .0
        .place(
            prefill_region.clone(),
            "gpu0".into(),
            0,
            vec![run_unit(0, 1), run_unit(1, 1)],
            Some(prefill_layout),
        )
        .unwrap();

    // Batch 2 (after Place update): v65 peer receives refreshed ranks covering unit 0 and unit 1;
    // v64 legacy peer receives empty ranks (wire-compatible with pre-65 builds).
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 2,
            key: crate::server::key(43),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    match next_v65(&mut follower_v65) {
        Event::FollowBatch { pages, ranks, .. } => {
            assert_eq!(pages.len(), 1);
            let refreshed = ranks
                .iter()
                .find(|r| r.region == prefill_region)
                .expect("FollowBatch after Place update must include refreshed prefill rank");
            assert_eq!(refreshed.runs.len(), 2);
            assert_eq!((refreshed.runs[0].first, refreshed.runs[0].count), (0, 1));
            assert_eq!((refreshed.runs[1].first, refreshed.runs[1].count), (1, 1));
        }
        other => panic!("expected FollowBatch with refreshed ranks on v65, got {other:?}"),
    }
    match next_legacy(&mut legacy_conn) {
        Event::FollowBatch { pages, ranks, .. } => {
            assert_eq!(pages.len(), 1);
            assert!(
                ranks.is_empty(),
                "legacy v64 peer must not receive protocol-65 ranks on FollowBatch"
            );
        }
        other => panic!("expected FollowBatch on legacy peer, got {other:?}"),
    }

    // Batch 3 (steady state again, no further Place change): v65 peer returns to empty `ranks`.
    assert_eq!(
        prefill.ask(Request::Commit {
            owner: OwnerId(1),
            class: crate::sessions::KV,
            at: 3,
            key: crate::server::key(44),
            tokens: 64,
            after: Vec::new(),
        }),
        Completion::Committed
    );
    match next_v65(&mut follower_v65) {
        Event::FollowBatch { pages, ranks, .. } => {
            assert_eq!(pages.len(), 1);
            assert!(
                ranks.is_empty(),
                "FollowBatch after version sync must return to empty ranks"
            );
        }
        other => panic!("expected steady-state FollowBatch on v65, got {other:?}"),
    }

    follower_v65
        .give_back("model".into(), opened.session, 1)
        .unwrap();
    follower_v65.close().unwrap();
}
