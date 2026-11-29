//! Buffer pools that reach other hosts: a handoff's import of a lend of
//! another host, a worker group with a rank on another host, which a transfer
//! reaches through that host's Transfer Server, and a product that crosses to
//! a main process of another host.
//!
//! Two Storage Servers of this host stand for two hosts, each on a thread
//! of the test process with a socket and a TCP endpoint of its own; they
//! reach each other only by their endpoints. Each runs the real Transfer
//! Server, copying on no GPU, which reads another host's storage through
//! NIXL, so these cases need NIXL; run them with `cargo test -p
//! storage-server --test it hosts -- --ignored`. The cases of a copy whose
//! other host fails to report its end play that host's server on a listener
//! of the test ([`Peer`]) and need no NIXL.

use std::fs::File;
use std::net::TcpListener;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

use ::storage::protocol::{
    self, ClientMessage, Event, Response, ServerMessage, TaskStatus, UnitRun, Welcome,
};
use ::storage::runtime::{
    Cause, Class, Completion, Context, Group, GroupId, Lender, Medium, Open, OwnerId, Page,
    Request, RequestId, VERSIONS,
};
use ::storage::{Claimant, Key, Location, Sharing};
use service::Connection;

use crate::server::PutWhole as _;
use crate::server::{
    PEER_SECRET, Running, engine_head, host, key, memfd, peer_head, scope, tensor, transfer_child,
};
use crate::sessions::{
    HEADS, KV, Scheduler, assert_imported, handoff_ranks, imported_units, layout, lend_two_pages,
    listed, rank, write_pages,
};
use crate::transfer::{Paths, calibration, pattern, read, transfer_pid};

/// A server whose Transfer Server copies on no GPU and reads other hosts'
/// regions through NIXL, at the rate its calibration states.
fn network_server() -> Running {
    let paths = Paths {
        reads: true,
        ..Paths::HOST
    };
    let children = transfer_child(&::storage::ServerSettings::default(), calibration(paths));
    let server = Running::with_children(Some(children));
    transfer_pid(&server.socket, None);
    server
}

/// The two replicas of the handoff cases on two hosts: the prefill replica's engine and its
/// rank on `lender`, the decode replica's engine and its two ranks on `importer`, each engine
/// with its scheduler; the prefill owner lent two pages. Returns the importer's scheduler, the
/// lender (named by its host's endpoint) and the decode ranks' tensors.
fn two_hosts(
    lender: &Running,
    importer: &Running,
) -> (Scheduler, Lender, [OwnedFd; 2], Vec<Box<dyn std::any::Any>>) {
    let lender_claim = peer_head(&lender.socket)
        .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
        .unwrap();
    let importer_claim = peer_head(&importer.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("decode", 1), scope("decode", 2)],
            Vec::new(),
        )
        .unwrap();
    let [(prefill, lent), ..] = handoff_ranks(&lender.socket, lender_claim);
    let [_, (first, first_storage), (second, second_storage)] =
        handoff_ranks(&importer.socket, importer_claim);

    let mut prefill_engine = engine_head(&lender.socket, 0, lender_claim);
    let (prefill_opened, descriptors) = prefill_engine.open_pool(layout(0)).unwrap();
    let mut prefill_schedulers = Scheduler::all(&prefill_opened, descriptors);
    let mut decode_engine = engine_head(&importer.socket, 0, importer_claim);
    let (decode_opened, descriptors) = decode_engine.open_pool(layout(0)).unwrap();
    let mut decode_schedulers = Scheduler::all(&decode_opened, descriptors);

    let mut both = [prefill_schedulers.remove(0), decode_schedulers.remove(1)];
    let mut lender_owner = lend_two_pages(&mut both, &prefill_opened, |units| {
        write_pages(&File::from(lent.try_clone().unwrap()), units, (0, HEADS));
    });
    lender_owner.endpoint = Some(lender.tcp.clone());
    let [_, decode] = both;
    // The engines, ranks and schedulers serve on while the test holds them.
    let held: Vec<Box<dyn std::any::Any>> = vec![
        Box::new(prefill),
        Box::new(first),
        Box::new(second),
        Box::new(prefill_engine),
        Box::new(decode_engine),
        Box::new(prefill_schedulers),
        Box::new(decode_schedulers),
    ];
    (decode, lender_owner, [first_storage, second_storage], held)
}

#[test]
#[ignore = "requires NIXL"]
fn an_import_reads_a_lend_of_another_host_through_this_host_s_transfer_server() {
    let lender = network_server();
    let importer = network_server();
    let (mut decode, lent, [first, second], _held) = two_hosts(&lender, &importer);

    // This host's Transfer Server READs each head from the lender's host into its rank.
    let import = Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 0, 2)],
        lender: lent.clone(),
        push: false,
        transport: storage::runtime::transport_code(evoserve::kv::Transport::Nixl),
        trace: 0,
    };
    let units = imported_units(decode.ask(import));
    assert_imported(&[&first, &second], &units);

    // The import returned the lend there: another import of it fails.
    let again = Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 2, 2)],
        lender: lent,
        push: false,
        transport: storage::runtime::transport_code(evoserve::kv::Transport::Nixl),
        trace: 0,
    };
    assert_eq!(decode.ask(again), Completion::Failed);
}

#[test]
#[ignore = "requires NIXL"]
fn an_import_pushed_from_another_host_is_written_by_that_host_s_transfer_server() {
    let lender = network_server();
    let importer = network_server();
    let (mut decode, lent, [first, second], _held) = two_hosts(&lender, &importer);

    // The lender's host's Transfer Server WRITEs each head into this host's ranks.
    let import = Request::Import {
        owner: OwnerId(2),
        tables: vec![(KV, 0, 2)],
        lender: lent,
        push: true,
        transport: storage::runtime::transport_code(evoserve::kv::Transport::Nixl),
        trace: 0,
    };
    let units = imported_units(decode.ask(import));
    assert_imported(&[&first, &second], &units);
}

/// The group that writes products in the main process of the session's
/// host, and the group that reads them in the main process of another host.
const WRITER: GroupId = GroupId(0);
const READER: GroupId = GroupId(1);

/// The class of products, sized, in units of 256 bytes.
const PRODUCT: u8 = 0;

/// The indices of [`processes`]' product buffers.
const WRITTEN: usize = 2;
const RECEIVING: usize = 3;
/// The index of the reader's arena, which a crossing writes nothing in.
const READ_PAGES: usize = 4;

/// The layout of an epoch whose main processes lie on two hosts: the
/// writer's rank backs products in the product buffer of process `a`, and
/// the reader's ranks, in process `b`, read them there, receiving them in
/// the product buffer of the reader's rank there. Each group has an arena its scheduler's
/// allocator places pages in; the writer's is its product buffer, and the reader receives a
/// crossing's copy in units of its own product buffer.
fn processes() -> Open {
    let region =
        |name: &str, unit_bytes, reserved, units, memory: &str| ::storage::runtime::Region {
            name: name.into(),
            tier: Medium::Device,
            space: name.into(),
            unit_bytes,
            part_bytes: unit_bytes,
            reserved,
            units,
            limit: reserved + units,
            segments: Vec::new(),
            memory: memory.into(),
        };
    let group = |id, memory: &str, slots, regions, receives| Group {
        id,
        memory: memory.into(),
        slots,
        regions,
        receives,
        parts: Vec::new(),
    };
    Open {
        oldest: VERSIONS.oldest(),
        newest: Some(VERSIONS.newest()),
        epoch: 0,
        trial: false,
        regions: vec![
            region("rows a", 8, 1, 2, ""),
            region("rows b", 8, 1, 2, ""),
            region("products a", 256, 0, 4, "process a"),
            region("products b", 256, 0, 4, "process b"),
            region("pages b", 256, 0, 4, "process b"),
        ],
        classes: vec![Class {
            units: 0,
            host: None,
            tensors: [1; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PRODUCT_BYTES, UNIT_BYTES)],
        }],
        trajectory: PRODUCT,
        groups: vec![
            group(
                WRITER,
                "process a",
                0,
                vec![vec![WRITTEN as u8]],
                Vec::new(),
            ),
            group(
                READER,
                "process b",
                1,
                vec![vec![READ_PAGES as u8]],
                vec![vec![RECEIVING as u8]],
            ),
        ],
        schedulers: vec![vec![WRITER], vec![READER]],
    }
}

/// The bytes of a unit of the product buffers, and of a product: two units.
const UNIT_BYTES: u64 = 256;
const PRODUCT_BYTES: u64 = 2 * UNIT_BYTES;

/// The writer's scheduler of [`processes`], whose allocator answers for its product buffer of
/// four units.
fn product_scheduler(mut schedulers: Vec<Scheduler>, written: u8) -> Scheduler {
    let mut writer = schedulers.remove(0);
    writer.arena(written, 4 * UNIT_BYTES);
    writer
}

/// The product at unit `first` of the product buffer numbered `region`.
fn product(region: u8, first: u32) -> Page {
    Page {
        arena: u32::from(region),
        offset: u64::from(first) * UNIT_BYTES,
        bytes: PRODUCT_BYTES,
    }
}

/// Where a rank's product buffer of four units of 256 bytes lies: in the
/// host tensor `key`.
fn products(key: Key) -> Vec<UnitRun> {
    vec![UnitRun {
        field: "products".into(),
        key,
        location: Location::Host { numa_node: None },
        first: 0,
        count: 4,
        offset: 0,
        bytes: 256,
    }]
}

#[test]
#[ignore = "requires NIXL"]
fn a_crossing_copies_a_product_into_a_main_process_of_another_host_through_that_host_s_transfer_server()
 {
    let here = network_server();
    let there = network_server();

    // The writer's rank, on the session's host, and the reader's, on the
    // other, each hold a product buffer in storage of its own, retained by
    // its host's Storage Server; the head states where the reader's lies.
    let buffers = [memfd(&[0; 1024]), memfd(&[0; 1024])];
    let mut ranks = Vec::new();
    // The storages each host's server created for the buffers, which its copies write.
    let mut stored = Vec::new();
    let mut claims = Vec::new();
    for ((server, group, name), buffer) in [(&here, "writer", 10), (&there, "reader", 11)]
        .into_iter()
        .zip(&buffers)
    {
        let claim = peer_head(&server.socket)
            .claim(Claimant::Head, 0, vec![scope(group, 0)], Vec::new())
            .unwrap();
        claims.push(claim);
        let mut worker = rank(&server.socket, group, 0, claim);
        let buffer_tensor = tensor(key(name), "products", 0, 0, Sharing::Private);
        let created = worker
            .put_whole(vec![buffer_tensor], &[(host(1024), buffer.as_fd())])
            .unwrap();
        stored.extend(created);
        ranks.push(worker);
    }
    ranks[0]
        .place(
            "products a".into(),
            "process a".into(),
            0,
            products(key(10)),
            None,
        )
        .unwrap();
    let mut engine = engine_head(&here.socket, 0, claims[0]);
    let (opened, descriptors) = engine.open_pool(processes()).unwrap();
    engine
        .place_remote(
            "products b".into(),
            "process b".into(),
            0,
            there.tcp.clone(),
            products(key(11)),
            None,
        )
        .unwrap();
    let (written, receiving) = (opened.regions[WRITTEN].0, opened.regions[RECEIVING].0);
    let writer = &mut product_scheduler(Scheduler::all(&opened, descriptors), written);

    // The writer's batch wrote a product of two units in its rank's buffer.
    writer.ask(Request::Attach {
        owner: OwnerId(1),
        group: WRITER,
    });
    let placed = vec![(PRODUCT, 0, vec![product(written, 0)])];
    assert_eq!(writer.grow(1, WRITER, 1, 1), Some(placed));
    writer.complete_batches(0, 1);
    let product = pattern(512, 7);
    stored[0].write_all_at(&product, 0).unwrap();

    // The crossing takes a run in the reader's buffer, which the other
    // host's Transfer Server fills from this host's.
    let crossing = Request::Replicate {
        owner: OwnerId(1),
        class: PRODUCT,
        at: 0,
        from: written,
        group: READER,
        after: Vec::new(),
    };
    assert_eq!(writer.ask(crossing), replicated(receiving, 0));
    assert_eq!(read(&stored[1], 0, 512), product);
    assert_eq!(read(&stored[1], 512, 512), [0; 512], "only the run moves");
}

/// Another host's Storage Server as this host's helpers reach it: a listener on the loopback
/// address on which the test plays that server's part.
struct Peer(TcpListener);

impl Peer {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        Self(listener)
    }

    fn endpoint(&self) -> String {
        self.0.local_addr().unwrap().to_string()
    }

    /// The next helper's connection, within the tests' patience: its hello welcomed, and the
    /// transfer it submits accepted as the task `task` of that host's Transfer Server.
    fn accept(&self, task: u64) -> Connection {
        let deadline = Instant::now() + crate::PATIENCE;
        let stream = loop {
            match self.0.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "no helper connected");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("accepting a helper: {error}"),
            }
        };
        stream.set_nonblocking(false).unwrap();
        let mut connection = Connection::new(stream).unwrap();
        // The helper proves the deployment's peer secret, as every connection from another
        // host does.
        let ClientMessage::Hello(hello) = connection.recv(crate::PATIENCE).unwrap().unwrap() else {
            panic!("the helper said no hello");
        };
        let nonce = [9; 32];
        connection
            .send(&ServerMessage::Challenge { nonce })
            .unwrap();
        let ClientMessage::Proof(proof) = connection.recv(crate::PATIENCE).unwrap().unwrap() else {
            panic!("the helper proved nothing");
        };
        assert!(proof.matches(&hello.proof(&PEER_SECRET, &nonce).unwrap()));
        connection
            .send(&ServerMessage::Welcome(Welcome::Accepted))
            .unwrap();
        let ClientMessage::Request {
            id,
            request: protocol::Request::Submit { .. },
        } = connection.recv(crate::PATIENCE).unwrap().unwrap()
        else {
            panic!("the helper submitted no transfer");
        };
        let submitted = Response::Submitted { task };
        connection
            .send(&ServerMessage::Response {
                id,
                response: submitted,
            })
            .unwrap();
        connection
    }
}

/// That host's report of the end of its task `task`.
fn report_end(connection: &mut Connection, task: u64, status: TaskStatus) {
    let ended = Event::TaskEnded {
        task,
        bytes: 0,
        status,
    };
    connection.send(&ServerMessage::Event(ended)).unwrap();
}

/// A crossing of the product at `at` from the writer's region `from` to the reader.
fn crossing(at: u32, from: u8) -> Request {
    Request::Replicate {
        owner: OwnerId(1),
        class: PRODUCT,
        at,
        from,
        group: READER,
        after: Vec::new(),
    }
}

/// The crossing's reply of the product it filled in the receiving buffer `receiving` from unit
/// `first`.
fn replicated(receiving: u8, first: u32) -> Completion {
    Completion::Replicated {
        pages: vec![product(receiving, first)],
    }
}

/// Whether the buffer pool of `server` lists a copy of the request `request` in flight.
fn copying(server: &Running, request: RequestId) -> bool {
    listed(&server.socket)
        .copies
        .iter()
        .any(|copy| copy.request == request.0)
}

/// The writer of [`processes`] on `here`, whose reader's rank lies on the host at `peer`: the
/// writer's rank holds its product buffer here, and the head states where the reader's lies.
/// The writer's owner 1 holds a product of two units at positions 0 and 1. Returns the writer's
/// scheduler, the numbers of the written and the receiving buffers, and what the server serves
/// on while the test holds it.
fn writing_for(here: &Running, peer: &str) -> (Scheduler, u8, u8, Vec<Box<dyn std::any::Any>>) {
    let buffer = memfd(&[0; 1024]);
    let claim = peer_head(&here.socket)
        .claim(Claimant::Head, 0, vec![scope("writer", 0)], Vec::new())
        .unwrap();
    let mut worker = rank(&here.socket, "writer", 0, claim);
    let products_tensor = tensor(key(10), "products", 0, 0, Sharing::Private);
    let buffer = worker
        .put_whole(vec![products_tensor], &[(host(1024), buffer.as_fd())])
        .unwrap()
        .remove(0);
    worker
        .place(
            "products a".into(),
            "process a".into(),
            0,
            products(key(10)),
            None,
        )
        .unwrap();
    let mut engine = engine_head(&here.socket, 0, claim);
    let (opened, descriptors) = engine.open_pool(processes()).unwrap();
    engine
        .place_remote(
            "products b".into(),
            "process b".into(),
            0,
            peer.to_owned(),
            products(key(11)),
            None,
        )
        .unwrap();
    let (written, receiving) = (opened.regions[WRITTEN].0, opened.regions[RECEIVING].0);
    let mut writer = product_scheduler(Scheduler::all(&opened, descriptors), written);
    writer.ask(Request::Attach {
        owner: OwnerId(1),
        group: WRITER,
    });
    let placed = vec![
        (PRODUCT, 0, vec![product(written, 0)]),
        (PRODUCT, 1, vec![product(written, 2)]),
    ];
    assert_eq!(writer.grow(1, WRITER, 1, 2), Some(placed));
    // The batch that writes them completes, so a crossing reads what it wrote.
    writer.complete_batches(0, 1);
    let held: Vec<Box<dyn std::any::Any>> =
        vec![Box::new(buffer), Box::new(worker), Box::new(engine)];
    (writer, written, receiving, held)
}

/// A crossing into a main process of another host whose server disconnects mid-copy never
/// reported the copy's end, which that host's Transfer Server may still be writing: the crossing
/// fails at once, and the units it writes are given to no other crossing, before or after the
/// server passes itself on across an exec. No NIXL: the other host is the test's.
#[test]
fn a_crossing_whose_peer_disconnects_mid_copy_keeps_its_destination_held() {
    let mut here = Running::start();
    let peer = Peer::new();
    let (mut writer, written, receiving, _held) = writing_for(&here, &peer.endpoint());

    let lost = writer.submit(crossing(0, written));
    drop(peer.accept(1));
    assert_eq!(writer.next(), (lost, Completion::Failed));
    assert!(copying(&here, lost), "the lost crossing's copy was let go");

    // The next crossing is given the receiving region's other units, not the lowest ones, which
    // the lost crossing holds.
    let next = writer.submit(crossing(1, written));
    let mut second = peer.accept(2);
    report_end(&mut second, 2, TaskStatus::Complete);
    assert_eq!(writer.next(), (next, replicated(receiving, 2)));

    // The server passes itself on with the lost crossing, which its successor still holds.
    here.exec(None);
    assert!(copying(&here, lost));
    let refused = Completion::Refused {
        cause: Cause::Position,
    };
    assert_eq!(writer.ask(crossing(0, written)), refused);
}

/// A crossing whose copy that host's Transfer Server reports lost (it did not see the copy's
/// READs or WRITEs end) fails at once, and the units it writes stay held: the copy may still
/// write them. No NIXL: the other host is the test's.
#[test]
fn a_crossing_whose_copy_the_peer_reports_lost_keeps_its_destination_held() {
    let here = Running::start();
    let peer = Peer::new();
    let (mut writer, written, receiving, _held) = writing_for(&here, &peer.endpoint());

    let lost = writer.submit(crossing(0, written));
    let mut first = peer.accept(1);
    let unseen = TaskStatus::Lost {
        message: "a WRITE was not seen to end".into(),
    };
    report_end(&mut first, 1, unseen);
    assert_eq!(writer.next(), (lost, Completion::Failed));
    assert!(copying(&here, lost), "the lost crossing's copy was let go");

    let next = writer.submit(crossing(1, written));
    let mut second = peer.accept(2);
    report_end(&mut second, 2, TaskStatus::Complete);
    assert_eq!(writer.next(), (next, replicated(receiving, 2)));
}

/// A crossing into a main process of another host whose copy has not ended by its deadline
/// fails then and is cancelled there, but the units it writes stay held until that host reports
/// the copy's end, and only then are given to another crossing. No NIXL: the other host is the
/// test's.
#[test]
fn a_crossing_s_destination_is_given_again_only_after_its_end_is_reported() {
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: 0,
            transfer_deadline_s: 1,
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    let here = Running::with_settings(settings);
    let peer = Peer::new();
    let (mut writer, written, receiving, _held) = writing_for(&here, &peer.endpoint());

    let late = writer.submit(crossing(0, written));
    let mut first = peer.accept(1);
    assert_eq!(writer.next(), (late, Completion::Failed));
    let cancelled = first.recv::<ClientMessage>(crate::PATIENCE).unwrap();
    assert!(
        matches!(
            cancelled,
            Some(ClientMessage::Request {
                request: protocol::Request::Cancel { ref tasks, .. },
                ..
            }) if *tasks == [1]
        ),
        "{cancelled:?}"
    );

    let next = writer.submit(crossing(1, written));
    let mut second = peer.accept(2);
    report_end(&mut second, 2, TaskStatus::Complete);
    assert_eq!(writer.next(), (next, replicated(receiving, 2)));
    assert!(
        copying(&here, late),
        "a cancelled crossing's copy was let go"
    );

    // That host's report of the cancelled copy's end releases its units.
    report_end(&mut first, 1, TaskStatus::Cancelled);
    let deadline = Instant::now() + crate::PATIENCE;
    while copying(&here, late) {
        assert!(
            Instant::now() < deadline,
            "the reported end released nothing"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let again = writer.submit(crossing(0, written));
    let mut third = peer.accept(3);
    report_end(&mut third, 3, TaskStatus::Complete);
    assert_eq!(writer.next(), (again, replicated(receiving, 0)));
}
