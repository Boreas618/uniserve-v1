//! The handover between two servers of this process, each standing for its own process: the
//! predecessor runs under its control and the successor takes it over on a thread of its own
//! across a socket pair, as the predecessor's owner and the successor's process would.

use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ::storage::Claimant;
use ::storage::protocol::{Key, Location, Mode, PeerSecret, Role, StorageTag};
use ::storage::runtime::{
    Class, Completion, Group, GroupId, Medium, Open, OwnerId, Region, Request, RequestId,
};

use super::super::Control;
use super::super::tests::{
    Claimed, allocate_on, bound, claimed, hello, publish, running, server_on, transfer_server,
};
use super::*;

/// The predecessor's thread, as [`running`] runs it.
type Running = JoinHandle<(bool, SocketLock)>;

/// Asks the server `control` runs to switch over on a fresh socket pair: the successor's
/// end of the pair, and where the outcome is told.
fn switch_over(control: &Control) -> (UnixStream, mpsc::Receiver<Result<(), String>>) {
    let (ours, theirs) = UnixStream::pair().unwrap();
    let (outcome, told) = mpsc::channel();
    control.switch_to(Switchover {
        channel: ours,
        settings: None,
        outcome,
    });
    (theirs, told)
}

/// A successor taking the server over at `channel`, on a thread of its own.
fn succeeding(channel: UnixStream) -> JoinHandle<io::Result<Succession>> {
    std::thread::spawn(move || Server::succeed(channel, "node".to_owned(), None))
}

/// Ends a handover whose successor `successor` serves, as `told` tells: the predecessor's thread
/// ended having handed over and lets go of the socket without removing it, and the successor
/// serves under a control of its own. Returns the successor's thread and control, and the
/// highest epoch it found for each deployment.
fn served(
    predecessor: Running,
    told: &mpsc::Receiver<Result<(), String>>,
    successor: JoinHandle<io::Result<Succession>>,
) -> (Running, Arc<Control>, Vec<(String, u64)>) {
    assert_eq!(told.recv().unwrap(), Ok(()));
    let (handed, lock) = predecessor.join().unwrap();
    assert!(handed, "the predecessor ended without switching over");
    drop(lock.disarm());
    let Succession {
        server,
        lock,
        highest,
    } = successor.join().unwrap().unwrap();
    let control = Arc::new(Control::new().unwrap());
    (
        running(server, Arc::clone(&control), lock),
        control,
        highest,
    )
}

/// Hands the server `control` runs on `predecessor` over to a successor of this process.
fn handed(predecessor: Running, control: &Control) -> (Running, Arc<Control>, Vec<(String, u64)>) {
    let (theirs, told) = switch_over(control);
    served(predecessor, &told, succeeding(theirs))
}

/// The next completion on the engine's end of a queue pair, within ten seconds.
fn completion(pair: &mut ::storage::QueuePair) -> (RequestId, Completion) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut record = Vec::new();
    loop {
        let seen = pair.signals();
        if pair.next_completion(&mut record).unwrap() {
            return Completion::decode(&record).unwrap();
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        let woken = pair.wait(::storage::Interest::RECORDS, seen, Some(remaining));
        assert!(woken.unwrap(), "no completion arrived");
    }
}

/// Submits `request` under the number `number` on the engine's end of `pair`.
fn submit(pair: &mut ::storage::QueuePair, number: u64, request: Request) {
    let mut record = Vec::new();
    request.encode(RequestId(number), &mut record);
    assert!(pair.submit(&record).unwrap());
}

/// An engine's session of the deployment `model` at epoch 0 with one group of one slot over a
/// KV arena of four 64-byte pages.
struct Session {
    /// The daemon's connection, which holds the claim the session opened under.
    _daemon: ::storage::Client,
    engine: ::storage::Client,
    pair: ::storage::QueuePair,
    /// The pair's register of completed batches.
    completed: usize,
    /// The KV arena's number.
    arena: u32,
}

/// Opens a [`Session`] on the server at `socket`.
fn session(socket: &std::path::Path) -> Session {
    session_in(socket, runtime::VERSIONS).0
}

fn session_in(socket: &std::path::Path, versions: runtime::Versions) -> (Session, Option<u32>) {
    let region = |name: &str, units| Region {
        name: name.into(),
        tier: Medium::Device,
        space: name.into(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved: 1,
        units,
        limit: units + 1,
        segments: Vec::new(),
        memory: String::new(),
    };
    let mut open = Open {
        oldest: versions.oldest(),
        newest: Some(versions.newest()),
        epoch: 0,
        trial: false,
        regions: vec![region("units", 4), region("rows", 2)],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: Some(::storage::runtime::Context::Appended { positions: 64 }),
            pages: vec![(64, 64)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "gpu0".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    // The KV arena numbers its pages from its first byte: it reserves no unit.
    open.regions[0].reserved = 0;
    // The daemon's claim, under which the engine's main process opens its session.
    let mut daemon = ::storage::Client::connect(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let claim = daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    let mut engine = ::storage::Client::connect(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: Some(claim),
        },
    )
    .unwrap();
    let (opened, descriptors) = engine.open_pool(open).unwrap();
    let version = opened.version;
    let pair = ::storage::QueuePair::open(descriptors.into_iter().next().unwrap(), true).unwrap();
    let completed = opened.registers[0].completed[0] as usize;
    let arena = u32::from(opened.regions[0].0);
    (
        Session {
            _daemon: daemon,
            engine,
            pair,
            completed,
            arena,
        },
        version,
    )
}

/// The pool's question to the queue pair's allocator, under request number 0, for one page: its
/// number, and what it states the arena holds when the allocator answers its first.
fn asked(pair: &mut ::storage::QueuePair) -> (u64, Option<Vec<::storage::runtime::Page>>) {
    let (number, question) = completion(pair);
    assert_eq!(number, RequestId(0));
    let Completion::Upcall {
        question,
        migrate: false,
        demands,
        held,
        ..
    } = question
    else {
        panic!("the pool asked {question:?}");
    };
    assert_eq!(demands.len(), 1);
    (question, held)
}

/// The allocator's answer to the pool's question `question`: `offset` for its one page.
fn answer(question: u64, offset: u64) -> Request {
    Request::Reply {
        question,
        offsets: vec![Some(offset)],
        moves: Vec::new(),
    }
}

/// The successor serves what the predecessor held: its clients' connections, the tensors they
/// put, the claims and publications, the quota and its reservations and the listening socket,
/// and it finds the highest epoch the ledger names.
#[test]
fn a_successor_serves_what_the_server_held() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);

    let Claimed {
        mut head,
        mut worker,
        scope,
        claim,
    } = claimed(&path, 0);
    head.publish(vec![0]).unwrap();
    publish(&mut worker, Key([1; 32]), "weight");
    // The worker reserves its process storage on a GPU under a quota.
    let gpu = [9; 16];
    worker
        .reserve(gpu, 1000, Some(700), vec![(StorageTag::Process, 300)])
        .unwrap();
    // A committed replica shares its output; a candidate's output is still private when both
    // kinds cross the handover.
    for epoch in [2, 3] {
        head.claim(Claimant::Head, epoch, vec![scope.clone()], Vec::new())
            .unwrap();
        let mut replica = ::storage::Client::connect(
            &path,
            Role::Worker {
                scope: scope.clone(),
                generation: 1,
                claim,
                epoch,
            },
        )
        .unwrap();
        publish(&mut replica, Key([epoch as u8; 32]), "replica_weight");
    }
    head.publish(vec![2]).unwrap();

    let (thread, control, highest) = handed(thread, &control);
    assert_eq!(highest, vec![("model".to_owned(), 3)]);

    // The same connections go on: the worker finds its tensor, the head still holds the claim,
    // and a new client reaches the socket.
    let (got, _) = worker
        .get(vec![Key([1; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty());
    assert_eq!(head.list().unwrap().deployments.len(), 1);
    let mut operator = ::storage::Client::connect(&path, Role::Operator).unwrap();
    let listing = operator.list().unwrap();
    assert_eq!(listing.tensors.len(), 3);
    assert_eq!(listing.deployments.len(), 1);
    let (got, _) = worker
        .get(vec![Key([2; 32]), Key([3; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert_eq!(got.missing, vec![Key([3; 32])]);
    head.publish(vec![3]).unwrap();
    let (got, _) = worker
        .get(vec![Key([3; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty());
    // The quota goes on too: its limit and the worker's reservation, which the successor holds
    // against a reservation past the quota.
    let quotas = worker.usage(vec![gpu]).unwrap().quotas;
    assert_eq!(quotas.len(), 1);
    assert_eq!((quotas[0].limit, quotas[0].usage()), (Some(700), 300));
    let refused = worker.reserve(gpu, 1000, None, vec![(StorageTag::Staging, 401)]);
    assert!(
        matches!(
            refused,
            Err(::storage::Error::Server {
                kind: ::storage::protocol::ErrorKind::Quota,
                ..
            })
        ),
        "{refused:?}"
    );

    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A storage whose allocation is under way when the handover begins is not pre-copied: the
/// boundary waits for the allocation's answer and carries the storage, which its client then
/// fills and publishes on the successor; the Transfer Server's connection passes over too.
#[test]
fn a_storage_allocated_during_the_copy_travels_with_the_boundary() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let mut server = server_on(listener);
    let channel = transfer_server(&mut server);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server, Arc::clone(&control), lock);
    let mut transfer = hello(channel);

    let Claimed {
        mut head,
        mut worker,
        ..
    } = claimed(&path, 1);
    head.publish(vec![1]).unwrap();
    publish(&mut worker, Key([1; 32]), "weight");
    let gpu = [7; 16];
    let (noted, _) = transfer
        .call(
            &::storage::protocol::Request::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: Vec::new(),
                platform: None,
                granularities: vec![(gpu, 64)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(noted, ::storage::protocol::Response::Noted));
    worker
        .reserve(gpu, 4096, None, vec![(StorageTag::Process, 100)])
        .unwrap();

    // The device allocation waits for the Transfer Server's answer while the handover begins.
    let allocating = std::thread::spawn(move || {
        let allocated = worker.allocate(Location::Device { gpu }, 256, None);
        (worker, allocated)
    });
    let event = transfer
        .wait_next_event(None, Some(Instant::now() + Duration::from_secs(5)))
        .unwrap();
    let ::storage::client::Wait::Done((
        ::storage::protocol::Event::Allocate { request, bytes, .. },
        _,
    )) = event
    else {
        panic!("expected Event::Allocate, got {event:?}");
    };
    let (theirs, told) = switch_over(&control);
    let successor = succeeding(theirs);
    // No boundary while the allocation's answer is out.
    assert!(matches!(
        told.recv_timeout(Duration::from_millis(200)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    let memfd = crate::memory::shared_memory("test-alloc", bytes, None, false)
        .unwrap()
        .0;
    let (noted, _) = transfer
        .call(
            &::storage::protocol::Request::Allocated {
                request,
                bytes,
                fabric: None,
                failure: None,
            },
            &[memfd.as_fd()],
        )
        .unwrap();
    assert!(matches!(noted, ::storage::protocol::Response::Noted));
    let (mut worker, allocated) = allocating.join().unwrap();
    let (storage, _, _) = allocated.unwrap();

    let (thread, control, _) = served(thread, &told, successor);

    // The successor holds the allocated storage under its number: the worker puts a tensor in it.
    worker
        .put(
            vec![storage],
            vec![::storage::protocol::TensorRecord {
                key: Key([2; 32]),
                name: "device".into(),
                storage: 0,
                offset: 0,
                bytes: 256,
                dtype: "uint8".into(),
                shape: vec![256],
                strides: vec![1],
                access: ::storage::protocol::Sharing::Shared,
            }],
        )
        .unwrap();
    let (got, _) = worker
        .get(vec![Key([1; 32]), Key([2; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty(), "{got:?}");
    // The Transfer Server's connection serves the successor's next allocation.
    let allocating = std::thread::spawn(move || {
        let allocated = worker.allocate(Location::Device { gpu }, 128, None);
        (worker, allocated)
    });
    assert_eq!(allocate_on(&mut transfer), (gpu, 128));
    let (_worker, allocated) = allocating.join().unwrap();
    assert!(allocated.is_ok(), "{allocated:?}");

    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// An engine's session goes on across a handover: its queue pair keeps its indices, a commit
/// taken before the handover takes effect after it when its stamp is reached, and the
/// allocator's answer to a question asked before the handover places its page after it, while
/// an answer to a question never asked is dropped.
#[test]
fn a_session_survives_a_handover_with_a_request_deferred_across_it() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);

    let Session {
        _daemon,
        mut engine,
        mut pair,
        completed,
        arena,
    } = session(&path);
    let page = |offset| ::storage::runtime::Page {
        arena,
        offset,
        bytes: 64,
    };

    submit(
        &mut pair,
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    submit(
        &mut pair,
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 64)])],
        },
    );
    assert_eq!(
        completion(&mut pair),
        (RequestId(1), Completion::Attached { slot: 1 })
    );
    let (first, held) = asked(&mut pair);
    assert_eq!(held, Some(Vec::new()));
    submit(&mut pair, 3, answer(first, 0));
    assert_eq!(
        completion(&mut pair),
        (
            RequestId(2),
            Completion::Place {
                owner: OwnerId(1),
                through: 64,
                blocks: vec![(0, 0, vec![page(0)])],
            }
        )
    );
    submit(
        &mut pair,
        4,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([7; 32]),
            tokens: 64,
            after: vec![(GroupId(0), 2)],
        },
    );
    // The owner's next page is asked, and the question left unanswered.
    submit(
        &mut pair,
        5,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(1), vec![(0, 128)])],
        },
    );
    let (second, held) = asked(&mut pair);
    assert_eq!(held, None);

    // The handover: the question stays unanswered and the commit waits for batch 2, in the pool
    // the successor took over.
    let (thread, control, _) = handed(thread, &control);

    // An answer to a question the pool never asked is dropped; the allocator's answer to the one
    // it asked before the handover places the page.
    submit(&mut pair, 6, answer(second + 1_000, 128));
    submit(&mut pair, 7, answer(second, 64));
    assert_eq!(
        completion(&mut pair),
        (
            RequestId(5),
            Completion::Place {
                owner: OwnerId(1),
                through: 128,
                blocks: vec![(0, 1, vec![page(64)])],
            }
        )
    );

    // The workers complete batch 2 after the handover, and submit more.
    pair.register(completed).store(2, Ordering::Release);
    pair.notify_registers();
    assert_eq!(completion(&mut pair), (RequestId(4), Completion::Committed));
    // At the step's end the allocator is asked for the moves it wants on its own; it wants none.
    let (number, migrate) = completion(&mut pair);
    let Completion::Upcall {
        question,
        migrate: true,
        demands,
        held: None,
        ..
    } = migrate
    else {
        panic!("the pool asked {migrate:?}");
    };
    assert_eq!((number, demands.len()), (RequestId(0), 0));
    submit(
        &mut pair,
        8,
        Request::Reply {
            question,
            offsets: Vec::new(),
            moves: Vec::new(),
        },
    );
    submit(&mut pair, 9, Request::List);
    let listing = Completion::Listing {
        keys: vec![(Key([7; 32]), 0, 64, 0b001, 0b01, 0)],
    };
    assert_eq!(completion(&mut pair), (RequestId(9), listing));
    submit(
        &mut pair,
        10,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    assert_eq!(completion(&mut pair), (RequestId(10), Completion::Done));
    let listing = engine.list().unwrap();
    let groups = listing.buffer_pools.iter().flat_map(|pool| &pool.groups);
    assert_eq!(groups.map(|group| group.completed).collect::<Vec<_>>(), [2]);
    engine.close_pool().unwrap();

    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A successor that refuses the versions leaves the server serving as it was, the refusal told
/// to the owner; a later handover to a successor that takes it over goes through.
#[test]
fn a_successor_refusing_the_versions_leaves_the_server_serving() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);
    let Claimed {
        mut head,
        mut worker,
        ..
    } = claimed(&path, 0);
    head.publish(vec![0]).unwrap();
    publish(&mut worker, Key([1; 32]), "weight");

    // A successor of another build reads the versions and refuses them.
    let (theirs, told) = switch_over(&control);
    let mut successor = Connection::new(theirs).unwrap();
    let (message, _) = successor.recv_next_with::<Message>().unwrap();
    assert!(matches!(message, Message::Versions { .. }));
    successor
        .deliver(&SuccessionReply::Refused {
            reason: "protocol 99".into(),
        })
        .unwrap();
    let refusal = told.recv().unwrap().unwrap_err();
    assert!(refusal.contains("protocol 99"), "{refusal}");

    // The server serves on.
    publish(&mut worker, Key([2; 32]), "second");
    let (got, _) = worker
        .get(vec![Key([1; 32]), Key([2; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty());

    let (thread, control, _) = handed(thread, &control);
    let (got, _) = worker
        .get(vec![Key([1; 32]), Key([2; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty());
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A successor that refuses the boundary leaves the server serving everything it held: its
/// clients' connections, which the boundary took, and its pools, whose thread the boundary
/// stopped. A later handover to a successor that takes it over goes through.
#[test]
fn a_successor_refusing_the_boundary_leaves_the_server_serving() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);
    let Session {
        _daemon,
        mut engine,
        mut pair,
        ..
    } = session(&path);
    submit(
        &mut pair,
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert_eq!(
        completion(&mut pair),
        (RequestId(1), Completion::Attached { slot: 1 })
    );

    // A successor accepts the versions, reads the pre-copy and refuses the boundary.
    let (theirs, told) = switch_over(&control);
    let mut successor = Connection::new(theirs).unwrap();
    let mut boundary = false;
    while !boundary {
        let (message, _) = successor.recv_next_with::<Message>().unwrap();
        match message {
            Message::Versions { .. } => successor.deliver(&SuccessionReply::Accepted).unwrap(),
            Message::Ledger(snapshot) => {
                successor
                    .deliver(&SuccessionReply::Prepared(snapshot.version))
                    .unwrap();
            }
            Message::Boundary(_) => boundary = true,
            Message::Storages(_) | Message::Pool { .. } | Message::Log { .. } => {}
        }
    }
    successor
        .deliver(&SuccessionReply::Refused {
            reason: "the state does not take".into(),
        })
        .unwrap();
    let refusal = told.recv().unwrap().unwrap_err();
    assert!(refusal.contains("the state does not take"), "{refusal}");

    // The clients' connections and the pool serve on.
    assert_eq!(engine.list().unwrap().buffer_pools.len(), 1);
    submit(&mut pair, 2, Request::List);
    assert_eq!(
        completion(&mut pair),
        (RequestId(2), Completion::Listing { keys: Vec::new() })
    );

    let (thread, control, _) = handed(thread, &control);
    submit(&mut pair, 3, Request::List);
    assert_eq!(
        completion(&mut pair),
        (RequestId(3), Completion::Listing { keys: Vec::new() })
    );
    assert_eq!(engine.list().unwrap().buffer_pools.len(), 1);
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A successor of this process taking the server over through a relay on `channel`, the
/// predecessor's end of the switchover: every frame passes as it was sent, but the boundary
/// arrives without its last descriptor, a queue pair's, so the successor restores the boundary
/// as far as the pools and refuses it there, as a successor that cannot take the pools over
/// does. Returns the successor's thread.
fn succeeding_without_a_queue_pair(channel: UnixStream) -> JoinHandle<io::Result<Succession>> {
    let (relayed, successor_end) = UnixStream::pair().unwrap();
    let mut from_predecessor = Connection::new(channel.try_clone().unwrap()).unwrap();
    let mut to_predecessor = Connection::new(channel).unwrap();
    let mut to_successor = Connection::new(relayed.try_clone().unwrap()).unwrap();
    let mut from_successor = Connection::new(relayed).unwrap();
    std::thread::spawn(move || {
        while let Ok((message, mut descriptors)) = from_predecessor.recv_next_with::<Message>() {
            if matches!(message, Message::Boundary(_)) {
                descriptors.pop();
            }
            if to_successor.send_owned(&message, descriptors).is_err() {
                return;
            }
        }
    });
    std::thread::spawn(move || {
        while let Ok((reply, _)) = from_successor.recv_next_with::<SuccessionReply>() {
            if to_predecessor.deliver(&reply).is_err() {
                return;
            }
        }
    });
    succeeding(successor_end)
}

/// A successor that refuses the boundary after restoring it as far as the pools leaves the
/// predecessor's socket and readiness record in place: a process that connects to the socket by
/// its path afterwards reaches the predecessor, which serves on, and a later handover goes
/// through.
#[test]
fn a_successor_refusing_the_boundary_leaves_the_socket_to_the_server() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);
    let Session {
        _daemon,
        engine: _engine,
        mut pair,
        ..
    } = session(&path);

    let (theirs, told) = switch_over(&control);
    let successor = succeeding_without_a_queue_pair(theirs);
    let refusal = told.recv().unwrap().unwrap_err();
    assert!(
        refusal.contains("the successor refuses the boundary"),
        "{refusal}"
    );
    assert!(successor.join().unwrap().is_err());

    // A process that connects by the socket's path finds the predecessor's record and is
    // served by it; the session it held serves on.
    assert!(
        service::host::running::<::storage::Settings>(&path)
            .unwrap()
            .is_some(),
        "the predecessor's readiness record is gone"
    );
    let mut operator = ::storage::Client::connect(&path, Role::Operator)
        .expect("a process connects to the predecessor by the socket's path");
    assert_eq!(operator.list().unwrap().buffer_pools.len(), 1);
    submit(&mut pair, 1, Request::List);
    assert_eq!(
        completion(&mut pair),
        (RequestId(1), Completion::Listing { keys: Vec::new() })
    );

    // A later handover goes through, and its successor serves on the same path.
    let (thread, control, _) = handed(thread, &control);
    let mut operator = ::storage::Client::connect(&path, Role::Operator)
        .expect("a process connects to the successor by the socket's path");
    assert_eq!(operator.list().unwrap().buffer_pools.len(), 1);
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A successor takes the server over when it speaks every version the connections and the
/// sessions agreed on and reads the pools' image format, and refuses it naming the version
/// otherwise.
#[test]
fn a_successor_goes_on_with_the_versions_its_windows_hold() {
    let protocol = VERSIONS.newest();
    let sessions = runtime::VERSIONS.newest();
    assert_eq!(speaks(&[protocol], &[sessions], FORMATS.newest()), Ok(()));

    let reason = speaks(&[protocol, protocol + 1], &[sessions], FORMATS.newest()).unwrap_err();
    assert!(
        reason.contains(&format!("protocol {}", protocol + 1)),
        "{reason}"
    );
    let older = runtime::VERSIONS.oldest() - 1;
    let reason = speaks(&[protocol], &[older], FORMATS.newest()).unwrap_err();
    assert!(reason.contains(&format!("version {older}")), "{reason}");
    let older_format = FORMATS.oldest() - 1;
    let reason = speaks(&[protocol], &[sessions], older_format).unwrap_err();
    assert!(
        reason.contains(&format!("format {older_format}")),
        "{reason}"
    );
    let reason = speaks(&[protocol], &[sessions], FORMATS.newest() + 1).unwrap_err();
    assert!(
        reason.contains(&format!("format {}", FORMATS.newest() + 1)),
        "{reason}"
    );
}

/// A ledger mutation arriving while the successor prepares a pre-copied ledger snapshot triggers
/// a fresh snapshot with the new storage descriptors before the boundary is placed.
#[test]
fn a_ledger_change_during_precopy_resyncs_before_the_boundary() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);

    let Claimed {
        mut head,
        mut worker,
        ..
    } = claimed(&path, 1);
    head.publish(vec![1]).unwrap();
    publish(&mut worker, Key([1; 32]), "before");

    // Intercept the successor channel until the first pre-copied `Message::Ledger` arrives,
    // mutate the ledger while `SyncingLedger` is waiting, then let a real successor take over.
    let (ours, theirs) = UnixStream::pair().unwrap();
    let (outcome, told) = mpsc::channel();
    control.switch_to(Switchover {
        channel: ours,
        settings: None,
        outcome,
    });
    let mut proxy = Connection::new(theirs).unwrap();
    let mut forwarded = Vec::new();
    let first_version = loop {
        let (message, descriptors) = proxy.recv_next_with::<Message>().unwrap();
        match message {
            Message::Versions { .. } => {
                proxy.deliver(&SuccessionReply::Accepted).unwrap();
                forwarded.push((message, descriptors));
            }
            Message::Ledger(snapshot) => {
                let version = snapshot.version;
                forwarded.push((Message::Ledger(snapshot), descriptors));
                break version;
            }
            other => forwarded.push((other, descriptors)),
        }
    };

    // Mutate the ledger while the predecessor is waiting for `Prepared(first_version)`.
    publish(&mut worker, Key([2; 32]), "during");
    proxy
        .deliver(&SuccessionReply::Prepared(first_version))
        .unwrap();

    // The predecessor must send a second `Message::Ledger` with a newer version before the
    // boundary, and a real successor replaying the whole stream must serve both tensors.
    let (real_ours, real_theirs) = UnixStream::pair().unwrap();
    let successor = succeeding(real_theirs);
    let mut real_link = Connection::new(real_ours).unwrap();
    let mut ledgers = 0usize;
    for (message, descriptors) in forwarded {
        if matches!(message, Message::Ledger(_)) {
            ledgers += 1;
        }
        let is_versions = matches!(message, Message::Versions { .. });
        let is_ledger = matches!(message, Message::Ledger(_));
        real_link.send_owned(&message, descriptors).unwrap();
        real_link.flush().unwrap();
        if is_versions || is_ledger {
            let _ = real_link.recv_next::<SuccessionReply>().unwrap();
        }
    }
    loop {
        let (message, descriptors) = proxy.recv_next_with::<Message>().unwrap();
        let is_ledger = matches!(message, Message::Ledger(_));
        let is_boundary = matches!(message, Message::Boundary(_));
        if is_ledger {
            ledgers += 1;
        }
        real_link.send_owned(&message, descriptors).unwrap();
        real_link.flush().unwrap();
        if is_ledger || is_boundary {
            let reply = real_link.recv_next::<SuccessionReply>().unwrap();
            proxy.deliver(&reply).unwrap();
            if is_boundary {
                break;
            }
        }
    }
    assert!(ledgers >= 2, "expected a ledger re-sync, saw {ledgers}");

    let (thread, control, _) = served(thread, &told, successor);
    let (got, _) = worker
        .get(vec![Key([1; 32]), Key([2; 32])], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.missing.is_empty(), "{got:?}");

    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// Regression for `#2082` Defect 5 (lender-side switchover): a live Storage Server switchover
/// must preserve `Sessions::peer_follow_borrows` in `succession::State` so that when a peer
/// returns its follow borrow after switchover, the successor releases ONLY the follow borrow
/// without calling `give_back` on the lender's standing final `Lend`.
#[test]
fn lender_switchover_preserves_peer_follow_borrows_release_safety() {
    let secret = PeerSecret([0x5A; 32]);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut server = server_on(listener);
    let tcp_ep = server.listen_tcp(tcp).unwrap();
    let tcp_addr = match tcp_ep {
        ::service::Endpoint::Tcp { host, port } => format!("{host}:{port}"),
        other => panic!("expected TCP endpoint, got {other:?}"),
    };
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server, Arc::clone(&control), lock);

    // Claim + open session + configure peer secret.
    let mut daemon = ::storage::Client::connect(
        &path,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let claim = daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    daemon.admit_peers(secret).unwrap();
    let mut engine = ::storage::Client::connect(
        &path,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: Some(claim),
        },
    )
    .unwrap();
    let region = |name: &str, units| ::storage::runtime::Region {
        name: name.into(),
        tier: Medium::Device,
        space: name.into(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved: 0,
        units,
        limit: units + 1,
        segments: Vec::new(),
        memory: String::new(),
    };
    let open = Open {
        oldest: runtime::VERSIONS.oldest(),
        newest: Some(runtime::VERSIONS.newest()),
        epoch: 0,
        trial: false,
        regions: vec![region("units", 4), region("rows", 2)],
        classes: vec![Class {
            units: 1,
            host: None,
            tensors: [0; 32],
            encoding: [0; 32],
            context: Some(::storage::runtime::Context::Appended { positions: 64 }),
            pages: vec![(64, 64)],
        }],
        trajectory: 0,
        groups: vec![Group {
            id: GroupId(0),
            memory: "gpu0".into(),
            slots: 1,
            regions: vec![vec![0]],
            receives: Vec::new(),
            parts: Vec::new(),
        }],
        schedulers: vec![vec![GroupId(0)]],
    };
    let (opened, descriptors) = engine.open_pool(open).unwrap();
    let mut pair =
        ::storage::QueuePair::open(descriptors.into_iter().next().unwrap(), true).unwrap();

    // Attach owner 1, grow 2 blocks, commit block 0.
    submit(
        &mut pair,
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert_eq!(
        completion(&mut pair),
        (RequestId(1), Completion::Attached { slot: 0 })
    );
    submit(
        &mut pair,
        2,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 128)])],
        },
    );
    let (number, upcall) = completion(&mut pair);
    assert_eq!(number, RequestId(0));
    let Completion::Upcall {
        question,
        migrate: false,
        demands,
        ..
    } = upcall
    else {
        panic!("expected Upcall for 2-block Grow, got {upcall:?}");
    };
    assert_eq!(demands.len(), 2);
    submit(
        &mut pair,
        3,
        Request::Reply {
            question,
            offsets: vec![Some(0), Some(64)],
            moves: Vec::new(),
        },
    );
    assert!(matches!(
        completion(&mut pair),
        (RequestId(2), Completion::Place { .. })
    ));
    submit(
        &mut pair,
        4,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: Key([0x41; 32]),
            tokens: 64,
            after: Vec::new(),
        },
    );
    assert_eq!(completion(&mut pair), (RequestId(4), Completion::Committed));

    // Peer opens `Request::Follow` BEFORE switchover.
    let mut follower = ::storage::Client::connect_peer(&tcp_addr, "model", &secret).unwrap();
    let followed = follower.follow("model".into(), opened.session, 1).unwrap();
    assert_eq!(followed.pages.len(), 1);

    // Perform live switchover while the peer follow connection is open!
    let (thread, control, _) = handed(thread, &control);

    // After switchover, prefill lends owner 1 with infinite lease -> peer receives FollowEnded.
    submit(
        &mut pair,
        5,
        Request::Lend {
            owner: OwnerId(1),
            lease: u64::MAX,
            after: Vec::new(),
        },
    );
    assert_eq!(completion(&mut pair), (RequestId(5), Completion::Done));

    // Peer returns its follow borrow AFTER switchover: because `peer_follow_borrows` survived
    // switchover, the successor MUST NOT call `give_back` on the standing final `Lend`!
    follower
        .give_back("model".into(), opened.session, 1)
        .unwrap();
    follower.close().unwrap();

    // A fresh peer `Request::Borrow` MUST still see the standing final `Lend` with both blocks!
    let mut final_borrower = ::storage::Client::connect_peer(&tcp_addr, "model", &secret).unwrap();
    let final_lent = final_borrower
        .borrow("model".into(), opened.session, 1)
        .expect("lender's final Lend must still stand after peer follow Return post-switchover");
    assert_eq!(final_lent.pages.len(), 2);
    final_borrower
        .give_back("model".into(), opened.session, 1)
        .unwrap();
    final_borrower.close().unwrap();
    assert_eq!(
        completion(&mut pair),
        (RequestId(0), Completion::Returned { owner: OwnerId(1) })
    );

    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A delayed pages request can outlive the storage process that confirmed its cancellation.
#[test]
fn a_stop_confirmation_fences_an_unacknowledged_submission_across_switchover() {
    use ::storage::client::Wait;
    use ::storage::protocol::{ErrorKind, RemoteTaskKind};

    let secret = PeerSecret([0x35; 32]);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let mut server = server_on(listener);
    let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = tcp.local_addr().unwrap().to_string();
    server.listen_tcp(tcp).unwrap();
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server, Arc::clone(&control), lock);
    let head = Role::Head {
        deployment: "model".into(),
        epoch: 0,
        generation: 0,
        claim: None,
    };
    let mut daemon = ::storage::Client::connect(&path, head.clone()).unwrap();
    daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    daemon.admit_peers(secret).unwrap();
    let mut delayed = ::storage::Client::connect_remote(&address, head.clone(), &secret).unwrap();
    let mut probe = ::storage::Client::connect_remote(&address, head, &secret).unwrap();
    let token = [0x2a; 16];
    assert!(matches!(
        probe
            .confirm_stopped(RemoteTaskKind::Pages, None, Some(token), None, None)
            .unwrap(),
        Wait::Done(true)
    ));

    let (thread, control, _) = handed(thread, &control);
    // Only the cancelled frame is rejected at admission. An unrelated frame reaches
    // the connector check, which reports the absence of a connector on this server.
    for (submission, expected) in [
        (token, ErrorKind::Invalid),
        ([0x17; 16], ErrorKind::Unavailable),
    ] {
        let error = delayed
            .pages_with_token(
                "host".into(),
                0,
                vec![(Key([1; 32]), 0)],
                false,
                Some(submission),
            )
            .unwrap_err();
        assert!(
            matches!(error, ::storage::Error::Server { kind, .. } if kind == expected),
            "{error}"
        );
    }
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// Regression for `#2082` Defect 5 (receiver-side switchover): a live Storage Server switchover
/// on a receiver with an active cross-host `FollowRemote` (`follow_at` helper thread) must
/// gracefully drain the remote follow (delivering `Completion::Followed { done: true }` to the
/// engine queue pair and stopping `follow_at` so the lender borrow returns) instead of hanging or
/// leaving an orphaned remote `Follow` entry in the successor's `BufferPool`.
#[test]
fn receiver_switchover_drains_remote_follows_cleanly() {
    let secret = PeerSecret([0x5B; 32]);
    let dir = tempfile::tempdir().unwrap();

    // Lender server with TCP listener and a live running owner 1.
    let lender_sock = dir.path().join("lender.sock");
    let (l_listener, l_lock) = bound(&lender_sock);
    let l_tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut l_server = server_on(l_listener);
    let l_tcp_addr = match l_server.listen_tcp(l_tcp).unwrap() {
        ::service::Endpoint::Tcp { host, port } => format!("{host}:{port}"),
        other => panic!("expected TCP endpoint, got {other:?}"),
    };
    let l_control = Arc::new(Control::new().unwrap());
    let l_thread = running(l_server, Arc::clone(&l_control), l_lock);

    let mut l_daemon = ::storage::Client::connect(
        &lender_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let l_claim = l_daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    l_daemon.admit_peers(secret).unwrap();
    let mut l_engine = ::storage::Client::connect(
        &lender_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: Some(l_claim),
        },
    )
    .unwrap();
    let make_open = || {
        let region = |name: &str, units| ::storage::runtime::Region {
            name: name.into(),
            tier: Medium::Device,
            space: name.into(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units,
            limit: units + 1,
            segments: Vec::new(),
            memory: String::new(),
        };
        Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 0,
            trial: false,
            regions: vec![region("units", 4), region("rows", 2)],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(::storage::runtime::Context::Appended { positions: 64 }),
                pages: vec![(64, 64)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "gpu0".into(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        }
    };
    let (l_opened, l_descs) = l_engine.open_pool(make_open()).unwrap();
    let mut l_pair = ::storage::QueuePair::open(l_descs.into_iter().next().unwrap(), true).unwrap();
    submit(
        &mut l_pair,
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert_eq!(
        completion(&mut l_pair),
        (RequestId(1), Completion::Attached { slot: 0 })
    );

    // Receiver server opens a session, attaches owner 2, and starts a remote streaming follow.
    let recv_sock = dir.path().join("receiver.sock");
    let (r_listener, r_lock) = bound(&recv_sock);
    let r_server = server_on(r_listener);
    let r_control = Arc::new(Control::new().unwrap());
    let r_thread = running(r_server, Arc::clone(&r_control), r_lock);

    let mut r_daemon = ::storage::Client::connect(
        &recv_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let r_claim = r_daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    r_daemon.admit_peers(secret).unwrap();
    let mut r_engine = ::storage::Client::connect(
        &recv_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: Some(r_claim),
        },
    )
    .unwrap();
    let (_r_opened, r_descs) = r_engine.open_pool(make_open()).unwrap();
    let mut r_pair = ::storage::QueuePair::open(r_descs.into_iter().next().unwrap(), true).unwrap();
    submit(
        &mut r_pair,
        1,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert_eq!(
        completion(&mut r_pair),
        (RequestId(1), Completion::Attached { slot: 0 })
    );
    submit(
        &mut r_pair,
        2,
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(0, 0, 2)],
            lender: ::storage::runtime::Lender {
                endpoint: Some(l_tcp_addr),
                session: l_opened.session,
                owner: OwnerId(1),
            },
            follow: true,
            transport: ::storage::runtime::TransportCode(0),
            trace: 0,
        },
    );

    // Barrier through the same FIFO queue pair so `Request::Import { follow: true }` has
    // deterministically been registered in `BufferPool` before live switchover begins.
    submit(
        &mut r_pair,
        3,
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    assert_eq!(
        completion(&mut r_pair),
        (RequestId(3), Completion::Attached { slot: 1 })
    );

    // Trigger live switchover on the receiver: it MUST drain the remote follow, emit
    // `Followed { done: true }`, and converge cleanly without hanging or orphaning the follow
    // in the successor!
    let (r_thread, r_control, _) = handed(r_thread, &r_control);
    let (req_id, comp) = completion(&mut r_pair);
    assert_eq!(req_id, RequestId(2));
    assert!(
        matches!(comp, Completion::Followed { done: true, .. }),
        "receiver switchover must terminate active remote follow cleanly with Followed(done=true), got {comp:?}"
    );
    // Owner 2 must detach cleanly on the successor with zero orphaned remote follow state.
    submit(
        &mut r_pair,
        4,
        Request::Detach {
            owner: OwnerId(2),
            after: Vec::new(),
        },
    );
    assert_eq!(completion(&mut r_pair), (RequestId(4), Completion::Done));

    r_control.stop();
    assert!(!r_thread.join().unwrap().0);
    l_control.stop();
    assert!(!l_thread.join().unwrap().0);
}

/// Regression test (`HANDOFF.md:1100-1104`): a measured GPU driver overrun in `ReclaimQueue` MUST
/// survive a live Storage Server handover (`Server::hand_to` -> `Server::succeed`), continue
/// reporting the overrun in GPU usage and blocking new allocations on that GPU on the successor,
/// and absorb cleanly once memory is freed.
#[test]
fn measured_gpu_overrun_survives_handover_and_blocks_allocations_until_absorbed() {
    use ::storage::protocol::Scope;

    let gpu = [0x42u8; 16];
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("storage.sock");
    let (listener, lock) = bound(&socket);
    let server = server_on(listener);
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server, Arc::clone(&control), lock);

    let mut head = ::storage::Client::connect(
        &socket,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let claim = head
        .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
        .unwrap();

    let mut worker_a = ::storage::Client::connect(
        &socket,
        Role::Worker {
            scope: scope.clone(),
            epoch: 1,
            generation: 1,
            claim,
        },
    )
    .unwrap();
    let mut worker_b = ::storage::Client::connect(
        &socket,
        Role::Worker {
            scope,
            epoch: 1,
            generation: 1,
            claim,
        },
    )
    .unwrap();

    // Worker A holds 900 B under a 1000 B quota on `gpu`, then triggers a 300 B `WindowBegin`/
    // `WindowEnd` on `StorageTag::Process` (900 + 300 = 1200 > 1000 -> 200 B measured overrun).
    worker_a
        .reserve(gpu, 2000, Some(1000), vec![(StorageTag::Private, 900)])
        .unwrap();
    worker_a.window_begin(gpu).unwrap();
    worker_a
        .window_end(gpu, 2000, StorageTag::Process, 300)
        .unwrap();

    let usage_before = head.usage(vec![gpu]).unwrap().quotas[0].usage();
    assert_eq!(
        usage_before, 1200,
        "pre-handover usage must include 200 B overrun"
    );

    // Live Storage Server upgrade while the 200 B overrun stands.
    let (thread, control, _) = handed(thread, &control);

    // Successor MUST preserve the exact 200 B overrun in usage AND hold back new allocations on
    // `gpu` until the overrun is absorbed!
    let usage_after = head.usage(vec![gpu]).unwrap().quotas[0].usage();
    assert_eq!(
        usage_after, 1200,
        "post-handover successor must retain the 200 B measured GPU overrun"
    );
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let res = worker_b.reserve(gpu, 2000, Some(1000), vec![(StorageTag::Private, 50)]);
        let _ = done_tx.send(res.is_ok());
        worker_b
    });
    assert!(
        done_rx.recv_timeout(Duration::from_millis(100)).is_err(),
        "successor must block new allocations behind the preserved 200 B GPU overrun"
    );

    // Once worker A frees its 900 B private reservation, the successor absorbs the 200 B overrun
    // into `DeviceStorage` (`300` B) and immediately admits worker B's queued 50 B reservation
    // (`usage == 350`).
    worker_a
        .reserve(gpu, 2000, Some(1000), vec![(StorageTag::Private, 0)])
        .unwrap();
    assert_eq!(
        done_rx.recv_timeout(Duration::from_secs(5)),
        Ok(true),
        "queued reservation must complete once the successor absorbs the overrun"
    );
    let worker_b = waiter.join().unwrap();
    assert_eq!(head.usage(vec![gpu]).unwrap().quotas[0].usage(), 350);

    drop(worker_b);
    drop(worker_a);
    drop(head);
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// The format of the pools' images the server `control` runs states to a successor at the
/// versions; the successor refuses there, and the server serves on.
fn stated_format(control: &Control) -> u32 {
    let (theirs, told) = switch_over(control);
    let mut successor = Connection::new(theirs).unwrap();
    let (message, _) = successor.recv_next_with::<Message>().unwrap();
    let Message::Versions { format, .. } = message else {
        panic!("the switchover began with another message than the versions");
    };
    successor
        .deliver(&SuccessionReply::Refused {
            reason: "the successor stops at the versions".into(),
        })
        .unwrap();
    assert!(told.recv().unwrap().is_err());
    format
}

/// A server taken over from a predecessor that writes an older image format writes that format
/// at its own handovers, which the predecessor's build reads should the update roll back to it,
/// until its owner tells it that the update committed; from then on it writes this build's
/// newest format.
#[test]
fn a_successor_writes_its_predecessors_image_format_until_the_update_commits() {
    let older = FORMATS.oldest();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let mut predecessor = server_on(listener);
    predecessor.hold_to(Previous {
        format: older,
        protocol: VERSIONS.newest(),
    });
    let control = Arc::new(Control::new().unwrap());
    let thread = running(predecessor, Arc::clone(&control), lock);
    let Session {
        _daemon,
        engine: _engine,
        mut pair,
        ..
    } = session(&path);
    submit(
        &mut pair,
        1,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert_eq!(
        completion(&mut pair),
        (RequestId(1), Completion::Attached { slot: 1 })
    );

    // The successor restores the pool from the older format's image and serves it.
    let (thread, control, _) = handed(thread, &control);
    submit(&mut pair, 2, Request::List);
    assert_eq!(
        completion(&mut pair),
        (RequestId(2), Completion::Listing { keys: Vec::new() })
    );
    assert_eq!(stated_format(&control), older);

    control.commit().recv().unwrap();
    assert_eq!(stated_format(&control), FORMATS.newest());

    // A successor of the committed server takes the pool over in the newest format.
    let (thread, control, _) = handed(thread, &control);
    submit(&mut pair, 3, Request::List);
    assert_eq!(
        completion(&mut pair),
        (RequestId(3), Completion::Listing { keys: Vec::new() })
    );
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// A server taken over from a predecessor whose connections agreed on an older version of the
/// storage protocol agrees no newer protocol version with a new connection until its owner tells
/// it that the update committed, since the predecessor's build, which a rollback hands the server
/// back to, does not speak the newer one; from then on a new connection agrees on the newest.
/// Meanwhile, a target engine of the new build can still open its buffer-pool runtime session in
/// `runtime::VERSIONS.newest()` while the server is held to the predecessor's protocol and image
/// format (and a rollback closes that target session before handing the server back).
#[test]
fn a_successor_agrees_its_predecessors_protocol_until_the_update_commits() {
    let older = VERSIONS.oldest();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let mut server = server_on(listener);
    server.hold_to(Previous {
        format: FORMATS.oldest(),
        protocol: older,
    });
    let control = Arc::new(Control::new().unwrap());
    let thread = running(server, Arc::clone(&control), lock);
    let head = || {
        ::storage::Client::connect(
            &path,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap()
    };
    assert_eq!(head().version(), older);

    // While held to `older` storage protocol and `FORMATS.oldest()` image format, a target engine
    // offering only `runtime::VERSIONS.newest()` still opens its buffer-pool session.
    let newest_only =
        runtime::Versions::new(runtime::VERSIONS.newest(), runtime::VERSIONS.newest());
    let (target, agreed) = session_in(&path, newest_only);
    assert_eq!(target.engine.version(), older);
    assert_eq!(agreed, Some(runtime::VERSIONS.newest()));
    drop(target);

    control.commit().recv().unwrap();
    assert_eq!(head().version(), VERSIONS.newest());
    control.stop();
    assert!(!thread.join().unwrap().0);
}

/// Regression: when cross-host streaming follows close concurrently with receiver-side host-region
/// control operations (`AttachHost` / `ReserveHost` / `EndReservation` / `DetachHost`) and a live
/// receiver Storage Server switchover (`handed`), neither the control operations nor switchover
/// pre-copy (`snapshot`) may drop `Output::StopFollowRemote`:
/// 1. The receiver's `SessionsInFlight::remote_follows` drains completely so live switchover
///    converges cleanly (never hitting `something of the server stayed in flight (sessions)`).
/// 2. Every receiver `lend-follow` helper returns its borrow cleanly to the lender, leaving zero
///    pinned blocks on the lender so the lender's `Request::Evict` / `Request::SetTarget(0)`
///    reclaims every committed block cleanly.
#[test]
fn receiver_host_control_ops_and_switchover_release_lender_follow_borrows() {
    use ::storage::protocol::Key;
    use ::storage::runtime::{HostAttachment, Region};

    let secret = PeerSecret([0x6C; 32]);
    let dir = tempfile::tempdir().unwrap();

    // Lender server with TCP listener.
    let lender_sock = dir.path().join("lender.sock");
    let (l_listener, l_lock) = bound(&lender_sock);
    let l_tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut l_server = server_on(l_listener);
    let l_tcp_addr = match l_server.listen_tcp(l_tcp).unwrap() {
        ::service::Endpoint::Tcp { host, port } => format!("{host}:{port}"),
        other => panic!("expected TCP endpoint, got {other:?}"),
    };
    let l_control = Arc::new(Control::new().unwrap());
    let l_thread = running(l_server, Arc::clone(&l_control), l_lock);

    let mut l_daemon = ::storage::Client::connect(
        &lender_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let l_claim = l_daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    l_daemon.admit_peers(secret).unwrap();
    let mut l_engine = ::storage::Client::connect(
        &lender_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: Some(l_claim),
        },
    )
    .unwrap();

    let make_open = || {
        let region = |name: &str, units| Region {
            name: name.into(),
            tier: Medium::Device,
            space: name.into(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units,
            limit: units + 1,
            segments: Vec::new(),
            memory: String::new(),
        };
        Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 0,
            trial: false,
            regions: vec![region("units", 8), region("rows", 8)],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: Some(::storage::runtime::Context::Appended { positions: 64 }),
                pages: vec![(64, 64)],
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "gpu0".into(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        }
    };
    let (l_opened, l_descs) = l_engine.open_pool(make_open()).unwrap();
    let mut l_pair = ::storage::QueuePair::open(l_descs.into_iter().next().unwrap(), true).unwrap();

    // Lender attaches 4 owners, grows and commits one block each so `borrow_follow` pins real
    // `shared` blocks in the lender's `BufferPool`.
    let mut l_req = 1u64;
    for owner in 1u64..=4 {
        submit(
            &mut l_pair,
            l_req,
            Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            },
        );
        assert!(matches!(
            completion(&mut l_pair),
            (id, Completion::Attached { .. }) if id == RequestId(l_req)
        ));
        l_req += 1;

        submit(
            &mut l_pair,
            l_req,
            Request::Grow {
                group: GroupId(0),
                stamp: owner,
                items: vec![(OwnerId(owner), vec![(0, 1)])],
            },
        );
        let place_req = l_req;
        l_req += 1;
        let (qid, comp) = completion(&mut l_pair);
        assert_eq!(qid, RequestId(0));
        let Completion::Upcall { question, .. } = comp else {
            panic!("expected allocate Upcall, got {comp:?}");
        };
        submit(
            &mut l_pair,
            l_req,
            Request::Reply {
                question,
                offsets: vec![Some((owner - 1) * 64)],
                moves: Vec::new(),
            },
        );
        l_req += 1;
        assert!(matches!(
            completion(&mut l_pair),
            (id, Completion::Place { .. }) if id == RequestId(place_req)
        ));

        submit(
            &mut l_pair,
            l_req,
            Request::Commit {
                owner: OwnerId(owner),
                class: 0,
                at: 0,
                key: Key([owner as u8; 32]),
                tokens: 64,
                after: Vec::new(),
            },
        );
        assert_eq!(
            completion(&mut l_pair),
            (RequestId(l_req), Completion::Committed)
        );
        l_req += 1;
    }

    // Receiver server opens its session and starts 4 cross-host streaming follows against the
    // lender's 4 owners.
    let recv_sock = dir.path().join("receiver.sock");
    let (r_listener, r_lock) = bound(&recv_sock);
    let r_server = server_on(r_listener);
    let r_control = Arc::new(Control::new().unwrap());
    let r_thread = running(r_server, Arc::clone(&r_control), r_lock);

    let mut r_daemon = ::storage::Client::connect(
        &recv_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let r_claim = r_daemon
        .claim(Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    r_daemon.admit_peers(secret).unwrap();
    let mut r_engine = ::storage::Client::connect(
        &recv_sock,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: Some(r_claim),
        },
    )
    .unwrap();
    let (_r_opened, r_descs) = r_engine.open_pool(make_open()).unwrap();
    let mut r_pair = ::storage::QueuePair::open(r_descs.into_iter().next().unwrap(), true).unwrap();

    let mut r_req = 1u64;
    for owner in 1u64..=4 {
        submit(
            &mut r_pair,
            r_req,
            Request::Attach {
                owner: OwnerId(100 + owner),
                group: GroupId(0),
            },
        );
        assert!(matches!(
            completion(&mut r_pair),
            (id, Completion::Attached { .. }) if id == RequestId(r_req)
        ));
        r_req += 1;

        submit(
            &mut r_pair,
            r_req,
            Request::Import {
                owner: OwnerId(100 + owner),
                tables: vec![(0, 0, 2)],
                lender: ::storage::runtime::Lender {
                    endpoint: Some(l_tcp_addr.clone()),
                    session: l_opened.session,
                    owner: OwnerId(owner),
                },
                follow: true,
                transport: ::storage::runtime::TransportCode(0),
                trace: 0,
            },
        );
        r_req += 1;
    }

    // Barrier: ensure all 4 follow requests are registered in the receiver's BufferPool.
    submit(
        &mut r_pair,
        r_req,
        Request::Attach {
            owner: OwnerId(200),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        completion(&mut r_pair),
        (id, Completion::Attached { .. }) if id == RequestId(r_req)
    ));

    // Detach all 4 owners on the lender (emitting `Event::FollowEnded` to the receiver) while
    // concurrently driving host-region control ops on the receiver (`AttachHost` / `ReserveHost` /
    // `EndReservation` / `DetachHost`), the exact overlap that previously dropped
    // `Output::StopFollowRemote` in `Deployment::deliver`.
    for owner in 1u64..=4 {
        submit(
            &mut l_pair,
            l_req,
            Request::Detach {
                owner: OwnerId(owner),
                after: Vec::new(),
            },
        );
        assert_eq!(
            completion(&mut l_pair),
            (RequestId(l_req), Completion::Done)
        );
        l_req += 1;
    }

    let attach = HostAttachment {
        region: Region {
            name: "switch-host".into(),
            tier: Medium::Host,
            space: "switch-host".into(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 4,
            limit: 8,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(0, 1)],
        parts: Vec::new(),
    };
    let _ = r_engine.attach_host(attach).unwrap();
    for _ in 0..8 {
        let (reservation, _) = r_engine
            .reserve_host("switch-host".into(), 2, 8)
            .unwrap()
            .expect("host reservation must succeed");
        r_engine.end_reservation(reservation).unwrap();
    }
    let _ = r_engine.detach_host("switch-host".into()).unwrap();

    // Live switchover on the receiver MUST converge cleanly (proving `SessionsInFlight` is empty
    // with zero leaked `remote_follows` entries), and a second back-to-back idle switchover must
    // also converge cleanly.
    let (r_thread, r_control, _) = handed(r_thread, &r_control);
    let (r_thread, r_control, _) = handed(r_thread, &r_control);

    // Every follow borrow on the lender must have been returned so the lender can evict all 4
    // cached blocks cleanly and report 0 blocks left in `"units"`.
    let keys: Vec<Key> = (1u8..=4).map(|owner| Key([owner; 32])).collect();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        submit(&mut l_pair, l_req, Request::Evict { keys: keys.clone() });
        assert!(matches!(
            completion(&mut l_pair),
            (id, Completion::Evicted { .. }) if id == RequestId(l_req)
        ));
        l_req += 1;

        let listing = l_daemon.list().unwrap();
        let units_blocks: u32 = listing
            .buffer_pools
            .iter()
            .flat_map(|bp| &bp.blocks)
            .filter(|b| b.region == "units")
            .map(|b| b.blocks)
            .sum();
        if units_blocks == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "lender still had {units_blocks} pinned blocks after receiver switchover (leaked follow borrow)"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    r_control.stop();
    assert!(!r_thread.join().unwrap().0);
    l_control.stop();
    assert!(!l_thread.join().unwrap().0);
}
