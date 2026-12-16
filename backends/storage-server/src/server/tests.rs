//! Helpers the handover's unit tests share (`succession::tests`).

use std::io::Write as _;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ::storage::protocol::{Key, Location, Role, Scope, Sharing, TensorRecord};
use ::storage::{Claim, Claimant, Client};
use service::host::SocketLock;

use super::{Control, Server, readiness};

/// Binds the storage socket at `path` as its owner: the listener, and the lock that owns it.
pub(in crate::server) fn bound(path: &Path) -> (UnixListener, SocketLock) {
    let (listener, starting) = service::host::bind::<::storage::Settings>(path)
        .unwrap()
        .owned(path)
        .unwrap();
    let lock = starting
        .finish(&readiness(path, None, &::storage::Settings::default()))
        .unwrap();
    (listener, lock)
}

/// A server of no children on `listener` that leaves the host's storage to no other process.
pub(in crate::server) fn server_on(listener: UnixListener) -> Server {
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: Some(0),
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    Server::new(listener, "node".to_owned(), settings, None).unwrap()
}

/// Runs `server` on a thread of its own under `control`, holding `lock`: whether it handed
/// itself over when it ended, with the lock. A server that handed itself over has dropped
/// everything but the lock, which the caller lets go of without removing the socket.
pub(in crate::server) fn running(
    mut server: Server,
    control: Arc<Control>,
    lock: SocketLock,
) -> JoinHandle<(bool, SocketLock)> {
    std::thread::spawn(move || {
        let handed = server.run(&control, &lock).unwrap();
        (handed, lock)
    })
}

/// Has `worker` put the read-only tensor `key`, four bytes, in host storage the server created
/// for it.
pub(in crate::server) fn publish(worker: &mut Client, key: Key, name: &str) {
    let (storage, _, descriptor) = worker
        .allocate(Location::Host { numa_node: None }, 4, None)
        .unwrap();
    let mut file = std::fs::File::from(descriptor);
    file.write_all(b"abcd").unwrap();
    worker
        .put(
            vec![storage],
            vec![TensorRecord {
                key,
                name: name.into(),
                storage: 0,
                offset: 0,
                bytes: 4,
                dtype: "uint8".into(),
                shape: vec![4],
                strides: vec![1],
                access: Sharing::Shared,
            }],
        )
        .unwrap();
}

/// A head of the deployment `model` that claimed `epoch` for its one scope, and a worker of that
/// epoch.
pub(in crate::server) struct Claimed {
    pub(in crate::server) head: Client,
    pub(in crate::server) worker: Client,
    pub(in crate::server) scope: Scope,
    pub(in crate::server) claim: Claim,
}

/// Has a head of the deployment `model` claim `epoch` for its one scope, and connects a worker
/// of that epoch.
pub(in crate::server) fn claimed(socket: &Path, epoch: u64) -> Claimed {
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let mut head = Client::connect(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let claim = head
        .claim(Claimant::Head, epoch, vec![scope.clone()], Vec::new())
        .unwrap();
    let worker = Client::connect(
        socket,
        Role::Worker {
            scope: scope.clone(),
            generation: 1,
            claim,
            epoch,
        },
    )
    .unwrap();
    Claimed {
        head,
        worker,
        scope,
        claim,
    }
}

/// The server's connection to a Transfer Server it runs, made on `server` before it serves:
/// the Transfer Server's end, on which it says hello once the server serves ([`hello`]).
pub(in crate::server) fn transfer_server(server: &mut Server) -> std::os::unix::net::UnixStream {
    let (server_end, client_end) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut transfer_client = super::connections::admit_unix(server_end).unwrap();
    transfer_client.child = Some(::storage::protocol::Child::TransferServer);
    server.connections.insert_client(transfer_client);
    client_end
}

/// The Transfer Server's hello on its end `channel` of the channel [`transfer_server`] made, to
/// a server that serves: the Transfer Server as it speaks to the server.
pub(in crate::server) fn hello(channel: std::os::unix::net::UnixStream) -> Client {
    Client::on_connection(service::Connection::new(channel).unwrap(), Role::Transfer).unwrap()
}

/// Answers the Transfer Server's next `Event::Allocate`, within five seconds, with shared
/// memory of the bytes it asks for: the GPU and the bytes it asked.
pub(in crate::server) fn allocate_on(transfer: &mut Client) -> ([u8; 16], u64) {
    let event = match transfer
        .wait_next_event(None, Some(Instant::now() + Duration::from_secs(5)))
        .unwrap()
    {
        ::storage::client::Wait::Done((event, _)) => event,
        other => panic!("expected Event::Allocate, got {other:?}"),
    };
    let ::storage::protocol::Event::Allocate {
        request,
        gpu,
        bytes,
    } = event
    else {
        panic!("expected Event::Allocate, got {event:?}");
    };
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
            &[std::os::fd::AsFd::as_fd(&memfd)],
        )
        .unwrap();
    assert!(matches!(noted, ::storage::protocol::Response::Noted));
    (gpu, bytes)
}

#[test]
fn local_copy_delegation_requires_same_pid_opt_in_and_device_spans() {
    use ::storage::protocol::{Region, Span, VERSIONS};

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage.sock"));
    let mut server = server_on(listener);

    let (s1, _c1) = std::os::unix::net::UnixStream::pair().unwrap();
    let (s2, _c2) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut head1 = super::connections::admit_unix(s1).unwrap();
    let mut head2 = super::connections::admit_unix(s2).unwrap();
    head1.version = VERSIONS.newest();
    head2.version = VERSIONS.newest();
    head1.pid = 4242;
    head2.pid = 4242;
    server.connections.clients.insert(1, head1);
    server.connections.clients.insert(2, head2);

    let gpu_a = Location::Device { gpu: [1u8; 16] };
    let gpu_b = Location::Device { gpu: [2u8; 16] };
    let dev_span = Span {
        source: Region::Tensor {
            key: Key([0x11; 32]),
            at: Some(gpu_a),
        },
        source_offset: 0,
        destination: Region::Tensor {
            key: Key([0x22; 32]),
            at: Some(gpu_b),
        },
        destination_offset: 0,
        bytes: 4096,
        rows: 0,
        source_pitch: 0,
        destination_pitch: 0,
    };
    let host_span = Span {
        source: Region::Tensor {
            key: Key([0x11; 32]),
            at: Some(Location::Host { numa_node: None }),
        },
        source_offset: 0,
        destination: Region::Tensor {
            key: Key([0x22; 32]),
            at: Some(gpu_b),
        },
        destination_offset: 0,
        bytes: 4096,
        rows: 0,
        source_pitch: 0,
        destination_pitch: 0,
    };

    // Same PID WITHOUT explicit `SetLocalCopy { enabled: true }` opt-in MUST NOT
    // delegate (regression for `#2024`/`#2102`: plain `Role::Head` clients without an active
    // `Event::LocalCopy` reader loop must route through Transfer Server rather than hanging).
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), false));
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), true));

    // Once `dst_head` opts in (`local_copy_enabled = true`), device-to-device spans delegate
    // on both the critical lane and (when speaking `LOCAL_COPY_BACKGROUND`) the background lane.
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .local_copy_enabled = true;
    assert!(server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), false));
    assert!(server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), true));
    assert!(!server.can_delegate_local_copy(2, 1, &[], false));
    assert!(!server.can_delegate_local_copy(2, 1, &[dev_span.clone(), host_span], false));

    // Clients speaking an older protocol before `LOCAL_COPY_BACKGROUND` keep warming follow
    // batches on the Transfer Server while still delegating critical handoff copies.
    let saved_version = server.connections.clients.get(&2).unwrap().version;
    server.connections.clients.get_mut(&2).unwrap().version =
        ::storage::protocol::LOCAL_COPY_BACKGROUND - 1;
    assert!(server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), false));
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), true));
    server.connections.clients.get_mut(&2).unwrap().version = saved_version;

    // Opting back out (`local_copy_enabled = false`) immediately stops delegation again.
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .local_copy_enabled = false;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), false));
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .local_copy_enabled = true;

    // Cross-binary / separate process PID => stays on Transfer Server.
    server.connections.clients.get_mut(&1).unwrap().pid = 9999;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span), false));
    server.connections.clients.get_mut(&1).unwrap().pid = 4242;

    // Pending local copy completion enforces owning head identity and clears quiescence.
    server.transfers.in_flight.local_copies.insert(
        77,
        super::transfers::PendingLocalCopy {
            head: 2,
            session: ("model".to_owned(), 2),
            priority: ::storage::protocol::Priority::Warming,
            spans: vec![dev_span],
        },
    );
    assert!(server.local_copy_done(1, 77, true, false).is_err());
    assert!(server.transfers.in_flight.local_copies.contains_key(&77));
    assert!(server.local_copy_done(2, 77, true, false).is_ok());
    assert!(server.transfers.in_flight.local_copies.is_empty());
    assert!(server.local_copy_done(2, 77, true, false).is_err());
}

/// Regression for `#2024`/`#2102`: `Request::SetLocalCopy` is accepted only from a local engine
/// head (`epoch > 0`), rejected for a daemon claim head (`epoch == 0`), and toggles
/// `local_copy_enabled` deterministically over the real Unix socket protocol.
#[test]
fn set_local_copy_rpc_enforces_engine_head_and_toggles_opt_in() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("storage.sock");
    let (listener, lock) = bound(&path);
    let control = Arc::new(super::Control::new().unwrap());
    let thread = running(server_on(listener), Arc::clone(&control), lock);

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
    assert!(
        daemon.set_local_copy(true).is_err(),
        "daemon head (epoch == 0) must not opt into LocalCopy delegation"
    );
    let claim = daemon
        .claim(::storage::Claimant::Head, 1, Vec::new(), Vec::new())
        .unwrap();

    let mut engine = ::storage::Client::connect(
        &path,
        Role::Head {
            deployment: "model".into(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
    )
    .unwrap();
    engine.set_local_copy(true).unwrap();
    engine.set_local_copy(false).unwrap();
    engine.close().unwrap();
    daemon.close().unwrap();

    control.stop();
    assert!(!thread.join().unwrap().0);
}

#[test]
fn dual_lane_main_loop_preempts_queued_low_priority_requests_and_never_hol_blocks_multiplexed_head()
{
    use ::storage::protocol::{ClientMessage, Request, Response, ServerMessage, StorageTag};

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage.sock"));
    let mut server = server_on(listener);

    let scope_a = Scope {
        deployment: "dep".to_owned(),
        group: "g".to_owned(),
        rank: 0,
    };
    let scope_b = Scope {
        deployment: "dep".to_owned(),
        group: "g".to_owned(),
        rank: 1,
    };

    // Connect a head to claim epochs 1 and 2 so workers enter the ledger cleanly.
    let (srv_head, cli_head) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut conn_head = service::Connection::new(cli_head).unwrap();
    let mut head = super::connections::admit_unix(srv_head).unwrap();
    head.version = ::storage::protocol::VERSIONS.newest();
    head.role = Some(Role::Head {
        deployment: "dep".to_owned(),
        epoch: 1,
        generation: 1,
        claim: None,
    });
    server.connections.clients.insert(100, head);
    let hpid = server.connections.clients[&100].pid;
    let hpidfd = server.connections.clients[&100].pidfd.clone().unwrap();
    let hrole = server.connections.clients[&100].role.clone().unwrap();
    server.enter_ledger(100, &hrole, (hpid, hpidfd));

    conn_head
        .deliver(&ClientMessage::Request {
            id: 1,
            request: Request::Claim {
                claimant: Claimant::Head,
                scopes: vec![scope_a.clone()],
                epoch: 1,
                retire: Vec::new(),
            },
        })
        .unwrap();
    conn_head
        .deliver(&ClientMessage::Request {
            id: 2,
            request: Request::Claim {
                claimant: Claimant::Head,
                scopes: vec![scope_b.clone()],
                epoch: 2,
                retire: Vec::new(),
            },
        })
        .unwrap();
    server.read(100);
    server.serve_queues();
    server.flush_and_reap();
    let (
        ServerMessage::Response {
            id: 1,
            response: Response::Claimed { claim: claim1 },
        },
        _,
    ) = conn_head.recv_next_with::<ServerMessage>().unwrap()
    else {
        panic!("expected Claimed for epoch 1");
    };
    let (
        ServerMessage::Response {
            id: 2,
            response: Response::Claimed { claim: claim2 },
        },
        _,
    ) = conn_head.recv_next_with::<ServerMessage>().unwrap()
    else {
        panic!("expected Claimed for epoch 2");
    };

    let (srv_a, cli_a) = std::os::unix::net::UnixStream::pair().unwrap();
    let (srv_b, cli_b) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut conn_a = service::Connection::new(cli_a).unwrap();
    let mut conn_b = service::Connection::new(cli_b).unwrap();

    let mut head_client = super::connections::admit_unix(srv_a).unwrap();
    head_client.version = ::storage::protocol::VERSIONS.newest();
    head_client.role = Some(Role::Worker {
        scope: scope_a,
        generation: 1,
        claim: claim1,
        epoch: 1,
    });
    server.connections.clients.insert(1, head_client);
    let pid = server.connections.clients[&1].pid;
    let pidfd = server.connections.clients[&1].pidfd.clone().unwrap();
    let role = server.connections.clients[&1].role.clone().unwrap();
    server.enter_ledger(1, &role, (pid, pidfd));

    let mut holder_client = super::connections::admit_unix(srv_b).unwrap();
    holder_client.version = ::storage::protocol::VERSIONS.newest();
    holder_client.role = Some(Role::Worker {
        scope: scope_b,
        generation: 2,
        claim: claim2,
        epoch: 2,
    });
    server.connections.clients.insert(2, holder_client);
    let pid2 = server.connections.clients[&2].pid;
    let pidfd2 = server.connections.clients[&2].pidfd.clone().unwrap();
    let role2 = server.connections.clients[&2].role.clone().unwrap();
    server.enter_ledger(2, &role2, (pid2, pidfd2));

    // Part A: enqueue 3 low-priority `List` requests followed by a high-priority `Usage` request
    // on the same client. One `serve_queues()` turn must serve `Usage` FIRST and advance one
    // low-priority `List`, returning `true` to signal remaining unblocked low-priority work.
    conn_a
        .deliver(&ClientMessage::Request {
            id: 1,
            request: Request::List,
        })
        .unwrap();
    conn_a
        .deliver(&ClientMessage::Request {
            id: 2,
            request: Request::List,
        })
        .unwrap();
    conn_a
        .deliver(&ClientMessage::Request {
            id: 3,
            request: Request::List,
        })
        .unwrap();
    conn_a
        .deliver(&ClientMessage::Request {
            id: 4,
            request: Request::Usage { gpus: Vec::new() },
        })
        .unwrap();

    server.read(1);
    let more_low = server.serve_queues();
    server.flush_and_reap();
    assert!(
        more_low,
        "remaining low-priority List requests must schedule an immediate follow-up poll"
    );

    let (first, _) = conn_a.recv_next_with::<ServerMessage>().unwrap();
    let (second, _) = conn_a.recv_next_with::<ServerMessage>().unwrap();
    assert!(
        matches!(
            first,
            ServerMessage::Response {
                id: 4,
                response: Response::Usage(_)
            }
        ),
        "high-priority Usage (id=4) must preempt queued low-priority List requests, got {first:?}"
    );
    assert!(
        matches!(
            second,
            ServerMessage::Response {
                id: 1,
                response: Response::Listing(_)
            }
        ),
        "expected first low-priority List (id=1), got {second:?}"
    );
    assert!(
        conn_a.try_recv_with::<ServerMessage>().unwrap().is_none(),
        "only one low-priority request may run per serve_queues turn"
    );

    // Drain the remaining two `List` requests; once drained, `serve_queues()` returns `false` so
    // `poll(2)` does not spin.
    assert!(server.serve_queues());
    server.flush_and_reap();
    assert!(!server.serve_queues());
    server.flush_and_reap();
    for expected_id in [2_u64, 3_u64] {
        let (msg, _) = conn_a.recv_next_with::<ServerMessage>().unwrap();
        assert!(matches!(
            msg,
            ServerMessage::Response {
                id,
                response: Response::Listing(_)
            } if id == expected_id
        ));
    }

    // Part B: client 2 holds a GPU measurement window. Client 1 (`Role::Head`, multiplexed)
    // submits `WindowBegin` (which suspends in `ReclaimQueue` via `Handling::Held`) AND
    // immediately submits `Usage` on the same connection. Client 1 must NOT be head-of-line
    // blocked: `Usage` succeeds immediately while `WindowBegin` settles once client 2 exits.
    let gpu = [0x77_u8; 16];
    conn_b
        .deliver(&ClientMessage::Request {
            id: 10,
            request: Request::WindowBegin { gpu },
        })
        .unwrap();
    server.read(2);
    server.serve_queues();
    server.flush_and_reap();
    let (entered, _) = conn_b.recv_next_with::<ServerMessage>().unwrap();
    assert!(matches!(
        entered,
        ServerMessage::Response {
            id: 10,
            response: Response::WindowEntered
        }
    ));

    conn_a
        .deliver(&ClientMessage::Request {
            id: 20,
            request: Request::WindowBegin { gpu },
        })
        .unwrap();
    conn_a
        .deliver(&ClientMessage::Request {
            id: 21,
            request: Request::Usage { gpus: vec![gpu] },
        })
        .unwrap();
    server.read(1);
    server.serve_queues();
    server.flush_and_reap();

    assert!(
        !server.connections.clients[&1].held,
        "multiplexed Role::Head must never set client.held on Handling::Held"
    );
    let (usage_reply, _) = conn_a.recv_next_with::<ServerMessage>().unwrap();
    assert!(
        matches!(
            usage_reply,
            ServerMessage::Response {
                id: 21,
                response: Response::Usage(_)
            }
        ),
        "high-priority Usage (id=21) must complete while WindowBegin (id=20) is held, got {usage_reply:?}"
    );

    // Client 2 exits the window -> client 1's suspended `WindowBegin` (id=20) now completes.
    conn_b
        .deliver(&ClientMessage::Request {
            id: 11,
            request: Request::WindowEnd {
                gpu,
                total: 1024,
                tag: StorageTag::Process,
                bytes: 0,
            },
        })
        .unwrap();
    server.read(2);
    server.serve_queues();
    server.flush_and_reap();
    let (settled_reply, _) = conn_b.recv_next_with::<ServerMessage>().unwrap();
    assert!(
        matches!(
            settled_reply,
            ServerMessage::Response {
                id: 11,
                response: Response::WindowSettled(_)
            }
        ),
        "expected WindowSettled for client 2, got {settled_reply:?}"
    );
    let (window_reply, _) = conn_a.recv_next_with::<ServerMessage>().unwrap();
    assert!(
        matches!(
            window_reply,
            ServerMessage::Response {
                id: 20,
                response: Response::WindowEntered
            }
        ),
        "suspended WindowBegin (id=20) must settle once window frees, got {window_reply:?}"
    );
}

#[test]
fn restore_waiter_enqueues_unepoched_caller_without_epoch_zero_sentinel() {
    use hlse_core::device_storage::WindowOwner;

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage.sock"));
    let mut server = server_on(listener);

    let dep_id = server.store.names.deployment_id("dep");
    let gpu = [0x42_u8; 16];
    let loc = server
        .store
        .names
        .location_id(Location::Device { gpu })
        .unwrap();

    // Register a daemon head (client 1, epoch 0) and hold a GPU window on client 2 so the
    // Restore admission suspends in `ReclaimQueue` with `Caller::Deployment(dep_id)`.
    server.reclaim_proc_connected(1, dep_id, 0, false);
    server.reclaim_proc_connected(2, dep_id, 1, true);
    let entered = server
        .window_begin((2, 1), WindowOwner::Proc(2), gpu)
        .unwrap();
    assert!(matches!(entered, super::Handling::Response(_, _)));

    let caller = super::reclaim::Caller::Deployment(dep_id);
    assert_eq!(caller.deployment(), Some(dep_id));
    assert_eq!(caller.epoch(), None);

    let per_gpu_bytes = std::collections::BTreeMap::from([(loc, 4096)]);
    let held = server.try_enqueue_operation(
        (1, 7),
        WindowOwner::Proc(1),
        caller,
        &per_gpu_bytes,
        super::reclaim::SuspendedOperation::Restore {
            deployment: "dep".to_owned(),
            epoch: 1,
        },
    );
    assert!(matches!(held, Some(super::Handling::Held)));

    // Because `Restore` was enqueued with `epoch: None` rather than sentinel `Some(0)`, expiring
    // epoch 0 must NOT drop the suspended daemon Restore admission.
    let expired = server.expire_pending_for("dep", 0).unwrap();
    assert!(matches!(
        expired,
        super::Handling::Response(
            ::storage::protocol::Response::PendingExpired { expired: 0 },
            _
        )
    ));
}

#[test]
fn retained_weights_cache_serves_repeated_queries_and_invalidates_on_ledger_mutation() {
    use ::storage::protocol::{Request, Response};

    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("storage.sock");
    let (listener, lock) = bound(&socket);
    let server = server_on(listener);
    let control = Arc::new(Control::new().unwrap());
    let handle = running(server, Arc::clone(&control), lock);

    let mut env = claimed(&socket, 1);
    let key1 = Key([0x11; 32]);
    publish(&mut env.worker, key1, "layer0.weight");

    let mut operator = Client::connect(&socket, Role::Operator).unwrap();
    let query_weights = |op: &mut Client| -> Vec<Key> {
        let (resp, _) = op
            .call(
                &Request::Weights {
                    deployment: "model".to_owned(),
                },
                &[],
            )
            .unwrap();
        let Response::Weights(weights) = resp else {
            panic!("expected Response::Weights, got {resp:?}");
        };
        weights.tensors.into_iter().map(|t| t.key).collect()
    };

    // First query populates cache; second query hits cache with identical retained keys.
    assert_eq!(query_weights(&mut operator), vec![key1]);
    assert_eq!(query_weights(&mut operator), vec![key1]);

    // Mutating the ledger via `Put` must invalidate the cache immediately.
    let key2 = Key([0x22; 32]);
    publish(&mut env.worker, key2, "layer1.weight");
    assert_eq!(query_weights(&mut operator), vec![key1, key2]);
    assert_eq!(query_weights(&mut operator), vec![key1, key2]);

    // Retiring epoch 1 must also invalidate the cache and drop the retired epoch's weights.
    drop(env.worker);
    let _ = env
        .head
        .claim(Claimant::Head, 2, vec![env.scope.clone()], vec![1])
        .unwrap();
    assert_eq!(query_weights(&mut operator), Vec::<Key>::new());

    drop(operator);
    drop(env.head);
    control.stop();
    let _ = handle.join().unwrap();
}

#[test]
fn control_wait_transfer_ready_wakes_on_measured_and_on_stop_without_polling() {
    use ::storage::protocol::{ContextBytes, Request};

    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("storage.sock");
    let (listener, lock) = bound(&socket);
    let mut server = server_on(listener);
    let transfer_stream = transfer_server(&mut server);
    let control = Arc::new(Control::new().unwrap());
    let handle = running(server, Arc::clone(&control), lock);

    // Before any Transfer Server reports, `wait_transfer_ready` respects its timeout and returns
    // `false`.
    assert!(!control.is_transfer_ready());
    assert!(!control.wait_transfer_ready(Duration::from_millis(20)));

    // Waiter blocks on `Control::wait_transfer_ready`; a Transfer Server reporting non-empty
    // `contexts` via `Request::Measured` wakes it immediately without polling.
    let waiter_control = Arc::clone(&control);
    let waiter = std::thread::spawn(move || {
        let started = Instant::now();
        let ready = waiter_control.wait_transfer_ready(Duration::from_secs(5));
        (ready, started.elapsed())
    });

    let mut transfer = hello(transfer_stream);
    let (resp, _) = transfer
        .call(
            &Request::Measured {
                bandwidths: ::storage::protocol::Bandwidths::default(),
                contexts: vec![ContextBytes {
                    gpu: [0x5A; 16],
                    bytes: 512 << 20,
                }],
                platform: None,
                granularities: vec![([0x5A; 16], 2 << 20)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(resp, ::storage::protocol::Response::Noted));

    let (ready, elapsed) = waiter.join().unwrap();
    assert!(ready, "wait_transfer_ready must wake once Measured lands");
    assert!(
        elapsed < Duration::from_secs(1),
        "event-driven wake took unexpectedly long: {elapsed:?}"
    );
    assert!(control.is_transfer_ready());

    drop(transfer);
    control.stop();
    let _ = handle.join().unwrap();

    // A stopped server wakes `wait_transfer_ready` immediately with `false` on a fresh server.
    let dir2 = tempfile::tempdir().unwrap();
    let socket2 = dir2.path().join("storage2.sock");
    let (listener2, lock2) = bound(&socket2);
    let server2 = server_on(listener2);
    let control2 = Arc::new(Control::new().unwrap());
    let handle2 = running(server2, Arc::clone(&control2), lock2);

    let waiter_control2 = Arc::clone(&control2);
    let waiter2 = std::thread::spawn(move || {
        let started = Instant::now();
        let ready = waiter_control2.wait_transfer_ready(Duration::from_secs(5));
        (ready, started.elapsed())
    });
    control2.stop();
    let (ready2, elapsed2) = waiter2.join().unwrap();
    assert!(
        !ready2,
        "stopped server without Transfer Server must return false"
    );
    assert!(
        elapsed2 < Duration::from_secs(1),
        "stop wake took unexpectedly long: {elapsed2:?}"
    );
    let _ = handle2.join().unwrap();
}

/// Before a newly connected (or restarted) Transfer Server sends its initial `Request::Measured`,
/// pre-populated / preserved `calibration.contexts` must neither trigger `Control::wait_transfer_ready`
/// nor leak a half-initialized `Listing::transfer` with populated `contexts` and empty `bandwidths`.
/// Once `Request::Measured` lands, both readiness and the listing expose `contexts` and
/// `bandwidths.links` atomically.
#[test]
fn listed_transfer_and_readiness_wait_for_measured_despite_preserved_contexts() {
    use ::storage::protocol::{Bandwidths, ContextBytes, Link, LinkBandwidth, LinkEnd, Request};

    let gpu = [0x6B; 16];
    let gpu_link = Link {
        source: LinkEnd::Device { gpu },
        destination: LinkEnd::Device { gpu },
    };

    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("storage.sock");
    let (listener, lock) = bound(&socket);
    let mut server = server_on(listener);
    let first_stream = transfer_server(&mut server);
    let second_stream = transfer_server(&mut server);
    let control = Arc::new(Control::new().unwrap());
    let handle = running(server, Arc::clone(&control), lock);

    let mut operator = Client::connect(&socket, Role::Operator).unwrap();

    // First Transfer Server connects (`Hello`) without sending `Request::Measured` yet:
    // neither `transfer_ready` nor `Listing::transfer` may report it as calibrated.
    let mut first = hello(first_stream);
    assert!(!control.is_transfer_ready());
    assert!(operator.list().unwrap().transfer.is_none());

    let (resp, _) = first
        .call(
            &Request::Measured {
                bandwidths: Bandwidths {
                    links: vec![LinkBandwidth {
                        link: gpu_link.clone(),
                        bytes_per_second: 100_000_000_000,
                    }],
                    ..Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu,
                    bytes: 512 << 20,
                }],
                platform: None,
                granularities: vec![(gpu, 2 << 20)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(resp, ::storage::protocol::Response::Noted));
    assert!(control.wait_transfer_ready(Duration::from_secs(5)));
    let listed = operator
        .list()
        .unwrap()
        .transfer
        .expect("measured Transfer Server must be listed");
    assert!(listed.contexts.iter().any(|c| c.gpu == gpu));
    assert!(listed.bandwidths.links.iter().any(|l| l.link == gpu_link));

    // Disconnect the first Transfer Server: host-level `contexts` remain preserved for quota
    // accounting, while `measured` and `bandwidths` reset.
    drop(first);
    let deadline = Instant::now() + Duration::from_secs(5);
    while control.is_transfer_ready() || operator.list().unwrap().transfer.is_some() {
        assert!(
            Instant::now() < deadline,
            "disconnect did not clear transfer_ready and Listing::transfer"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // Second Transfer Server connects (`Hello`) BEFORE sending `Request::Measured`:
    // preserved `contexts` must NOT wake `wait_transfer_ready` or publish a listing with
    // `contexts` populated and `bandwidths.links == []`.
    let mut second = hello(second_stream);
    assert!(
        !control.wait_transfer_ready(Duration::from_millis(20)),
        "wait_transfer_ready must not wake before the restarted Transfer Server sends Measured"
    );
    assert!(
        operator.list().unwrap().transfer.is_none(),
        "Listing::transfer must stay None until the restarted Transfer Server sends Measured"
    );

    let (resp, _) = second
        .call(
            &Request::Measured {
                bandwidths: Bandwidths {
                    links: vec![LinkBandwidth {
                        link: gpu_link.clone(),
                        bytes_per_second: 120_000_000_000,
                    }],
                    ..Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu,
                    bytes: 512 << 20,
                }],
                platform: None,
                granularities: vec![(gpu, 2 << 20)],
            },
            &[],
        )
        .unwrap();
    assert!(matches!(resp, ::storage::protocol::Response::Noted));
    assert!(control.wait_transfer_ready(Duration::from_secs(5)));
    let listed_after = operator
        .list()
        .unwrap()
        .transfer
        .expect("restarted Transfer Server must be listed once Measured lands");
    assert!(listed_after.contexts.iter().any(|c| c.gpu == gpu));
    assert!(
        listed_after
            .bandwidths
            .links
            .iter()
            .any(|l| l.link == gpu_link && l.bytes_per_second == 120_000_000_000)
    );

    drop(second);
    drop(operator);
    control.stop();
    let _ = handle.join().unwrap();
}

/// `Listing::deployments[].claimed` reports the authoritative `(epoch, claimant, scope)` entries
/// currently retained in the server's ledger so a node daemon can reconcile its local GPU
/// retention table against the server, dropping retired, unclaimed, and rolled-back trial epochs.
#[test]
fn listing_reports_authoritative_claimed_scopes_and_drops_retired_and_unclaimed_ones() {
    use ::storage::protocol::{ClaimedScope, Role};

    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("storage.sock");
    let (listener, lock) = bound(&socket);
    let server = server_on(listener);
    let control = Arc::new(Control::new().unwrap());
    let handle = running(server, Arc::clone(&control), lock);

    let scope0 = ::storage::Scope {
        deployment: "demo".to_owned(),
        group: "engine".to_owned(),
        rank: 0,
    };
    let scope1 = ::storage::Scope {
        deployment: "demo".to_owned(),
        group: "engine".to_owned(),
        rank: 1,
    };
    let mut head = ::storage::ClaimClient::connect(&socket, "demo").unwrap();
    let _ = head
        .claim(
            Claimant::Head,
            1,
            vec![scope0.clone(), scope1.clone()],
            vec![],
        )
        .unwrap();
    head.publish(vec![1]).unwrap();
    let _ = head
        .claim(Claimant::Engine(10), 2, vec![scope0.clone()], vec![])
        .unwrap();

    let mut operator = Client::connect(&socket, Role::Operator).unwrap();
    let listing = operator.list().unwrap();
    let demo = listing
        .deployments
        .iter()
        .find(|d| d.deployment == "demo")
        .expect("claimed deployment listed");
    assert_eq!(
        demo.claimed,
        vec![
            ClaimedScope {
                epoch: 1,
                claimant: Claimant::Head,
                scope: scope0.clone(),
            },
            ClaimedScope {
                epoch: 1,
                claimant: Claimant::Head,
                scope: scope1.clone(),
            },
            ClaimedScope {
                epoch: 2,
                claimant: Claimant::Engine(10),
                scope: scope0.clone(),
            },
        ]
    );

    // Unclaim `scope1` from epoch 1 and roll back uncommitted trial epoch 2 by reconnecting as a
    // new head claiming epoch 1 alone (without explicitly retiring epoch 2).
    let _ = head.unclaim(1, vec![scope1]).unwrap();
    drop(head);
    let mut next_head = ::storage::ClaimClient::connect(&socket, "demo").unwrap();
    let _ = next_head
        .claim(Claimant::Head, 1, vec![scope0.clone()], vec![])
        .unwrap();

    let after = operator.list().unwrap();
    let demo_after = after
        .deployments
        .iter()
        .find(|d| d.deployment == "demo")
        .expect("claimed deployment listed after takeover");
    assert_eq!(
        demo_after.claimed,
        vec![ClaimedScope {
            epoch: 1,
            claimant: Claimant::Head,
            scope: scope0,
        }],
        "unclaimed scopes and rolled-back uncommitted trial epochs must vanish from claimed listing"
    );

    drop(operator);
    drop(next_head);
    control.stop();
    let _ = handle.join().unwrap();
}

/// Regression test (`#2232` P1): `Request::Restore` (`begin_move`) fails explicitly with
/// `ErrorKind::Unavailable` when the offloaded weight's target GPU has no reported startup
/// granularity, without entering `ReclaimQueue`.
#[test]
fn restore_refuses_gpu_without_startup_granularity() {
    use ::storage::protocol::ErrorKind;
    use hlse_core::device_storage::{ProcIdentity, Put, TensorAccess};

    use super::ledger::{Answer, Input};

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage.sock"));
    let mut server = server_on(listener);

    let gpu = [0x6B; 16];
    let dep = server.store.names.deployment_id("model");
    let scope_id = server.store.names.scope_id(&Scope {
        deployment: "model".to_owned(),
        group: "text".to_owned(),
        rank: 0,
    });
    let gpu_loc = server
        .store
        .names
        .location_id(Location::Device { gpu })
        .unwrap();
    let host_loc = server
        .store
        .names
        .location_id(Location::Host { numa_node: None })
        .unwrap();

    let head_id = 1;
    let worker_id = 2;
    let transfer_id = 3;
    let _ = server.take(Input::HeadConnect {
        head: head_id,
        deployment: dep,
    });
    let claim_secret = 42_u128;
    let _ = server.take(Input::Claim {
        head: head_id,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: claim_secret,
    });
    let _ = server.take(Input::LaunchProc {
        proc_id: worker_id,
        identity: ProcIdentity {
            deployment: dep,
            scope: scope_id,
            generation: 1,
        },
        epoch: 1,
        token: Some(claim_secret),
    });
    let _ = server.take(Input::ConnectProc { proc_id: worker_id });

    // Create and publish a 64-byte GPU weight, then offload it to host so its origin is `gpu_loc`.
    let Answer::Allocate(alloc) = server.take(Input::Allocate {
        proc_id: worker_id,
        location: gpu_loc,
        bytes: 64,
        tag: 1,
    }) else {
        panic!("expected Allocate token");
    };
    let storage = alloc.storage();
    let _ = server.take(alloc.done(64));
    let _ = server.take(Input::Put {
        proc_id: worker_id,
        tensors: vec![Put {
            key: Key([0x11; 32]),
            access: TensorAccess::Shared,
            storage,
            offset: 0,
            len: 64,
            meta: Vec::new(),
        }],
        storages: vec![storage],
    });
    let Answer::Moves(mut copies) = server.take(Input::Offload {
        head: head_id,
        epoch: 1,
        host: host_loc,
        tag: 1,
    }) else {
        panic!("expected Offload move");
    };
    assert_eq!(copies.len(), 1);
    let _ = server.take(copies.pop().unwrap().done(64));

    // Transfer Server is connected, but `gpu` has no reported startup granularity.
    server.transfers.persistent.client = Some(transfer_id);
    let err = server
        .begin_move((head_id, 99), "model", 1, false)
        .err()
        .expect("Restore targeting a GPU without startup granularity must fail explicitly");
    assert_eq!(err.0, ErrorKind::Unavailable);
    assert!(
        err.1.contains("allocation granularity"),
        "unexpected error message: {}",
        err.1
    );
    assert!(
        super::succession::MustBeEmpty::is_empty(&server.reclaim),
        "Restore refused on missing granularity must not enqueue ReclaimQueue waiters"
    );
}

/// Disconnecting a hosted epoch's `Role::Head` without `Request::Close` while a sibling epoch
/// remains actively connected from the same OS process must quarantine the abandoned session
/// fail-closed (`SessionLifecycle::Closing`, never freed early) WITHOUT mounting a blocking
/// `shootdowns.follow`, keeping `ShootDowns::prove_empty()` ready for live handover.
///
/// Conversely, when a standalone (or dying, `POLLHUP`) process disconnects its head without
/// `Request::Close`, `close_session` must deduplicate its PIDs, follow it through `shootdowns`,
/// and close the session cleanly once the process exits.
#[test]
fn hosted_epoch_head_disconnect_quarantines_on_live_sibling_and_follows_dying_process() {
    use hlse_core::device_storage::{Input, ProcIdentity};

    use super::succession::MustBeEmpty as _;

    let empty_open = |epoch| ::storage::runtime::Open {
        oldest: ::storage::runtime::VERSIONS.oldest(),
        newest: Some(::storage::runtime::VERSIONS.newest()),
        epoch,
        trial: false,
        regions: Vec::new(),
        classes: Vec::new(),
        trajectory: 0,
        groups: Vec::new(),
        schedulers: Vec::new(),
    };

    // --- Part 1: live shared resident host (sibling epoch still connected and healthy) ---
    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage-shared.sock"));
    let mut server = server_on(listener);

    let dep = server.store.names.deployment_id("model");
    let scope_id = server.store.names.scope_id(&Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    });
    let own_pid = rustix::process::getpid();
    let raw_pid = own_pid.as_raw_nonzero().get();
    let pidfd = Arc::new(
        rustix::process::pidfd_open(own_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );

    // Register daemon claimer + live serving epoch 1 (gen 1) + abandoned epoch 2 (gen 2) with
    // two worker connections, all sharing `raw_pid`.
    let claimer_id = 1;
    let serving_head_id = 2;
    let abandoned_head_id = 3;
    let worker_a_id = 4;
    let worker_b_id = 5;

    let _ = server.take(Input::HeadConnect {
        head: claimer_id,
        deployment: dep,
    });
    let claim_secret = 101_u128;
    let claim = Claim(claim_secret.to_le_bytes());
    let _ = server.take(Input::Claim {
        head: claimer_id,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: claim_secret,
    });
    let _ = server.take(Input::Claim {
        head: claimer_id,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 2,
        retire: Vec::new(),
        secret: claim_secret,
    });

    let insert_local =
        |server: &mut Server, id: u64, role: Role, pid: i32, pidfd: Arc<std::os::fd::OwnedFd>| {
            let (server_end, client_end) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut client = super::connections::admit_unix(server_end).unwrap();
            client.pid = pid;
            client.pidfd = Some(Arc::clone(&pidfd));
            client.role = Some(role);
            server.connections.clients.insert(id, client);
            server.connections.peers.insert(id, (pid, pidfd));
            client_end
        };

    let _serving_peer = insert_local(
        &mut server,
        serving_head_id,
        Role::Head {
            deployment: "model".into(),
            epoch: 1,
            generation: 1,
            claim: Some(claim),
        },
        raw_pid,
        Arc::clone(&pidfd),
    );
    let _abandoned_peer = insert_local(
        &mut server,
        abandoned_head_id,
        Role::Head {
            deployment: "model".into(),
            epoch: 2,
            generation: 2,
            claim: Some(claim),
        },
        raw_pid,
        Arc::clone(&pidfd),
    );
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let _worker_a_peer = insert_local(
        &mut server,
        worker_a_id,
        Role::Worker {
            scope: scope.clone(),
            generation: 2,
            claim,
            epoch: 2,
        },
        raw_pid,
        Arc::clone(&pidfd),
    );
    let _worker_b_peer = insert_local(
        &mut server,
        worker_b_id,
        Role::Worker {
            scope: scope.clone(),
            generation: 2,
            claim,
            epoch: 2,
        },
        raw_pid,
        Arc::clone(&pidfd),
    );

    let _ = server.take(Input::HeadConnect {
        head: serving_head_id,
        deployment: dep,
    });
    let _ = server.take(Input::HeadConnect {
        head: abandoned_head_id,
        deployment: dep,
    });
    for proc_id in [worker_a_id, worker_b_id] {
        let _ = server.take(Input::LaunchProc {
            proc_id,
            identity: ProcIdentity {
                deployment: dep,
                scope: scope_id,
                generation: 2,
            },
            epoch: 2,
            token: Some(claim_secret),
        });
        let _ = server.take(Input::ConnectProc { proc_id });
    }
    let _opened = server
        .open_session(
            abandoned_head_id,
            ("model", 2, 2),
            Some(claim),
            &empty_open(2),
        )
        .expect("epoch 2 session must open cleanly");
    assert!(
        server.sessions.session_epochs("model").contains(&2),
        "opened epoch 2 session must be tracked by Sessions"
    );
    assert_eq!(
        server.sessions.session_head_client("model", 1),
        Some(abandoned_head_id)
    );

    // Disconnect epoch 2's head WITHOUT `Request::Close` while epoch 1's head stays live on the
    // same OS PID. `close_session` must keep `Close` bound to the OS `pidfd` (never eagerly
    // dropping it at disconnect time so a `SIGKILL` fd-close race cannot orphan it), while
    // `quarantine_live_shared_follows` quarantines it once `NVML_PERIOD` elapses so live
    // switchover converges without deadlock.
    server.disconnect(abandoned_head_id);
    assert!(
        server.shootdowns.prove_empty().is_none(),
        "disconnect must keep Close bound to the OS pidfd instead of dropping it eagerly"
    );
    assert!(
        server.sessions.session_epochs("model").contains(&2),
        "abandoned session must stay quarantined (Closing), never unsafely freed"
    );
    assert_eq!(
        server.sessions.session_head_client("model", 1),
        None,
        "quarantined session must transition out of Open into Closing"
    );
    // Immediately at `t = 0` (< `NVML_PERIOD`), switchover must NOT prematurely drop `Close`
    // while a concurrent `SIGKILL` could still be closing sibling fds.
    server.quarantine_live_shared_follows();
    assert!(
        server.shootdowns.prove_empty().is_none(),
        "live shared follow younger than NVML_PERIOD must not be dropped prematurely"
    );
    std::thread::sleep(super::shoot::NVML_PERIOD + std::time::Duration::from_millis(5));
    server.quarantine_live_shared_follows();
    assert!(
        server.shootdowns.prove_empty().is_some(),
        "live switchover must quarantine a genuinely live shared host past NVML_PERIOD"
    );
    assert!(
        server.sessions.session_epochs("model").contains(&2),
        "quarantined live-shared session must stay closed-off in Closing, never freed early"
    );

    // --- Part 2: `SIGKILL` 1ms out-of-order fd-close race across two hosted epochs on one PID ---
    // Epoch 45 (gen 131) disconnects BEFORE epoch 46 (gen 133) while epoch 46's socket is STILL
    // open and `!pidfd_exited`; then 1ms later epoch 46 disconnects and the shared OS process is
    // `SIGKILL`ed. Both sessions must close cleanly with zero orphaned sessions.
    let (listener2, _lock2) = bound(&dir.path().join("storage-sigkill-race.sock"));
    let mut server2 = server_on(listener2);
    let dep2 = server2.store.names.deployment_id("model");
    let scope2 = server2.store.names.scope_id(&scope);

    let mut child = std::process::Command::new("/bin/sleep")
        .arg("60")
        .spawn()
        .unwrap();
    let child_raw_pid = child.id().cast_signed();
    let child_pid = rustix::process::Pid::from_child(&child);
    let child_pidfd = Arc::new(
        rustix::process::pidfd_open(child_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );

    let _ = server2.take(Input::HeadConnect {
        head: 1,
        deployment: dep2,
    });
    for epoch in [45_u64, 46] {
        let _ = server2.take(Input::Claim {
            head: 1,
            claimant: 0,
            scopes: vec![scope2],
            epoch,
            retire: Vec::new(),
            secret: 201,
        });
    }
    let claim2 = Claim(201_u128.to_le_bytes());
    let _head_45_peer = insert_local(
        &mut server2,
        2,
        Role::Head {
            deployment: "model".into(),
            epoch: 45,
            generation: 131,
            claim: Some(claim2),
        },
        child_raw_pid,
        Arc::clone(&child_pidfd),
    );
    let _worker_45_peer = insert_local(
        &mut server2,
        3,
        Role::Worker {
            scope: scope.clone(),
            generation: 131,
            claim: claim2,
            epoch: 45,
        },
        child_raw_pid,
        Arc::clone(&child_pidfd),
    );
    let _head_46_peer = insert_local(
        &mut server2,
        4,
        Role::Head {
            deployment: "model".into(),
            epoch: 46,
            generation: 133,
            claim: Some(claim2),
        },
        child_raw_pid,
        Arc::clone(&child_pidfd),
    );
    let _worker_46_peer = insert_local(
        &mut server2,
        5,
        Role::Worker {
            scope: scope.clone(),
            generation: 133,
            claim: claim2,
            epoch: 46,
        },
        child_raw_pid,
        Arc::clone(&child_pidfd),
    );
    for (head_id, worker_id, epoch, generation) in [(2, 3, 45, 131), (4, 5, 46, 133)] {
        let _ = server2.take(Input::HeadConnect {
            head: head_id,
            deployment: dep2,
        });
        let _ = server2.take(Input::LaunchProc {
            proc_id: worker_id,
            identity: ProcIdentity {
                deployment: dep2,
                scope: scope2,
                generation,
            },
            epoch,
            token: Some(201),
        });
        let _ = server2.take(Input::ConnectProc { proc_id: worker_id });
        server2
            .open_session(
                head_id,
                ("model", epoch, generation),
                Some(claim2),
                &empty_open(epoch),
            )
            .expect("hosted epoch session must open cleanly");
    }

    // Epoch 45 disconnects FIRST while epoch 46's socket is STILL open and NOT hung up.
    server2.disconnect(2);
    assert!(
        server2.shootdowns.prove_empty().is_none(),
        "first-disconnected hosted epoch must enter shootdowns.follow instead of dropping Close"
    );
    assert_eq!(
        server2.shootdowns.pending_pidfds().len(),
        1,
        "head and worker sharing one PID must be deduplicated into a single follow watch"
    );

    // 1ms later, epoch 46 disconnects and `SIGKILL` finishes killing the shared OS process.
    std::thread::sleep(std::time::Duration::from_millis(1));
    server2.disconnect(4);
    let _ = child.kill();
    let _ = child.wait();
    server2.advance_shootdowns();
    assert!(
        server2.shootdowns.prove_empty().is_some(),
        "both hosted follows must complete once the shared OS process exited"
    );
    assert!(
        server2.sessions.session_epochs("model").is_empty(),
        "both epoch 45 and epoch 46 sessions must close cleanly on SIGKILL with zero orphans"
    );

    // --- Part 3: live shared host survives past `shoot_down_s`, then later exits ---
    // Even if a disconnected hosted epoch stays parked past `shoot_down_s` while its OS process
    // serves a live sibling epoch, `Close` must stay bound to the `pidfd` so both sessions close
    // cleanly if and when that OS process eventually exits.
    let (listener3, _lock3) = bound(&dir.path().join("storage-shared-later-exit.sock"));
    let mut server3 = server_on(listener3);
    server3.shootdowns = super::shoot::ShootDowns::new(std::time::Duration::from_millis(25))
        .expect("short-deadline ShootDowns");
    let dep3 = server3.store.names.deployment_id("model");
    let scope3 = server3.store.names.scope_id(&scope);

    let mut child3 = std::process::Command::new("/bin/sleep")
        .arg("60")
        .spawn()
        .unwrap();
    let child3_raw_pid = child3.id().cast_signed();
    let child3_pid = rustix::process::Pid::from_child(&child3);
    let child3_pidfd = Arc::new(
        rustix::process::pidfd_open(child3_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );
    let _ = server3.take(Input::HeadConnect {
        head: 1,
        deployment: dep3,
    });
    for epoch in [1_u64, 2] {
        let _ = server3.take(Input::Claim {
            head: 1,
            claimant: 0,
            scopes: vec![scope3],
            epoch,
            retire: Vec::new(),
            secret: 301,
        });
    }
    let claim3 = Claim(301_u128.to_le_bytes());
    let _live_sibling = insert_local(
        &mut server3,
        2,
        Role::Head {
            deployment: "model".into(),
            epoch: 1,
            generation: 1,
            claim: Some(claim3),
        },
        child3_raw_pid,
        Arc::clone(&child3_pidfd),
    );
    let _aborted_sibling = insert_local(
        &mut server3,
        3,
        Role::Head {
            deployment: "model".into(),
            epoch: 2,
            generation: 2,
            claim: Some(claim3),
        },
        child3_raw_pid,
        Arc::clone(&child3_pidfd),
    );
    for (head_id, epoch, generation) in [(2, 1, 1), (3, 2, 2)] {
        let _ = server3.take(Input::HeadConnect {
            head: head_id,
            deployment: dep3,
        });
        server3
            .open_session(
                head_id,
                ("model", epoch, generation),
                Some(claim3),
                &empty_open(epoch),
            )
            .expect("session must open cleanly");
    }
    server3.disconnect(3);
    std::thread::sleep(std::time::Duration::from_millis(35));
    server3.advance_shootdowns();
    assert!(
        server3.shootdowns.prove_empty().is_none(),
        "live shared host past shoot_down_s must keep its Close bound to the OS pidfd"
    );
    // Later, the resident host exits: both epoch 1 and previously-disconnected epoch 2 close cleanly.
    server3.disconnect(2);
    let _ = child3.kill();
    let _ = child3.wait();
    server3.advance_shootdowns();
    assert!(server3.shootdowns.prove_empty().is_some());
    assert!(
        server3.sessions.session_epochs("model").is_empty(),
        "once the resident host eventually exits, both live and previously-aborted sessions close"
    );
}

/// Regression: `Request::Segments` (and `Grant`/`Withdraw`) must run asynchronously on the
/// buffer-pool thread without blocking the server's main loop, so concurrent high-priority
/// frames (`Request::SetLocalCopy`, `Request::LocalCopyDone`) on the same multiplexed `Head`
/// still complete immediately while a busy pool turn is in progress, and live-handover
/// quiescence (`Sessions::prove_empty`) tracks the in-flight query until `Notice::PoolReply`
/// delivers the response.
#[test]
fn segments_rpc_does_not_block_main_loop_while_pool_thread_is_busy() {
    use std::sync::mpsc;

    use super::ledger::Input;
    use ::storage::protocol::{ErrorKind, Request, Response, ServerMessage};
    use ::storage::runtime::Open;

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage-async-segments.sock"));
    let mut server = server_on(listener);
    let dep = server.store.names.deployment_id("model");
    let scope = Scope {
        deployment: "model".into(),
        group: "model".into(),
        rank: 0,
    };
    let scope_id = server.store.names.scope_id(&scope);
    let _ = server.take(Input::HeadConnect {
        head: 1,
        deployment: dep,
    });
    let _ = server.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: 401,
    });
    let claim = Claim(401_u128.to_le_bytes());
    let own_pid = rustix::process::getpid();
    let pid = own_pid.as_raw_nonzero().get();
    let pidfd = Arc::new(
        rustix::process::pidfd_open(own_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );
    let (server_end, client_end) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut client = super::connections::admit_unix(server_end).unwrap();
    client.role = Some(Role::Head {
        deployment: "model".into(),
        epoch: 1,
        generation: 1,
        claim: Some(claim),
    });
    client.pid = pid;
    client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(2, client);
    server.connections.peers.insert(2, (pid, pidfd));
    let mut head_conn = service::Connection::new(client_end).unwrap();

    let _ = server.take(Input::HeadConnect {
        head: 2,
        deployment: dep,
    });
    let open = Open {
        oldest: ::storage::runtime::VERSIONS.oldest(),
        newest: Some(::storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: Vec::new(),
        classes: Vec::new(),
        trajectory: 0,
        groups: Vec::new(),
        schedulers: Vec::new(),
    };
    server
        .open_session(2, ("model", 1, 1), Some(claim), &open)
        .expect("session must open cleanly");

    // Deterministically hold the buffer-pool thread mid-turn.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    server.sessions.send_test_pool_work(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
    });
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("pool thread must enter test barrier");

    // Queue `Request::Segments` followed by `Request::SetLocalCopy` on the same multiplexed Head.
    // `Segments` must return `Handling::Held` immediately without waiting for the pool thread,
    // and `SetLocalCopy` must complete right away on the very same `serve_high_queues()` pass.
    let client = server.connections.clients.get_mut(&2).unwrap();
    client.push_request(
        99,
        Request::Segments {
            region: "missing-region".into(),
            tail: None,
        },
        Vec::new(),
    );
    client.push_request(100, Request::SetLocalCopy { enabled: true }, Vec::new());

    server.serve_high_queues();
    server.flush_and_reap();
    assert!(
        server
            .connections
            .clients
            .get(&2)
            .unwrap()
            .local_copy_enabled,
        "subsequent high-priority RPC on the same multiplexed Head must not stall behind Segments"
    );
    assert!(
        server.sessions.prove_empty().is_none(),
        "in-flight async pool RPC must keep Sessions non-quiescent for live handover"
    );
    let (first_reply, _) = head_conn.recv_next_with::<ServerMessage>().unwrap();
    match first_reply {
        ServerMessage::Response {
            id: 100,
            response: Response::LocalCopyNoted,
        } => {}
        other => panic!("expected SetLocalCopy response while pool thread is busy, got {other:?}"),
    }

    // Release the pool thread and verify the deferred `Segments` reply arrives cleanly and
    // restores `Sessions::prove_empty()`.
    release_tx.send(()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while server.sessions.prove_empty().is_none() && std::time::Instant::now() < deadline {
        server.take_notices();
        server.flush_and_reap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(
        server.sessions.prove_empty().is_some(),
        "Sessions must return to quiescent once Notice::PoolReply drains"
    );
    let (second_reply, _) = head_conn.recv_next_with::<ServerMessage>().unwrap();
    match second_reply {
        ServerMessage::Response {
            id: 99,
            response:
                Response::Error {
                    kind: ErrorKind::Invalid,
                    ..
                },
        } => {}
        other => {
            panic!("expected deferred Segments error response for missing-region, got {other:?}")
        }
    }
}

/// Regression: a wire `Request::ReclaimFailed` answering an in-flight `Event::DescribeRelease`
/// (either before or after `Event::LiftReclaim` ends the plan) must clear the `HandoverBook`'s
/// `asking` / `stale_describes` tracking so `Plans::is_quiet()` and `Reclaim::prove_empty()`
/// return quiescent for Storage Server live handover instead of blocking succession forever.
#[test]
fn reclaim_failed_during_and_after_describe_keeps_reclaim_quiescent_for_handover() {
    use ::storage::protocol::{Event, Request, Response, ServerMessage, StorageTag};

    use super::ledger::Input;
    use super::succession::MustBeEmpty as _;

    const GPU: [u8; 16] = [0x44; 16];

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage-reclaim-failed-quiescent.sock"));
    let mut server = server_on(listener);
    let dep = server.store.names.deployment_id("model");
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let scope_id = server.store.names.scope_id(&scope);

    // Claim and publish epoch 1, then claim epoch 2 so epoch 1 is leaving.
    let _ = server.take(Input::HeadConnect {
        head: 1,
        deployment: dep,
    });
    let _ = server.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: 501,
    });
    let _ = server.take(Input::Publish {
        head: 1,
        epochs: vec![1],
    });
    let _ = server.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 2,
        retire: Vec::new(),
        secret: 501,
    });
    let claim = Claim(501_u128.to_le_bytes());

    let own_pid = rustix::process::getpid();
    let pid = own_pid.as_raw_nonzero().get();
    let pidfd = Arc::new(
        rustix::process::pidfd_open(own_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );

    // Connect epoch 1's head (speaking THIS_BUILD / RELEASE_PLANS).
    let (head_srv, head_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    head_cli
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let head_role = Role::Head {
        deployment: "model".into(),
        epoch: 1,
        generation: 1,
        claim: Some(claim),
    };
    let mut head_client = super::connections::admit_unix(head_srv).unwrap();
    head_client.version = ::storage::protocol::VERSIONS.newest();
    head_client.role = Some(head_role.clone());
    head_client.pid = pid;
    head_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(2, head_client);
    let mut head_conn = service::Connection::new(head_cli).unwrap();
    server.enter_ledger(2, &head_role, (pid, Arc::clone(&pidfd)));

    // Connect epoch 1's worker and reserve 900/1000 bytes on GPU so epoch 1 owns the GPU.
    let (w1_srv, w1_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    w1_cli
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let w1_role = Role::Worker {
        scope: scope.clone(),
        generation: 1,
        claim,
        epoch: 1,
    };
    let mut w1_client = super::connections::admit_unix(w1_srv).unwrap();
    w1_client.version = ::storage::protocol::VERSIONS.newest();
    w1_client.role = Some(w1_role.clone());
    w1_client.pid = pid;
    w1_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(3, w1_client);
    let mut w1_conn = service::Connection::new(w1_cli).unwrap();
    server.enter_ledger(3, &w1_role, (pid, Arc::clone(&pidfd)));
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(
            1,
            Request::Quota {
                gpu: GPU,
                total: 2000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 900)],
            },
            Vec::new(),
        );
    server.serve_high_queues();
    let _ = server.serve_one(3, false);
    server.drain_freed_gpus();
    server.send_events();
    server.flush_and_reap();
    match w1_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Response {
            id: 1,
            response: Response::Usage(_),
        } => {}
        other => panic!("expected worker 1 initial Quota response, got {other:?}"),
    }

    // Connect epoch 2's worker that will demand 300 bytes on GPU (200 bytes short).
    let (w2_srv, w2_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    w2_cli
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let w2_role = Role::Worker {
        scope,
        generation: 1,
        claim,
        epoch: 2,
    };
    let mut w2_client = super::connections::admit_unix(w2_srv).unwrap();
    w2_client.version = ::storage::protocol::VERSIONS.newest();
    w2_client.role = Some(w2_role.clone());
    w2_client.pid = pid;
    w2_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(4, w2_client);
    let mut w2_conn = service::Connection::new(w2_cli).unwrap();
    server.enter_ledger(4, &w2_role, (pid, pidfd));

    // Case 1: Request::ReclaimFailed arrives BEFORE LiftReclaim while DescribeRelease is in flight.
    server
        .connections
        .clients
        .get_mut(&4)
        .unwrap()
        .push_request(
            1,
            Request::Quota {
                gpu: GPU,
                total: 2000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 300)],
            },
            Vec::new(),
        );
    server.serve_high_queues();
    let _ = server.serve_one(4, false);
    server.flush_and_reap();
    match head_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Event(Event::DescribeRelease { gpu, need }) => {
            assert_eq!((gpu, need), (GPU, 200));
        }
        other => panic!("expected DescribeRelease, got {other:?}"),
    }
    assert!(
        !server.reclaim.plans.is_quiet(),
        "in-flight DescribeRelease must keep plans non-quiet"
    );
    assert!(server.reclaim.prove_empty().is_none());

    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .push_request(
            10,
            Request::ReclaimFailed {
                gpu: GPU,
                reason: "demote_unheld shortage".into(),
            },
            Vec::new(),
        );
    server.serve_high_queues();
    server.flush_and_reap();

    // Drain ReclaimNoted + LiftReclaim on head and QuotaExceeded error on worker 2.
    let mut saw_lift = false;
    for _ in 0..2 {
        match head_conn
            .try_recv_with::<ServerMessage>()
            .unwrap()
            .expect("expected flushed message")
            .0
        {
            ServerMessage::Response {
                id: 10,
                response: Response::ReclaimNoted,
            } => {}
            ServerMessage::Event(Event::LiftReclaim { gpu }) => {
                assert_eq!(gpu, GPU);
                saw_lift = true;
            }
            other => panic!("unexpected head message: {other:?}"),
        }
    }
    assert!(
        saw_lift,
        "head must receive LiftReclaim after ReclaimFailed"
    );
    match w2_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Response {
            id: 1,
            response: Response::Error { .. },
        } => {}
        other => panic!("expected worker 2 quota refusal, got {other:?}"),
    }

    assert!(
        server.reclaim.plans.is_quiet(),
        "ReclaimFailed during DescribeRelease must not leak stale_describes"
    );
    assert!(
        server.reclaim.prove_empty().is_some(),
        "Reclaim must be quiescent for Storage Server handover after ReclaimFailed"
    );

    // Case 2: Demand settles -> LiftReclaim records stale_describes = 1 -> stale ReclaimFailed
    // arrives and restores quiescence cleanly.
    server
        .connections
        .clients
        .get_mut(&4)
        .unwrap()
        .push_request(
            2,
            Request::Quota {
                gpu: GPU,
                total: 2000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 300)],
            },
            Vec::new(),
        );
    server.serve_high_queues();
    let _ = server.serve_one(4, false);
    server.flush_and_reap();
    match head_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Event(Event::DescribeRelease { gpu, need }) => {
            assert_eq!((gpu, need), (GPU, 200));
        }
        other => panic!("expected second DescribeRelease, got {other:?}"),
    }

    // Predecessor frees private storage -> worker 2 settles -> LiftReclaim -> stale_describes = 1.
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(
            2,
            Request::Quota {
                gpu: GPU,
                total: 2000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 700)],
            },
            Vec::new(),
        );
    server.serve_high_queues();
    let _ = server.serve_one(3, false);
    server.drain_freed_gpus();
    server.send_events();
    server.flush_and_reap();
    match w1_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Response {
            id: 2,
            response: Response::Usage(_),
        } => {}
        other => panic!("expected worker 1 release Quota response, got {other:?}"),
    }
    match head_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Event(Event::LiftReclaim { gpu }) => assert_eq!(gpu, GPU),
        other => panic!("expected LiftReclaim after early settle, got {other:?}"),
    }
    match w2_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Response {
            id: 2,
            response: Response::Usage(_),
        } => {}
        other => panic!("expected Quota response after private release, got {other:?}"),
    }
    assert!(
        !server.reclaim.plans.is_quiet(),
        "unanswered lifted DescribeRelease must stay non-quiet until stale reply arrives"
    );
    assert!(server.reclaim.prove_empty().is_none());

    // Stale ReclaimFailed arrives -> consumes stale_describes and removes the tombstone.
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .push_request(
            11,
            Request::ReclaimFailed {
                gpu: GPU,
                reason: "late describe failure".into(),
            },
            Vec::new(),
        );
    server.serve_high_queues();
    server.flush_and_reap();
    match head_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Response {
            id: 11,
            response: Response::ReclaimNoted,
        } => {}
        other => panic!("expected ReclaimNoted for stale ReclaimFailed, got {other:?}"),
    }
    assert!(
        server.reclaim.plans.is_quiet(),
        "stale ReclaimFailed must clear stale_describes tombstone"
    );
    assert!(
        server.reclaim.prove_empty().is_some(),
        "Reclaim must return quiescent once stale ReclaimFailed is absorbed"
    );

    // Case 3: Malformed ReleasePlan (zero-byte step) answering DescribeRelease emits Rejected,
    // fails the demand, and ends the plan without leaking stale_describes.
    server
        .connections
        .clients
        .get_mut(&4)
        .unwrap()
        .push_request(
            3,
            Request::Quota {
                gpu: GPU,
                total: 2000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 500)],
            },
            Vec::new(),
        );
    server.serve_high_queues();
    let _ = server.serve_one(4, false);
    server.flush_and_reap();
    match head_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Event(Event::DescribeRelease { gpu, need }) => {
            assert_eq!((gpu, need), (GPU, 200));
        }
        other => panic!("expected third DescribeRelease, got {other:?}"),
    }
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .push_request(
            12,
            Request::ReleasePlan {
                gpu: GPU,
                steps: vec![::storage::protocol::ReleaseStep {
                    object: 1,
                    bytes: 0,
                    chain: None,
                    holders: Vec::new(),
                }],
                complete: true,
                lends: Vec::new(),
            },
            Vec::new(),
        );
    server.serve_high_queues();
    server.drain_freed_gpus();
    server.send_events();
    server.flush_and_reap();
    let mut saw_lift = false;
    for _ in 0..2 {
        match head_conn
            .try_recv_with::<ServerMessage>()
            .unwrap()
            .expect("expected flushed message")
            .0
        {
            ServerMessage::Response {
                id: 12,
                response: Response::ReclaimNoted,
            } => {}
            ServerMessage::Event(Event::LiftReclaim { gpu }) => {
                assert_eq!(gpu, GPU);
                saw_lift = true;
            }
            other => panic!("unexpected head message after rejected plan: {other:?}"),
        }
    }
    assert!(
        saw_lift,
        "head must receive LiftReclaim after rejected ReleasePlan"
    );
    match w2_conn
        .try_recv_with::<ServerMessage>()
        .unwrap()
        .expect("expected flushed message")
        .0
    {
        ServerMessage::Response {
            id: 3,
            response: Response::Error { .. },
        } => {}
        other => panic!("expected worker 2 quota refusal after rejected plan, got {other:?}"),
    }
    assert!(
        server.reclaim.plans.is_quiet(),
        "rejected ReleasePlan must not leak stale_describes"
    );
    assert!(
        server.reclaim.prove_empty().is_some(),
        "Reclaim must remain quiescent after rejected ReleasePlan"
    );
}

/// Regression: when a `StorageTag::TransferContext` physical overrun stands on a GPU alongside
/// reclaimable engine targets (`has_engine_demand == true`):
/// 1. `WindowEnd` and closing a non-final session or exposure while another session/exposure still
///    pins the GPU must NOT prematurely arm Transfer Server context teardown (avoiding mid-transfer
///    primary-context churn);
/// 2. Closing the LAST session (or deregistering the LAST exposure) on that GPU must immediately
///    arm Transfer Server context release even while engine reclaim targets remain unexhausted,
///    so an idle overrun context yields its memory and delivers `Event::LiftReclaim` instead of
///    forcing live engine epochs to evict KV cache.
#[test]
fn closing_last_session_or_exposure_arms_overrun_transfer_context_release_despite_engine_demand() {
    use std::collections::BTreeSet;

    use ::storage::protocol::{
        Bandwidths, ContextBytes, Event, Link, LinkBandwidth, LinkEnd, Request, Response,
        ServerMessage, StorageTag,
    };

    use super::ledger::Input;

    const GPU: [u8; 16] = [0x88; 16];

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage-transfer-idle-overrun.sock"));
    let mut server = server_on(listener);
    let dep = server.store.names.deployment_id("model");
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let scope_id = server.store.names.scope_id(&scope);

    // Claim epoch 1 for "model".
    let _ = server.take(Input::HeadConnect {
        head: 1,
        deployment: dep,
    });
    let _ = server.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: 601,
    });
    let claim = Claim(601_u128.to_le_bytes());

    let own_pid = rustix::process::getpid();
    let pid = own_pid.as_raw_nonzero().get();
    let pidfd = Arc::new(
        rustix::process::pidfd_open(own_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );

    let step = |server: &mut Server| {
        let _ = server.serve_queues();
        server.drain_freed_gpus();
        server.send_events();
        server.flush_and_reap();
    };
    let drain_all = |conn: &mut service::Connection| -> Vec<ServerMessage> {
        let mut out = Vec::new();
        while let Some((msg, _)) = conn.try_recv_with::<ServerMessage>().unwrap() {
            out.push(msg);
        }
        out
    };

    // Connect engine head (id=2), engine worker (id=3), and Transfer Server (id=10).
    let (head_srv, head_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    let head_role = Role::Head {
        deployment: "model".into(),
        epoch: 1,
        generation: 1,
        claim: Some(claim),
    };
    let mut head_client = super::connections::admit_unix(head_srv).unwrap();
    head_client.version = ::storage::protocol::VERSIONS.newest();
    head_client.role = Some(head_role.clone());
    head_client.pid = pid;
    head_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(2, head_client);
    let mut head_conn = service::Connection::new(head_cli).unwrap();
    server.enter_ledger(2, &head_role, (pid, Arc::clone(&pidfd)));

    let (worker_srv, worker_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    let worker_role = Role::Worker {
        scope,
        generation: 1,
        claim,
        epoch: 1,
    };
    let mut worker_client = super::connections::admit_unix(worker_srv).unwrap();
    worker_client.version = ::storage::protocol::VERSIONS.newest();
    worker_client.role = Some(worker_role.clone());
    worker_client.pid = pid;
    worker_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(3, worker_client);
    let mut worker_conn = service::Connection::new(worker_cli).unwrap();
    server.enter_ledger(3, &worker_role, (pid, Arc::clone(&pidfd)));

    let (tx_srv, tx_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut tx_client = super::connections::admit_unix(tx_srv).unwrap();
    tx_client.version = ::storage::protocol::VERSIONS.newest();
    tx_client.child = Some(::storage::protocol::Child::TransferServer);
    tx_client.role = Some(Role::Transfer);
    tx_client.pid = pid;
    tx_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(10, tx_client);
    server.transfers.persistent.client = Some(10);
    let mut tx_conn = service::Connection::new(tx_cli).unwrap();

    // Transfer Server reports initial GPU calibration so `OpenSession` accepts `GPU`.
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            1,
            Request::Measured {
                bandwidths: Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Device { gpu: GPU },
                            destination: LinkEnd::Device { gpu: GPU },
                        },
                        bytes_per_second: 100_000_000_000,
                    }],
                    ..Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 600,
                }],
                platform: None,
                granularities: vec![(GPU, 2 << 20)],
            },
            Vec::new(),
        );
    step(&mut server);
    assert!(matches!(
        drain_all(&mut tx_conn).as_slice(),
        [ServerMessage::Response {
            id: 1,
            response: Response::Noted
        }]
    ));

    // Engine worker reserves 700 / 1000 bytes on GPU, leaving 300 bytes of headroom.
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(
            1,
            Request::Quota {
                gpu: GPU,
                total: 4000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 700)],
            },
            Vec::new(),
        );
    step(&mut server);
    assert!(matches!(
        drain_all(&mut worker_conn).as_slice(),
        [ServerMessage::Response {
            id: 1,
            response: Response::Usage(_)
        }]
    ));
    let loc = server
        .store
        .names
        .find_gpu(&GPU)
        .expect("GPU must be registered");

    // --- Part A: close_transfer with two overlapping sessions ---
    // Open two transfer sessions pinning `GPU`.
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(2, Request::OpenSession { gpus: vec![GPU] }, Vec::new());
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(3, Request::OpenSession { gpus: vec![GPU] }, Vec::new());
    step(&mut server);
    let worker_msgs = drain_all(&mut worker_conn);
    let (s1, s2) = match worker_msgs.as_slice() {
        [
            ServerMessage::Response {
                id: 2,
                response: Response::SessionOpened { session: s1 },
            },
            ServerMessage::Response {
                id: 3,
                response: Response::SessionOpened { session: s2 },
            },
        ] => (*s1, *s2),
        other => panic!("expected two SessionOpened responses, got {other:?}"),
    };
    let _ = drain_all(&mut tx_conn);

    // Transfer Server retains its 600-byte context inside a measurement window, creating a 300-byte
    // overrun while engine epoch 1 is a live reclaim target (`has_engine_demand == true`).
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(2, Request::WindowBegin { gpu: GPU }, Vec::new());
    step(&mut server);
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            3,
            Request::WindowEnd {
                gpu: GPU,
                total: 4000,
                tag: StorageTag::TransferContext,
                bytes: 600,
            },
            Vec::new(),
        );
    step(&mut server);

    let head_msgs = drain_all(&mut head_conn);
    assert!(
        matches!(
            head_msgs.as_slice(),
            [ServerMessage::Event(Event::Reclaim { gpu, bytes: 300 })] if *gpu == GPU
        ),
        "engine head must receive overrun Event::Reclaim(300), got {head_msgs:?}"
    );
    let tx_msgs = drain_all(&mut tx_conn);
    assert!(
        tx_msgs
            .iter()
            .all(|msg| !matches!(msg, ServerMessage::Event(Event::Reclaim { .. }))),
        "WindowEnd must not arm TransferContext teardown while engine reclaim targets exist: {tx_msgs:?}"
    );
    assert_eq!(server.reclaim.overrun_on(loc), 300);

    // Branch 1: closing `s1` while `s2` still pins `GPU` must NOT arm context release while engine
    // reclaim targets remain unexhausted.
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(4, Request::CloseSession { session: s1 }, Vec::new());
    step(&mut server);
    let _ = drain_all(&mut worker_conn);
    let tx_after_s1 = drain_all(&mut tx_conn);
    assert!(
        matches!(
            tx_after_s1.as_slice(),
            [ServerMessage::Event(Event::Session { session, gpus })]
                if *session == s1 && gpus.is_empty()
        ),
        "closing a non-final session must not emit Event::Reclaim while another session pins GPU: {tx_after_s1:?}"
    );

    // Branch 2: closing the last session `s2` must immediately arm TransferContext release even
    // though `engine_head` still has an unexhausted standing reclaim demand.
    assert!(
        drain_all(&mut head_conn).is_empty(),
        "engine head must still hold an unlifted standing reclaim demand"
    );
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(5, Request::CloseSession { session: s2 }, Vec::new());
    step(&mut server);
    let _ = drain_all(&mut worker_conn);
    let tx_after_s2 = drain_all(&mut tx_conn);
    assert!(
        matches!(
            tx_after_s2.as_slice(),
            [
                ServerMessage::Event(Event::Session { session, gpus }),
                ServerMessage::Event(Event::Reclaim { gpu, bytes: 300 }),
            ] if *session == s2 && gpus.is_empty() && *gpu == GPU
        ),
        "closing the last session with standing overrun must immediately arm Event::Reclaim(300): {tx_after_s2:?}"
    );

    // Transfer Server releases its context (bytes = 0) -> clears overrun and delivers LiftReclaim.
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(4, Request::WindowBegin { gpu: GPU }, Vec::new());
    step(&mut server);
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            5,
            Request::WindowEnd {
                gpu: GPU,
                total: 4000,
                tag: StorageTag::TransferContext,
                bytes: 0,
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut tx_conn);
    let head_after_release = drain_all(&mut head_conn);
    assert!(
        matches!(
            head_after_release.as_slice(),
            [ServerMessage::Event(Event::LiftReclaim { gpu })] if *gpu == GPU
        ),
        "releasing the idle overrun context must lift engine reclaim, got {head_after_release:?}"
    );
    assert_eq!(server.reclaim.overrun_on(loc), 0);

    // --- Part B: release_exposure_gpus with two overlapping exposures ---
    server
        .transfers
        .exposure_gpus
        .insert(101, BTreeSet::from([GPU]));
    server
        .transfers
        .exposure_gpus
        .insert(102, BTreeSet::from([GPU]));
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(6, Request::WindowBegin { gpu: GPU }, Vec::new());
    step(&mut server);
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            7,
            Request::WindowEnd {
                gpu: GPU,
                total: 4000,
                tag: StorageTag::TransferContext,
                bytes: 600,
            },
            Vec::new(),
        );
    step(&mut server);
    let head_msgs_b = drain_all(&mut head_conn);
    assert!(
        matches!(
            head_msgs_b.as_slice(),
            [ServerMessage::Event(Event::Reclaim { gpu, bytes: 300 })] if *gpu == GPU
        ),
        "engine head must receive second overrun Event::Reclaim(300), got {head_msgs_b:?}"
    );
    let tx_msgs_b = drain_all(&mut tx_conn);
    assert!(
        tx_msgs_b
            .iter()
            .all(|msg| !matches!(msg, ServerMessage::Event(Event::Reclaim { .. }))),
        "WindowEnd must not arm TransferContext teardown while engine reclaim targets exist: {tx_msgs_b:?}"
    );

    // Deregistering exposure 101 while exposure 102 still touches `GPU` must NOT arm release.
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            8,
            Request::Deregistered {
                request: 101,
                failure: None,
            },
            Vec::new(),
        );
    step(&mut server);
    let tx_after_exp1 = drain_all(&mut tx_conn);
    assert!(
        tx_after_exp1
            .iter()
            .all(|msg| !matches!(msg, ServerMessage::Event(Event::Reclaim { .. }))),
        "deregistering a non-final exposure must not arm Event::Reclaim while another exposure pins GPU: {tx_after_exp1:?}"
    );

    // Deregistering the last exposure 102 with no open sessions must immediately arm release.
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            9,
            Request::Deregistered {
                request: 102,
                failure: None,
            },
            Vec::new(),
        );
    step(&mut server);
    let tx_after_exp2 = drain_all(&mut tx_conn);
    assert!(
        tx_after_exp2
            .iter()
            .any(|msg| matches!(msg, ServerMessage::Event(Event::Reclaim { gpu, bytes: 300 }) if *gpu == GPU)),
        "deregistering the last exposure with standing overrun must immediately arm Event::Reclaim(300): {tx_after_exp2:?}"
    );
}

/// Lender-side zero-leak eviction barrier for protocol v68 (`FABRIC_IMPORT_CACHE`):
/// 1. A peer watcher subscribing via `Request::WatchFabric` causes subsequent `Request::Expose`
///    calls for that `(deployment, reader)` to track every exposed fabric-backed storage.
/// 2. When that storage is freed, the server batches `Event::EvictFabric` to the watcher alongside
///    `Event::StoragesReleased` to the local Transfer Server and holds both `releasing_bytes` and
///    the freeing client's response until BOTH local `Request::Released` AND peer
///    `Request::FabricEvicted` arrive (rejecting spoofed acks from other peers).
/// 3. Disconnecting the watcher while an eviction is in flight settles the barrier cleanly and
///    drops all tracking state.
/// 4. A legacy peer speaking `< FABRIC_IMPORT_CACHE` is rejected for `WatchFabric`.
#[test]
fn fabric_watcher_gates_storage_release_until_peer_evicted_or_disconnected() {
    use ::storage::protocol::{
        ErrorKind, Event, Extent, FABRIC_IMPORT_CACHE, FabricHandle, Location, PeerReader, Region,
        Request, Response, ServerMessage, StorageRecord,
    };

    const GPU: [u8; 16] = [0x91; 16];
    const BYTES: u64 = 64 << 20;
    const HANDLE_A: FabricHandle = FabricHandle([0x55; 64]);
    const HANDLE_B: FabricHandle = FabricHandle([0x66; 64]);

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage-fabric-evict-gate.sock"));
    let mut server = server_on(listener);
    let gpu_loc = server
        .store
        .names
        .location_id(Location::Device { gpu: GPU })
        .unwrap();
    let dep = server.store.names.deployment_id("model");
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let scope_id = server.store.names.scope_id(&scope);

    let _ = server.take(super::ledger::Input::HeadConnect {
        head: 1,
        deployment: dep,
    });
    let _ = server.take(super::ledger::Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: 701,
    });
    let claim = Claim(701_u128.to_le_bytes());

    let own_pid = rustix::process::getpid();
    let pid = own_pid.as_raw_nonzero().get();
    let pidfd = Arc::new(
        rustix::process::pidfd_open(own_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );

    let step = |server: &mut Server| {
        let _ = server.serve_queues();
        server.drain_freed_gpus();
        server.send_events();
        server.flush_and_reap();
    };
    let drain_all = |conn: &mut service::Connection| -> Vec<ServerMessage> {
        let mut out = Vec::new();
        while let Some((msg, _)) = conn.try_recv_with::<ServerMessage>().unwrap() {
            out.push(msg);
        }
        out
    };

    // Connect worker (3), local Transfer Server (10), peer expose (20), peer watcher (21), and
    // legacy peer (22).
    let (worker_srv, worker_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut worker_client = super::connections::admit_unix(worker_srv).unwrap();
    worker_client.version = FABRIC_IMPORT_CACHE;
    worker_client.role = Some(Role::Worker {
        scope: scope.clone(),
        generation: 1,
        claim,
        epoch: 1,
    });
    worker_client.pid = pid;
    worker_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(3, worker_client);
    let mut worker_conn = service::Connection::new(worker_cli).unwrap();

    let (tx_srv, tx_cli) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut tx_client = super::connections::admit_unix(tx_srv).unwrap();
    tx_client.version = FABRIC_IMPORT_CACHE;
    tx_client.child = Some(::storage::protocol::Child::TransferServer);
    tx_client.role = Some(Role::Transfer);
    tx_client.pid = pid;
    tx_client.pidfd = Some(Arc::clone(&pidfd));
    server.connections.clients.insert(10, tx_client);
    server.transfers.persistent.client = Some(10);
    let mut tx_conn = service::Connection::new(tx_cli).unwrap();

    let make_peer =
        |server: &mut Server, id: crate::ClientId, version: u32| -> service::Connection {
            let (srv, cli) = std::os::unix::net::UnixStream::pair().unwrap();
            let mut client = super::connections::admit_unix(srv).unwrap();
            client.version = version;
            client.role = Some(Role::Peer {
                deployment: "model".into(),
            });
            server.connections.clients.insert(id, client);
            service::Connection::new(cli).unwrap()
        };
    let mut peer_expose_conn = make_peer(&mut server, 20, FABRIC_IMPORT_CACHE);
    let mut peer_watch_conn = make_peer(&mut server, 21, FABRIC_IMPORT_CACHE);
    let mut legacy_peer_conn = make_peer(&mut server, 22, FABRIC_IMPORT_CACHE - 1);

    let reader = PeerReader {
        server: [0x22; 16],
        generation: 3,
    };

    // Legacy peer (< 68) cannot subscribe to WatchFabric.
    server
        .connections
        .clients
        .get_mut(&22)
        .unwrap()
        .push_request(
            1,
            Request::WatchFabric {
                deployment: "model".into(),
                reader,
            },
            Vec::new(),
        );
    step(&mut server);
    assert!(matches!(
        drain_all(&mut legacy_peer_conn).as_slice(),
        [ServerMessage::Response {
            id: 1,
            response: Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        }]
    ));

    // v68 peer watcher subscribes.
    server
        .connections
        .clients
        .get_mut(&21)
        .unwrap()
        .push_request(
            1,
            Request::WatchFabric {
                deployment: "model".into(),
                reader,
            },
            Vec::new(),
        );
    step(&mut server);
    assert!(matches!(
        drain_all(&mut peer_watch_conn).as_slice(),
        [ServerMessage::Response {
            id: 1,
            response: Response::WatchingFabric
        }]
    ));

    // Insert two fabric-backed device storages (9001, 9002) and expose both to `reader`.
    let put_fabric_storage = |server: &mut Server, storage_id: u64, handle: FabricHandle| {
        let (fd, _) =
            crate::memory::shared_memory("test-lender-fabric", 4096, None, false).unwrap();
        server.store.insert_backing(
            storage_id,
            super::ledger::Backing {
                descriptor: fd,
                record: StorageRecord {
                    location: Location::Device { gpu: GPU },
                    bytes: BYTES,
                    fabric: Some(handle),
                    segment: None,
                },
            },
        );
        server
            .transfers
            .persistent
            .fabric_watchers
            .cached_by
            .insert(storage_id, (handle, std::collections::BTreeSet::from([21])));
    };
    put_fabric_storage(&mut server, 9001, HANDLE_A);
    put_fabric_storage(&mut server, 9002, HANDLE_B);
    // Sanity-check that `Request::Expose` rejects an empty range cleanly on peer 20 without
    // interfering with watcher 21.
    server
        .connections
        .clients
        .get_mut(&20)
        .unwrap()
        .push_request(
            1,
            Request::Expose {
                deployment: "model".into(),
                ranges: Vec::new(),
                transport: hlse::kv::Transport::Nixl,
                reader: Some(reader),
                fabric_only: true,
            },
            Vec::new(),
        );
    step(&mut server);
    assert!(matches!(
        drain_all(&mut peer_expose_conn).as_slice(),
        [ServerMessage::Response {
            id: 1,
            response: Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        }]
    ));
    let _ = Extent {
        region: Region::Tensor {
            key: ::storage::Key([0; 32]),
            at: None,
        },
        offset: 0,
        bytes: BYTES,
    };

    // Free storage 9001 and hold worker request 100 until released.
    assert!(server.storage_freed(9001, true));
    server.storage_released(9001, Some((gpu_loc, BYTES)));
    server.respond_once_released((3, 100), (Response::Noted, Vec::new()), vec![9001]);
    step(&mut server);

    assert_eq!(server.transfers.releasing_bytes_on(gpu_loc), BYTES);
    assert!(
        drain_all(&mut worker_conn).is_empty(),
        "worker response must remain held until local and peer releases complete"
    );
    let tx_events = drain_all(&mut tx_conn);
    assert!(tx_events.iter().any(|msg| matches!(
        msg,
        ServerMessage::Event(Event::StoragesReleased { storages }) if storages == &[9001]
    )));
    let watch_events = drain_all(&mut peer_watch_conn);
    let seq_a = match watch_events.as_slice() {
        [ServerMessage::Event(Event::EvictFabric { seq, handles })] => {
            assert_eq!(handles, &[HANDLE_A]);
            *seq
        }
        other => panic!("expected single Event::EvictFabric for HANDLE_A, got {other:?}"),
    };

    // Local Transfer Server reports 9001 released: GPU bytes and worker response MUST STILL WAIT
    // for peer watcher 21's `Request::FabricEvicted`!
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            1,
            Request::Released {
                storages: vec![9001],
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut tx_conn);
    assert_eq!(
        server.transfers.releasing_bytes_on(gpu_loc),
        BYTES,
        "GPU releasing_bytes must stay accounted until peer watcher confirms eviction"
    );
    assert!(
        drain_all(&mut worker_conn).is_empty(),
        "worker response must stay held after local Released until peer FabricEvicted arrives"
    );

    // A different peer (20) trying to spoof `FabricEvicted { seq: seq_a }` must be rejected.
    server
        .connections
        .clients
        .get_mut(&20)
        .unwrap()
        .push_request(2, Request::FabricEvicted { seq: seq_a }, Vec::new());
    step(&mut server);
    assert!(matches!(
        drain_all(&mut peer_expose_conn).as_slice(),
        [ServerMessage::Response {
            id: 2,
            response: Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        }]
    ));
    assert_eq!(server.transfers.releasing_bytes_on(gpu_loc), BYTES);

    // Watcher 21 confirms `FabricEvicted { seq: seq_a }`: barrier clears, releasing_bytes hits 0,
    // and worker immediately receives its held response 100!
    server
        .connections
        .clients
        .get_mut(&21)
        .unwrap()
        .push_request(2, Request::FabricEvicted { seq: seq_a }, Vec::new());
    step(&mut server);
    assert!(matches!(
        drain_all(&mut peer_watch_conn).as_slice(),
        [ServerMessage::Response {
            id: 2,
            response: Response::Noted
        }]
    ));
    assert_eq!(server.transfers.releasing_bytes_on(gpu_loc), 0);
    assert!(matches!(
        drain_all(&mut worker_conn).as_slice(),
        [ServerMessage::Response {
            id: 100,
            response: Response::Noted
        }]
    ));

    // Now free storage 9002, complete local `Released`, then disconnect watcher 21 without acking:
    // disconnect must settle the eviction barrier and release worker request 101.
    assert!(server.storage_freed(9002, true));
    server.storage_released(9002, Some((gpu_loc, BYTES)));
    server.respond_once_released((3, 101), (Response::Noted, Vec::new()), vec![9002]);
    step(&mut server);
    let _ = drain_all(&mut tx_conn);
    let watch_events_b = drain_all(&mut peer_watch_conn);
    assert!(matches!(
        watch_events_b.as_slice(),
        [ServerMessage::Event(Event::EvictFabric { handles, .. })] if handles == &[HANDLE_B]
    ));
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            2,
            Request::Released {
                storages: vec![9002],
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut tx_conn);
    assert_eq!(server.transfers.releasing_bytes_on(gpu_loc), BYTES);
    assert!(drain_all(&mut worker_conn).is_empty());

    server.disconnect(21);
    step(&mut server);
    assert_eq!(server.transfers.releasing_bytes_on(gpu_loc), 0);
    assert!(matches!(
        drain_all(&mut worker_conn).as_slice(),
        [ServerMessage::Response {
            id: 101,
            response: Response::Noted
        }]
    ));
    assert!(
        server
            .transfers
            .persistent
            .fabric_watchers
            .watchers
            .is_empty()
    );
    assert!(
        server
            .transfers
            .persistent
            .fabric_watchers
            .by_reader
            .is_empty()
    );
    assert!(
        server
            .transfers
            .persistent
            .fabric_watchers
            .cached_by
            .is_empty()
    );
}

/// Regression for E06 (`#1601`): two-stage GPU reclaim must reclaim engine targets first and MUST
/// NOT emit `Event::Reclaim` to tear down `TransferServer`'s `StorageTag::TransferContext` while
/// reclaimable engine targets exist; once all engine targets report `exhausted = true` and a
/// shortfall coverable by `TransferContext` remains, Stage 2 immediately requests
/// `TransferContext` release and satisfies the waiting reservation instead of refusing prematurely.
#[test]
fn two_stage_reclaim_defers_transfer_context_until_engine_targets_exhaust() {
    use ::storage::protocol::{
        Bandwidths, ContextBytes, Event, Link, LinkBandwidth, LinkEnd, Request, Response,
        ServerMessage, StorageTag,
    };

    use super::ledger::Input;

    const GPU: [u8; 16] = [0xE6; 16];

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage-two-stage-reclaim.sock"));
    let mut server = server_on(listener);
    let dep = server.store.names.deployment_id("model");
    let scope = Scope {
        deployment: "model".into(),
        group: "text".into(),
        rank: 0,
    };
    let scope_id = server.store.names.scope_id(&scope);

    // Claim epochs 1 and 2 for "model".
    let _ = server.take(Input::HeadConnect {
        head: 1,
        deployment: dep,
    });
    let _ = server.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 1,
        retire: Vec::new(),
        secret: 701,
    });
    let _ = server.take(Input::Claim {
        head: 1,
        claimant: 0,
        scopes: vec![scope_id],
        epoch: 2,
        retire: Vec::new(),
        secret: 701,
    });
    let claim_1 = Claim(701_u128.to_le_bytes());
    let claim_2 = Claim(701_u128.to_le_bytes());

    let own_pid = rustix::process::getpid();
    let pid = own_pid.as_raw_nonzero().get();
    let pidfd = Arc::new(
        rustix::process::pidfd_open(own_pid, rustix::process::PidfdFlags::empty()).unwrap(),
    );

    let step = |server: &mut Server| {
        let _ = server.serve_queues();
        server.drain_freed_gpus();
        server.send_events();
        server.flush_and_reap();
    };
    let drain_all = |conn: &mut service::Connection| -> Vec<ServerMessage> {
        let mut out = Vec::new();
        while let Some((msg, _)) = conn.try_recv_with::<ServerMessage>().unwrap() {
            out.push(msg);
        }
        out
    };

    // Connect Epoch 1 head (id=2) and worker (id=3), Epoch 2 head (id=4) and worker (id=5),
    // and Transfer Server (id=10).
    let mut admit = |id: u64, role: Role, child: Option<::storage::protocol::Child>| {
        let (srv, cli) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut client = super::connections::admit_unix(srv).unwrap();
        client.version = ::storage::protocol::VERSIONS.newest();
        client.role = Some(role.clone());
        client.child = child;
        client.pid = pid;
        client.pidfd = Some(Arc::clone(&pidfd));
        server.connections.clients.insert(id, client);
        if matches!(role, Role::Head { .. } | Role::Worker { .. }) {
            server.enter_ledger(id, &role, (pid, Arc::clone(&pidfd)));
        }
        service::Connection::new(cli).unwrap()
    };

    let mut head1_conn = admit(
        2,
        Role::Head {
            deployment: "model".into(),
            epoch: 1,
            generation: 1,
            claim: Some(claim_1),
        },
        None,
    );
    let mut worker1_conn = admit(
        3,
        Role::Worker {
            scope: scope.clone(),
            generation: 1,
            claim: claim_1,
            epoch: 1,
        },
        None,
    );
    let _head2_conn = admit(
        4,
        Role::Head {
            deployment: "model".into(),
            epoch: 2,
            generation: 2,
            claim: Some(claim_2),
        },
        None,
    );
    let mut worker2_conn = admit(
        5,
        Role::Worker {
            scope,
            generation: 2,
            claim: claim_2,
            epoch: 2,
        },
        None,
    );
    let mut tx_conn = admit(
        10,
        Role::Transfer,
        Some(::storage::protocol::Child::TransferServer),
    );
    server.transfers.persistent.client = Some(10);

    // Calibrate Transfer Server on GPU.
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            1,
            Request::Measured {
                bandwidths: Bandwidths {
                    links: vec![LinkBandwidth {
                        link: Link {
                            source: LinkEnd::Device { gpu: GPU },
                            destination: LinkEnd::Device { gpu: GPU },
                        },
                        bytes_per_second: 100_000_000_000,
                    }],
                    ..Bandwidths::default()
                },
                contexts: vec![ContextBytes {
                    gpu: GPU,
                    bytes: 400,
                }],
                platform: None,
                granularities: vec![(GPU, 2 << 20)],
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut tx_conn);

    // Epoch 1 reserves 400 / 1000 bytes on GPU.
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(
            1,
            Request::Quota {
                gpu: GPU,
                total: 4000,
                limit: Some(1000),
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 400)],
            },
            Vec::new(),
        );
    step(&mut server);
    assert!(matches!(
        drain_all(&mut worker1_conn).as_slice(),
        [ServerMessage::Response {
            id: 1,
            response: Response::Usage(_)
        }]
    ));

    // Transfer Server retains an unpinned 400-byte TransferContext (total used = 800 / 1000).
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(2, Request::WindowBegin { gpu: GPU }, Vec::new());
    step(&mut server);
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            3,
            Request::WindowEnd {
                gpu: GPU,
                total: 4000,
                tag: StorageTag::TransferContext,
                bytes: 400,
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut tx_conn);

    // Stage 1: Successor Epoch 2 requests 500 bytes (shortfall = 300 > 0).
    // Engine Epoch 1 MUST receive Event::Reclaim(300) while TransferContext MUST NOT receive
    // Event::Reclaim yet.
    server
        .connections
        .clients
        .get_mut(&5)
        .unwrap()
        .push_request(
            1,
            Request::Quota {
                gpu: GPU,
                total: 4000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 500)],
            },
            Vec::new(),
        );
    step(&mut server);

    let head1_msgs = drain_all(&mut head1_conn);
    assert!(
        matches!(
            head1_msgs.as_slice(),
            [ServerMessage::Event(Event::Reclaim { gpu, bytes: 300 })] if *gpu == GPU
        ),
        "Stage 1 must reclaim engine epoch 1 first, got {head1_msgs:?}"
    );
    let tx_stage1 = drain_all(&mut tx_conn);
    assert!(
        tx_stage1
            .iter()
            .all(|msg| !matches!(msg, ServerMessage::Event(Event::Reclaim { .. }))),
        "Stage 1 must NOT tear down TransferContext while engine reclaim targets exist: {tx_stage1:?}"
    );
    assert!(
        drain_all(&mut worker2_conn).is_empty(),
        "successor epoch 2 must remain held waiting on Stage 1"
    );

    // Stage 2: Epoch 1 frees 50 bytes (400 -> 350, remaining shortfall = 250 <= 400 TransferContext)
    // and reports `exhausted = true`. Successor MUST NOT be refused; Transfer Server MUST now
    // receive `Event::Reclaim(250)`.
    server
        .connections
        .clients
        .get_mut(&3)
        .unwrap()
        .push_request(
            2,
            Request::Quota {
                gpu: GPU,
                total: 4000,
                limit: None,
                outside_limit: None,
                reservations: vec![(StorageTag::Private, 350)],
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut worker1_conn);
    let _ = drain_all(&mut head1_conn);
    assert!(
        drain_all(&mut tx_conn)
            .iter()
            .all(|msg| !matches!(msg, ServerMessage::Event(Event::Reclaim { .. }))),
        "partial engine progress before exhaustion must still keep TransferContext intact"
    );

    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .push_request(
            1,
            Request::Reclaimed {
                gpu: GPU,
                exhausted: true,
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut head1_conn);
    let worker2_after_exhaust = drain_all(&mut worker2_conn);
    assert!(
        worker2_after_exhaust.is_empty(),
        "Stage 2 must keep successor held for TransferContext release instead of refusing prematurely: {worker2_after_exhaust:?}"
    );
    let tx_stage2 = drain_all(&mut tx_conn);
    assert!(
        matches!(
            tx_stage2.as_slice(),
            [ServerMessage::Event(Event::Reclaim { gpu, bytes: 250 })] if *gpu == GPU
        ),
        "Stage 2 must immediately request TransferContext release for remaining 250 bytes once engine targets exhaust, got {tx_stage2:?}"
    );

    // Transfer Server releases its context (bytes = 0) -> successor Epoch 2 is immediately granted!
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(4, Request::WindowBegin { gpu: GPU }, Vec::new());
    step(&mut server);
    server
        .connections
        .clients
        .get_mut(&10)
        .unwrap()
        .push_request(
            5,
            Request::WindowEnd {
                gpu: GPU,
                total: 4000,
                tag: StorageTag::TransferContext,
                bytes: 0,
            },
            Vec::new(),
        );
    step(&mut server);
    let _ = drain_all(&mut tx_conn);

    let worker2_msgs = drain_all(&mut worker2_conn);
    assert!(
        matches!(
            worker2_msgs.as_slice(),
            [ServerMessage::Response {
                id: 1,
                response: Response::Usage(_)
            }]
        ),
        "successor epoch 2 must be granted once Stage 2 TransferContext release completes, got {worker2_msgs:?}"
    );
}
