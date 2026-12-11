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
            host_reserve_gib: 0,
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
fn local_copy_delegation_requires_same_pid_v57_and_device_spans() {
    use ::storage::protocol::{LOCAL_COPY_VERSION, Region, Span};

    let dir = tempfile::tempdir().unwrap();
    let (listener, _lock) = bound(&dir.path().join("storage.sock"));
    let mut server = server_on(listener);

    let (s1, _c1) = std::os::unix::net::UnixStream::pair().unwrap();
    let (s2, _c2) = std::os::unix::net::UnixStream::pair().unwrap();
    let mut head1 = super::connections::admit_unix(s1).unwrap();
    let mut head2 = super::connections::admit_unix(s2).unwrap();
    head1.version = LOCAL_COPY_VERSION;
    head2.version = LOCAL_COPY_VERSION;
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

    // Same PID + version >= 57 WITHOUT explicit `SetLocalCopy { enabled: true }` opt-in MUST NOT
    // delegate (regression for `#2024`/`#2102`: plain `Role::Head` clients without an active
    // `Event::LocalCopy` reader loop must route through Transfer Server rather than hanging).
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));

    // Once `dst_head` opts in (`local_copy_enabled = true`), device-to-device spans delegate.
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .local_copy_enabled = true;
    assert!(server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    assert!(!server.can_delegate_local_copy(2, 1, &[]));
    assert!(!server.can_delegate_local_copy(2, 1, &[dev_span.clone(), host_span]));

    // Opting back out (`local_copy_enabled = false`) immediately stops delegation again.
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .local_copy_enabled = false;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    server
        .connections
        .clients
        .get_mut(&2)
        .unwrap()
        .local_copy_enabled = true;

    // Cross-binary / separate process PID => stays on Transfer Server.
    server.connections.clients.get_mut(&1).unwrap().pid = 9999;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    server.connections.clients.get_mut(&1).unwrap().pid = 4242;

    // Older protocol client => stays on Transfer Server.
    server.connections.clients.get_mut(&2).unwrap().version = LOCAL_COPY_VERSION - 1;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    server.connections.clients.get_mut(&2).unwrap().version = LOCAL_COPY_VERSION;

    // Pending local copy completion enforces owning head identity and clears quiescence.
    server.transfers.local_copies.insert(
        77,
        super::transfers::PendingLocalCopy {
            head: 2,
            session: ("model".to_owned(), 2),
            spans: vec![dev_span],
        },
    );
    assert!(server.local_copy_done(1, 77, true, false).is_err());
    assert!(server.transfers.local_copies.contains_key(&77));
    assert!(server.local_copy_done(2, 77, true, false).is_ok());
    assert!(server.transfers.local_copies.is_empty());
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
    head.version = ::storage::protocol::LOCAL_COPY_VERSION;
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
    head_client.version = ::storage::protocol::LOCAL_COPY_VERSION;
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
    holder_client.version = ::storage::protocol::LOCAL_COPY_VERSION;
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
    server.transfers.client = Some(transfer_id);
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
        server.reclaim.is_quiescent(),
        "Restore refused on missing granularity must not enqueue ReclaimQueue waiters"
    );
}
