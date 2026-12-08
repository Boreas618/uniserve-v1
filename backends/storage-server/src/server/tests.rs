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
    let id = server.next_client;
    server.next_client += 1;
    let mut transfer_client = server.admit(server_end).unwrap();
    transfer_client.child = Some(::storage::protocol::Child::TransferServer);
    server.clients.insert(id, transfer_client);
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
    let mut head1 = server.admit(s1).unwrap();
    let mut head2 = server.admit(s2).unwrap();
    head1.version = LOCAL_COPY_VERSION;
    head2.version = LOCAL_COPY_VERSION;
    head1.pid = 4242;
    head2.pid = 4242;
    server.clients.insert(1, head1);
    server.clients.insert(2, head2);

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

    // Same PID + version 57 + device-to-device spans => eligible for in-process delegation.
    assert!(server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    assert!(!server.can_delegate_local_copy(2, 1, &[]));
    assert!(!server.can_delegate_local_copy(2, 1, &[dev_span.clone(), host_span]));

    // Cross-binary / separate process PID => stays on Transfer Server.
    server.clients.get_mut(&1).unwrap().pid = 9999;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    server.clients.get_mut(&1).unwrap().pid = 4242;

    // Older protocol client => stays on Transfer Server.
    server.clients.get_mut(&2).unwrap().version = LOCAL_COPY_VERSION - 1;
    assert!(!server.can_delegate_local_copy(2, 1, std::slice::from_ref(&dev_span)));
    server.clients.get_mut(&2).unwrap().version = LOCAL_COPY_VERSION;

    // Pending local copy completion enforces owning head identity and clears quiescence.
    server.local_copies.insert(
        77,
        super::PendingLocalCopy {
            head: 2,
            session: ("model".to_owned(), 2),
            spans: vec![dev_span],
        },
    );
    assert!(server.local_copy_done(1, 77, true, false).is_err());
    assert!(server.local_copies.contains_key(&77));
    assert!(server.local_copy_done(2, 77, true, false).is_ok());
    assert!(server.local_copies.is_empty());
    assert!(server.local_copy_done(2, 77, true, false).is_err());
}
