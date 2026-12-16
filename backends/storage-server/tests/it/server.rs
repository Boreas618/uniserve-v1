//! A Storage Server serving clients over its socket: publishing and mapping
//! tensors, write access, claims and shoot-down.
//!
//! Each test runs a server on a thread of the test process with a socket of
//! its own, and host storages (memfds), so no GPU is needed. A process shot
//! down is a child this test binary starts as a stand-in worker
//! (`stand_in_writer`), never the test process itself.

use std::io::{Read, Seek, Write};
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ::storage::protocol::{ClientMessage, ErrorKind, Hello, ServerMessage, StorageTag, Welcome};
use ::storage::{
    Claim, Claimant, Client, Error, Key, Location, Mode, Role, Scope, Sharing, StorageRecord,
    TensorRecord,
};
use storage_server::{Children, Control, Program, Server, Switchover};

/// The helper executable a test's server runs its children from, logging warnings and errors
/// alone beside the test's output.
pub(crate) fn helper() -> Program {
    crate::shell();
    let path = Path::new(env!("CARGO_BIN_EXE_storage-server-helper"));
    Program::open(
        path,
        vec!["--log-level".into(), "warn".into(), "storage-server".into()],
    )
    .unwrap()
}

/// The node a test's server serves, by an address of this host, at which the test's other
/// servers reach its Transfer Engine.
pub(crate) const NODE: &str = "127.0.0.1";

/// The Transfer Server a test's server runs from the helper, with the options of the server's
/// `settings` and `calibration`, which states the GPUs it copies on.
pub(crate) fn transfer_child(
    settings: &::storage::ServerSettings,
    calibration: storage_server::transfer::Calibration,
) -> Children {
    transfer_child_of(NODE, settings, calibration)
}

/// [`transfer_child`] of a server that serves the node `node`: an address of this host at
/// which other hosts reach its Transfer Engine.
pub(crate) fn transfer_child_of(
    node: &str,
    settings: &::storage::ServerSettings,
    calibration: storage_server::transfer::Calibration,
) -> Children {
    Children {
        program: helper(),
        node: node.to_owned(),
        connector: None,
        transfer: storage_server::transfer::Options::of(settings, node, calibration),
    }
}

/// A server on its own socket, stopped when dropped.
pub(crate) struct Running {
    pub(crate) socket: PathBuf,
    /// The loopback address other hosts' heads connect to.
    pub(crate) tcp: String,
    control: Arc<Control>,
    thread: Option<std::thread::JoinHandle<bool>>,
    _directory: tempfile::TempDir,
}

impl Running {
    pub(crate) fn start() -> Self {
        Self::with_children(None)
    }

    /// A server that runs `children`.
    pub(crate) fn with_children(children: Option<Children>) -> Self {
        Self::serving(0, |_| {}, children)
    }

    /// A server that serves with `settings`, runs `children` and accepts other hosts on every
    /// address of this host, serving the node `node`: an address of this host that they reach,
    /// which it states as its endpoint ([`Running::tcp`]).
    pub(crate) fn reachable(
        settings: ::storage::Settings,
        children: Option<Children>,
        node: &str,
    ) -> Self {
        Self::listening(settings, |_| {}, children, ("0.0.0.0:0", node))
    }

    /// A server that `configure` sets up before it serves, with no children.
    pub(crate) fn configured(configure: impl FnOnce(&mut Server) + Send + 'static) -> Self {
        Self::serving(0, configure, None)
    }

    /// A server that `configure` sets up before it serves, running `children`.
    pub(crate) fn configured_with(
        configure: impl FnOnce(&mut Server) + Send + 'static,
        children: Option<Children>,
    ) -> Self {
        Self::serving(0, configure, children)
    }

    /// A server that leaves `host_reserve_gib` GiB of the host's available
    /// storage to other processes.
    pub(crate) fn reserving(host_reserve_gib: u64) -> Self {
        Self::serving(host_reserve_gib, |_| {}, None)
    }

    /// A server that serves with `settings`, with no children.
    pub(crate) fn with_settings(settings: ::storage::Settings) -> Self {
        Self::serving_with(settings, |_| {}, None)
    }

    /// A server that serves with `settings` and runs `children`.
    pub(crate) fn with_settings_and_children(
        settings: ::storage::Settings,
        children: Option<Children>,
    ) -> Self {
        Self::serving_with(settings, |_| {}, children)
    }

    fn serving(
        host_reserve_gib: u64,
        configure: impl FnOnce(&mut Server) + Send + 'static,
        children: Option<Children>,
    ) -> Self {
        let settings = ::storage::Settings {
            server: ::storage::ServerSettings {
                host_reserve_gib: Some(host_reserve_gib),
                ..::storage::ServerSettings::default()
            },
            connector: None,
        };
        Self::serving_with(settings, configure, children)
    }

    fn serving_with(
        settings: ::storage::Settings,
        configure: impl FnOnce(&mut Server) + Send + 'static,
        children: Option<Children>,
    ) -> Self {
        Self::listening(settings, configure, children, ("127.0.0.1:0", NODE))
    }

    /// A server that accepts other hosts on `bind` (the loopback address, or every address of
    /// this host) and serves the node `node`, the address of this host other hosts reach it at,
    /// which it states as its endpoint with the port it bound.
    fn listening(
        mut settings: ::storage::Settings,
        configure: impl FnOnce(&mut Server) + Send + 'static,
        children: Option<Children>,
        (bind, node): (&str, &str),
    ) -> Self {
        settings
            .server
            .server_trace
            .get_or_insert_with(trace_directory);
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("storage.sock");
        let (listener, starting) = service::host::bind::<::storage::Settings>(&socket)
            .unwrap()
            .owned(&socket)
            .unwrap();
        let tcp = std::net::TcpListener::bind(bind).unwrap();
        let bound = tcp.local_addr().unwrap();
        // An IPv6 address takes brackets before its port.
        let address = match node.parse::<std::net::IpAddr>() {
            Ok(std::net::IpAddr::V6(_)) => format!("[{node}]:{}", bound.port()),
            _ => format!("{node}:{}", bound.port()),
        };
        let mut server = Server::new(listener, node.to_owned(), settings, children).unwrap();
        configure(&mut server);
        server.listen_tcp(tcp).unwrap();
        let record = server.prepare_readiness(&socket, Some(address.parse().unwrap()));
        let lock = starting.finish(&record).unwrap();
        Self::on_thread(directory, socket, address, move || (server, lock))
    }
    /// Runs the server `make` makes, with its socket's lock, on a thread of its own until
    /// dropped, or until it hands itself over ([`Running::hand_over`]).
    fn on_thread(
        directory: tempfile::TempDir,
        socket: PathBuf,
        tcp: String,
        make: impl FnOnce() -> (Server, service::host::SocketLock) + Send + 'static,
    ) -> Self {
        let control = Arc::new(Control::new().unwrap());
        let thread = Self::serve(Arc::clone(&control), make);
        Self {
            socket,
            tcp,
            control,
            thread: Some(thread),
            _directory: directory,
        }
    }

    /// Runs the server `make` makes on a thread of its own under `control`: whether it handed
    /// itself over when it ended. A server that handed itself over leaves the socket to its
    /// successor.
    fn serve(
        control: Arc<Control>,
        make: impl FnOnce() -> (Server, service::host::SocketLock) + Send + 'static,
    ) -> std::thread::JoinHandle<bool> {
        std::thread::spawn(move || {
            let (mut server, lock) = make();
            let switched = server.run(&control, &lock).unwrap();
            if switched {
                drop(lock.disarm());
            }
            switched
        })
    }

    /// Hands the server over to a successor as the state-holding process does to the process
    /// that serves after it, the successor standing for that process on a new thread of this
    /// process: the server serves on while its state is copied, and the successor serves the
    /// same connections and supervises the same children from the boundary on, running them
    /// from `program` once one ends.
    pub(crate) fn hand_over(&mut self, program: Option<Program>) {
        let (ours, theirs) = std::os::unix::net::UnixStream::pair().unwrap();
        let successor =
            std::thread::spawn(move || Server::succeed(theirs, NODE.to_owned(), program));
        let (outcome, told) = std::sync::mpsc::channel();
        self.control.switch_to(Switchover {
            channel: ours,
            settings: None,
            outcome,
        });
        assert_eq!(told.recv().unwrap(), Ok(()));
        let handed = self.thread.take().unwrap().join().unwrap();
        assert!(handed, "the server stopped instead of handing itself over");
        let storage_server::Succession { server, lock, .. } = successor.join().unwrap().unwrap();
        self.control = Arc::new(Control::new().unwrap());
        self.thread = Some(Self::serve(Arc::clone(&self.control), move || {
            (server, lock)
        }));
    }
}

/// Where the test that runs on this thread has its servers record their traces (`server_trace`),
/// which `tools/verification/device-storage/scripts/tests.sh` checks against the device storage
/// model: a directory of the tests' target directory named after the test, emptied when the test
/// starts its first server.
pub(crate) fn trace_directory() -> PathBuf {
    let test = std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .replace("::", ".");
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("storage-traces")
        .join(test);
    static STARTED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());
    let mut started = STARTED.lock().unwrap();
    if !started.contains(&directory) {
        let _ = std::fs::remove_dir_all(&directory);
        started.push(directory.clone());
    }
    directory
}

impl Drop for Running {
    fn drop(&mut self) {
        self.control.stop();
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

pub(crate) fn scope(group: &str, rank: u32) -> Scope {
    Scope {
        deployment: "model".into(),
        group: group.into(),
        rank,
    }
}

pub(crate) fn key(byte: u8) -> Key {
    Key([byte; 32])
}

pub(crate) fn head(socket: &Path) -> Client {
    Client::connect(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap()
}

/// The peer secret of the tests' deployment, which every server of a test that serves another
/// host is stated, and every connection between two of them proves.
pub(crate) const PEER_SECRET: ::storage::protocol::PeerSecret =
    ::storage::protocol::PeerSecret([0x5a; 32]);

/// A head of the deployment that states the deployment's peer secret ([`PEER_SECRET`]) over
/// each claim it makes, as every host's daemon does: the server admits the deployment's other
/// hosts from then on, and its own connections to them prove the secret. Every other request is
/// its client's.
pub(crate) struct PeerHead(Client);

impl PeerHead {
    /// [`Client::claim`], then the deployment's peer secret stated over the claim.
    pub(crate) fn claim(
        &mut self,
        claimant: Claimant,
        epoch: u64,
        scopes: Vec<Scope>,
        retire: Vec<u64>,
    ) -> ::storage::Result<Claim> {
        let claim = self.0.claim(claimant, epoch, scopes, retire)?;
        self.0.admit_peers(PEER_SECRET)?;
        Ok(claim)
    }
}

impl std::ops::Deref for PeerHead {
    type Target = Client;

    fn deref(&self) -> &Client {
        &self.0
    }
}

impl std::ops::DerefMut for PeerHead {
    fn deref_mut(&mut self) -> &mut Client {
        &mut self.0
    }
}

/// A worker's put of tensors that each take the rest of their storage from their offset: what
/// a transfer case copies from or into reaches the bytes a span names, since a copy reaches its
/// tensor's own bytes alone ([`tensor`] states four of them). Puts as [`publish`] does, and
/// returns the storages the server created.
pub(crate) trait PutWhole {
    fn put_whole(
        &mut self,
        tensors: Vec<TensorRecord>,
        storages: &[(StorageRecord, std::os::fd::BorrowedFd<'_>)],
    ) -> Result<Vec<std::fs::File>, Error>;
}

impl PutWhole for Client {
    fn put_whole(
        &mut self,
        tensors: Vec<TensorRecord>,
        storages: &[(StorageRecord, std::os::fd::BorrowedFd<'_>)],
    ) -> Result<Vec<std::fs::File>, Error> {
        publish_whole(self, tensors, storages)
    }
}

/// [`publish`] of tensors that each take the rest of their storage from their offset.
pub(crate) fn publish_whole(
    client: &mut Client,
    tensors: Vec<TensorRecord>,
    storages: &[(StorageRecord, std::os::fd::BorrowedFd<'_>)],
) -> Result<Vec<std::fs::File>, Error> {
    let tensors = wholes(tensors, |storage| storages[storage].0.bytes);
    publish(client, tensors, storages)
}

/// Each of `tensors` as a byte tensor through the end of its storage, of `bytes(storage)`.
pub(crate) fn wholes(
    tensors: Vec<TensorRecord>,
    bytes: impl Fn(usize) -> u64,
) -> Vec<TensorRecord> {
    tensors
        .into_iter()
        .map(|tensor| {
            let length = bytes(tensor.storage as usize) - tensor.offset;
            whole(tensor, length)
        })
        .collect()
}

/// `tensor` as a byte tensor `bytes` long from its offset.
pub(crate) fn whole(tensor: TensorRecord, bytes: u64) -> TensorRecord {
    TensorRecord {
        bytes,
        dtype: "uint8".into(),
        shape: vec![bytes],
        strides: vec![1],
        ..tensor
    }
}

/// A head of the server at `socket` whose claims state the deployment's peer secret.
pub(crate) fn peer_head(socket: &Path) -> PeerHead {
    PeerHead(head(socket))
}

/// A head that claims every epoch of `epochs` of the deployment, as a daemon of engines that
/// name no scope does: its connection, which the test holds as the claim's holder, and the
/// claim's token, under which those engines open their sessions ([`engine_head`]).
pub(crate) fn claimed(socket: &Path, epochs: &[u64]) -> (Client, Claim) {
    let mut daemon = head(socket);
    let mut claim = None;
    for &epoch in epochs {
        claim = Some(
            daemon
                .claim(Claimant::Head, epoch, Vec::new(), Vec::new())
                .unwrap(),
        );
    }
    (daemon, claim.expect("a claim of at least one epoch"))
}

pub(crate) fn worker(socket: &Path, scope: Scope, generation: u64, claim: Claim) -> Client {
    Client::connect(
        socket,
        Role::Worker {
            scope,
            generation,
            claim,
            epoch: 0,
        },
    )
    .unwrap()
}

/// A memfd holding `bytes`.
pub(crate) fn memfd(bytes: &[u8]) -> std::fs::File {
    // SAFETY: memfd_create with a static name.
    let fd = unsafe { libc::memfd_create(c"storage-test".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    // SAFETY: a new descriptor this test owns.
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    file.write_all(bytes).unwrap();
    file
}

/// The bytes a received storage descriptor holds.
pub(crate) fn contents(descriptor: OwnedFd) -> Vec<u8> {
    let mut file = std::fs::File::from(descriptor);
    file.rewind().unwrap();
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    bytes
}

/// A tensor of four bytes at `offset` of storage `storage` of a put.
pub(crate) fn tensor(
    key: Key,
    name: &str,
    storage: u32,
    offset: u64,
    access: Sharing,
) -> TensorRecord {
    TensorRecord {
        key,
        name: name.into(),
        storage,
        offset,
        bytes: 4,
        dtype: "uint8".into(),
        shape: vec![4],
        strides: vec![1],
        access,
    }
}

/// The children of a test's server of no GPU: its Transfer Server is the stand-in of the tests'
/// helper, which creates the device storage the server asks for as host memory, in whole
/// multiples of 10 bytes, and copies nothing.
pub(crate) fn stand_in_transfer() -> Children {
    let settings = ::storage::ServerSettings::default();
    Children {
        program: stand_in_program(),
        node: NODE.to_owned(),
        connector: None,
        transfer: storage_server::transfer::Options::of(
            &settings,
            NODE,
            crate::transfer::calibration(crate::transfer::Paths::HOST),
        ),
    }
}

/// The helper executable as the program a test's server runs the stand-in Transfer Server of
/// the tests' helper from ([`stand_in_transfer`]), reporting its exact `GRANULARITY` (10 B) in
/// `Request::Measured.granularities` for the default test [`GPU`].
pub(crate) fn stand_in_program() -> Program {
    stand_in_program_gpus(&[GPU])
}

/// [`stand_in_program`] reporting `GRANULARITY` (10 B) in `Request::Measured.granularities` for
/// each GPU UUID in `gpus`.
fn stand_in_program_gpus(gpus: &[[u8; 16]]) -> Program {
    crate::shell();
    let path = Path::new(env!("CARGO_BIN_EXE_storage-server-helper"));
    let mut args = vec![
        "--log-level".into(),
        "warn".into(),
        "stand-in-transfer".into(),
    ];
    for gpu in gpus {
        args.push("--gpu".into());
        args.push(gpu.iter().map(|b| format!("{b:02x}")).collect::<String>());
    }
    Program::open(path, args).unwrap()
}

/// The calibration of the stand-in Transfer Server ([`stand_in_transfer`]) as a written record,
/// which a test's server names in its settings (`transfer_calibration`) as a server does: the
/// next image after an exec reads it instead of recording the host with the stand-in, which
/// measures nothing. One record for the whole test binary, written once.
pub(crate) fn stand_in_record() -> PathBuf {
    static RECORD: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    RECORD
        .get_or_init(|| {
            let path =
                Path::new(env!("CARGO_TARGET_TMPDIR")).join("stand-in-transfer-calibration.json");
            let record = crate::transfer::calibration(crate::transfer::Paths::HOST);

            // Written beside the record and renamed over it, so that another test binary
            // reading it meanwhile never reads part of it.
            let mut partial = path.as_os_str().to_owned();
            partial.push(format!(".{}", std::process::id()));
            std::fs::write(&partial, serde_json::to_vec(&record).unwrap()).unwrap();
            std::fs::rename(&partial, &path).unwrap();
            path
        })
        .clone()
}

/// A server whose Transfer Server is the stand-in of the tests' helper ([`stand_in_transfer`]),
/// its calibration named in the server's settings ([`stand_in_record`]), connected.
pub(crate) fn with_stand_in() -> Running {
    with_stand_in_configured(|_| {})
}

/// [`with_stand_in`], with the stand-in Transfer Server reporting its exact `GRANULARITY` (10 B)
/// in `Request::Measured.granularities` for each GPU UUID in `gpus`.
pub(crate) fn with_stand_in_gpus(gpus: &[[u8; 16]]) -> Running {
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: Some(0),
            transfer_calibration: Some(stand_in_record()),
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    let program = stand_in_program_gpus(gpus);
    let transfer_settings = ::storage::ServerSettings::default();
    let children = Children {
        program,
        node: NODE.to_owned(),
        connector: None,
        transfer: storage_server::transfer::Options::of(
            &transfer_settings,
            NODE,
            crate::transfer::calibration(crate::transfer::Paths::HOST),
        ),
    };
    let server = Running::serving_with(settings, |_| {}, Some(children));
    crate::transfer::transfer_pid(&server.socket, None);
    server
}

/// Listener handing off each spawned `Role::Transfer` child socket to a test driver.
pub(crate) struct TransferHandoff {
    listener: std::os::unix::net::UnixListener,
    _dir: tempfile::TempDir,
}

impl TransferHandoff {
    /// Accepts the next spawned helper child's `Role::Transfer` channel fd and completes its
    /// `Role::Transfer` hello.
    pub(crate) fn accept(&self) -> (Client, service::Connection) {
        struct Ack;
        impl service::Message for Ack {
            fn encode(&self) -> std::io::Result<Vec<u8>> {
                Ok(Vec::new())
            }
            fn decode(_payload: &[u8]) -> std::io::Result<Self> {
                Ok(Self)
            }
        }
        let (stream, _) = self.listener.accept().unwrap();
        let mut peer = service::Connection::new(stream).unwrap();
        let (_, fds) = peer.recv_next_with::<Ack>().unwrap();
        let fd = fds
            .into_iter()
            .next()
            .expect("helper did not hand off Role::Transfer channel fd");
        let channel = service::Connection::new(std::os::unix::net::UnixStream::from(fd)).unwrap();
        let transfer = Client::on_connection(channel, Role::Transfer).unwrap();
        (transfer, peer)
    }
}

/// Starts a Storage Server whose `Role::Transfer` child channel is handed directly to the caller
/// (restarting after `child_restart_s` seconds on disconnect so tests can also drive reconnects).
pub(crate) fn with_transfer_handoff(
    child_restart_s: u64,
) -> (Running, TransferHandoff, Client, service::Connection) {
    use std::os::unix::net::UnixListener;

    let handoff_dir = tempfile::tempdir().unwrap();
    let handoff_path = handoff_dir.path().join("transfer-handoff.sock");
    let listener = UnixListener::bind(&handoff_path).unwrap();

    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: Some(0),
            child_restart_s,
            transfer_calibration: Some(stand_in_record()),
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    crate::shell();
    let program = Program::open(
        Path::new(env!("CARGO_BIN_EXE_storage-server-helper")),
        vec![
            "--log-level".into(),
            "warn".into(),
            "stand-in-transfer".into(),
            "--handoff".into(),
            handoff_path.to_string_lossy().into_owned(),
        ],
    )
    .unwrap();
    let transfer_settings = ::storage::ServerSettings::default();
    let children = Children {
        program,
        node: NODE.to_owned(),
        connector: None,
        transfer: storage_server::transfer::Options::of(
            &transfer_settings,
            NODE,
            crate::transfer::calibration(crate::transfer::Paths::HOST),
        ),
    };
    let server = Running::serving_with(settings, |_| {}, Some(children));
    let handoff = TransferHandoff {
        listener,
        _dir: handoff_dir,
    };
    let (transfer, peer) = handoff.accept();
    (server, handoff, transfer, peer)
}

/// Starts a Storage Server whose `Role::Transfer` child channel is handed directly to the caller
/// so a test can drive multiplexed Transfer Server requests and mid-copy windows deterministically.
pub(crate) fn with_transfer_client() -> (Running, Client, service::Connection, TransferHandoff) {
    let (server, handoff, transfer, peer) = with_transfer_handoff(5);
    (server, transfer, peer, handoff)
}

/// [`with_stand_in`], configured by `configure` before it serves.
pub(crate) fn with_stand_in_configured(
    configure: impl FnOnce(&mut Server) + Send + 'static,
) -> Running {
    let settings = ::storage::Settings {
        server: ::storage::ServerSettings {
            host_reserve_gib: Some(0),
            transfer_calibration: Some(stand_in_record()),
            ..::storage::ServerSettings::default()
        },
        connector: None,
    };
    let server = Running::serving_with(settings, configure, Some(stand_in_transfer()));
    crate::transfer::transfer_pid(&server.socket, None);
    server
}

/// Has `client` put `tensors` in storages the server creates for it, one for each of
/// `storages`: at the location its record states, of at least its bytes, for its segment, and
/// holding the bytes the descriptor beside it holds. Each tensor's storage indexes `storages`.
/// Returns the storages the server created, in order, which the test reads what the server's
/// copies wrote through.
pub(crate) fn publish(
    client: &mut Client,
    tensors: Vec<TensorRecord>,
    storages: &[(StorageRecord, std::os::fd::BorrowedFd<'_>)],
) -> Result<Vec<std::fs::File>, Error> {
    let mut numbers = Vec::with_capacity(storages.len());
    let mut created = Vec::with_capacity(storages.len());
    for (record, source) in storages {
        let (number, _, descriptor) =
            client.allocate(record.location, record.bytes, record.segment)?;
        let mut bytes = vec![0_u8; usize::try_from(record.bytes).unwrap()];
        let read = rustix::io::pread(source, &mut bytes, 0).unwrap();
        bytes.truncate(read);
        rustix::io::pwrite(&descriptor, &bytes, 0).unwrap();
        numbers.push(number);
        created.push(std::fs::File::from(descriptor));
    }
    client.put(numbers, tensors)?;
    Ok(created)
}

pub(crate) fn host(bytes: u64) -> StorageRecord {
    StorageRecord {
        location: Location::Host { numa_node: None },
        bytes,
        segment: None,
        fabric: None,
    }
}

pub(crate) fn server_error(result: Result<impl std::fmt::Debug, Error>) -> ErrorKind {
    match result {
        Err(Error::Server { kind, .. }) => kind,
        other => panic!("expected a server error, got {other:?}"),
    }
}

#[test]
fn a_published_read_only_tensor_is_shared_with_other_workers_and_retained_by_scope() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(
            Claimant::Head,
            0,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();

    // Two tensors packed in one storage, published by rank 0.
    let mut first = worker(&server.socket, scope("text", 0), 1, claim);
    let storage = memfd(b"abcdefgh");
    let storage = publish(
        &mut first,
        vec![
            tensor(key(1), "a", 0, 0, Sharing::Shared),
            tensor(key(2), "b", 0, 4, Sharing::Shared),
        ],
        &[(host(8), storage.as_fd())],
    )
    .unwrap()
    .remove(0);
    drop(storage);

    // Rank 1 maps the same bytes; one storage travels for both tensors.
    let mut second = worker(&server.socket, scope("text", 1), 1, claim);
    let (got, descriptors) = second
        .get(vec![key(1), key(2), key(3)], Mode::Read, Vec::new())
        .unwrap();
    assert_eq!(got.missing, vec![key(3)]);
    assert_eq!(got.storages.len(), 1);
    assert_eq!(
        got.tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor.offset))
            .collect::<Vec<_>>(),
        vec![("a", 0), ("b", 4)]
    );
    let descriptor = descriptors.into_iter().next().unwrap();
    assert_eq!(contents(descriptor), b"abcdefgh");

    // The tensors live while some scope retains them.
    assert_eq!(first.retain(Vec::new(), Vec::new()).unwrap(), 0);
    assert_eq!(second.retain(vec![key(2)], Vec::new()).unwrap(), 1);
    let listed: Vec<String> = head
        .list()
        .unwrap()
        .tensors
        .into_iter()
        .map(|tensor| tensor.name)
        .collect();
    assert_eq!(listed, vec!["b".to_owned()]);
}

#[test]
fn putting_a_retained_read_only_key_again_keeps_the_retained_bytes_for_both_scopes() {
    let server = Running::start();
    let claim = head(&server.socket)
        .claim(
            Claimant::Head,
            0,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    let mut first = worker(&server.socket, scope("text", 0), 1, claim);
    let storage = memfd(b"abcd");
    let storage = publish(
        &mut first,
        vec![tensor(key(4), "weight", 0, 0, Sharing::Shared)],
        &[(host(4), storage.as_fd())],
    )
    .unwrap()
    .remove(0);

    // A key names its content: a second publisher of the same key adds its
    // scope, and the server keeps the bytes it retains.
    let mut second = worker(&server.socket, scope("text", 1), 1, claim);
    let copy = memfd(b"abcd");
    let copy = publish(
        &mut second,
        vec![tensor(key(4), "weight", 0, 0, Sharing::Shared)],
        &[(host(4), copy.as_fd())],
    )
    .unwrap()
    .remove(0);
    let listing = second.list().unwrap();
    assert_eq!(listing.tensors.len(), 1);
    assert_eq!(
        listing.tensors[0].scopes,
        vec![scope("text", 0), scope("text", 1)]
    );
    assert_eq!(
        listing
            .host_bytes
            .iter()
            .map(|entry| entry.bytes)
            .sum::<u64>(),
        8
    );

    // Exclusive tensors are created once.
    publish(
        &mut second,
        vec![tensor(key(5), "planes", 0, 0, Sharing::Private)],
        &[(host(4), copy.as_fd())],
    )
    .unwrap();
    assert_eq!(
        server_error(publish(
            &mut first,
            vec![tensor(key(5), "planes", 0, 0, Sharing::Private)],
            &[(host(4), storage.as_fd())],
        )),
        ErrorKind::Invalid
    );
}

#[test]
fn write_access_to_an_exclusive_tensor_passes_on_by_release() {
    let server = Running::start();
    let claim = head(&server.socket)
        .claim(Claimant::Head, 0, vec![scope("flow", 0)], Vec::new())
        .unwrap();
    let mut writer = worker(&server.socket, scope("flow", 0), 1, claim);
    let storage = memfd(&[0; 4]);
    publish(
        &mut writer,
        vec![tensor(key(9), "planes", 0, 0, Sharing::Private)],
        &[(host(4), storage.as_fd())],
    )
    .unwrap();

    // Exclusive tensors are not mapped for reading, and a second current
    // worker of the same launch does not take a live writer's access.
    let mut other = worker(&server.socket, scope("flow", 0), 1, claim);
    assert_eq!(
        server_error(other.get(vec![key(9)], Mode::Read, Vec::new())),
        ErrorKind::Invalid
    );
    assert_eq!(
        server_error(other.get(vec![key(9)], Mode::Write, Vec::new())),
        ErrorKind::Held
    );

    writer.release(vec![key(9)]).unwrap();
    let (got, _) = other.get(vec![key(9)], Mode::Write, Vec::new()).unwrap();
    assert_eq!(got.tensors.len(), 1);
    let pid = std::process::id() as i32;
    let listing = other.list().unwrap();
    assert_eq!(listing.tensors[0].writer, Some(pid));
}

#[test]
fn a_new_head_is_refused_while_the_previous_one_is_connected_and_drops_unlisted_scopes() {
    // The new claim shoots down every worker still connected, which the
    // workers below, of this process, must not be: each closes, acknowledged, first.
    let server = Running::start();
    let mut first = head(&server.socket);
    let claim = first
        .claim(
            Claimant::Head,
            0,
            vec![scope("text", 0), scope("old", 0)],
            Vec::new(),
        )
        .unwrap();
    for group in ["text", "old"] {
        let mut client = worker(&server.socket, scope(group, 0), 1, claim);
        let storage = memfd(&[1; 4]);
        let key = key(group.len() as u8);
        publish(
            &mut client,
            vec![tensor(key, group, 0, 0, Sharing::Shared)],
            &[(host(4), storage.as_fd())],
        )
        .unwrap();
        client.close().unwrap();
    }

    let mut second = head(&server.socket);
    assert_eq!(
        server_error(second.claim(Claimant::Head, 0, Vec::new(), Vec::new())),
        ErrorKind::Claimed
    );
    first.close().unwrap();
    let claim = second
        .claim(Claimant::Head, 0, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let names: Vec<String> = second
        .list()
        .unwrap()
        .tensors
        .into_iter()
        .map(|tensor| tensor.name)
        .collect();
    assert_eq!(names, vec!["text".to_owned()]);

    // A worker of the previous head publishes nothing.
    let stale = Claim([0; 16]);
    assert_ne!(stale, claim);
    let mut client = worker(&server.socket, scope("text", 0), 1, stale);
    let storage = memfd(&[2; 4]);
    let result = publish(
        &mut client,
        vec![tensor(key(7), "late", 0, 0, Sharing::Shared)],
        &[(host(4), storage.as_fd())],
    );
    assert_eq!(server_error(result), ErrorKind::Invalid);
}

/// Hexadecimal of `bytes`, as the helper's arguments state them.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Starts the helper's `role` with `arguments`, its standard input a pipe the test holds, and
/// returns once it said it is ready: one byte on its standard output.
pub(crate) fn start_client(
    role: &str,
    arguments: &[String],
    configure: impl FnOnce(&mut std::process::Command),
) -> std::process::Child {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_storage-server-helper"));
    command
        .arg(role)
        .args(arguments)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped());
    configure(&mut command);
    let mut child = command.spawn().unwrap();
    let mut ready = [0_u8; 1];
    child
        .stdout
        .take()
        .unwrap()
        .read_exact(&mut ready)
        .expect("the helper ended before it was ready");
    child
}

#[test]
fn a_relaunched_worker_takes_write_access_by_shooting_down_its_predecessor() {
    let server = Running::start();
    let claim = head(&server.socket)
        .claim(Claimant::Head, 0, vec![scope("flow", 0)], Vec::new())
        .unwrap();
    // A worker of the scope holds write access to an exclusive tensor; a worker leads its own
    // process group, which a shoot-down kills.
    let arguments = [
        "--socket".to_owned(),
        server.socket.display().to_string(),
        "--group".to_owned(),
        "flow".to_owned(),
        "--rank".to_owned(),
        "0".to_owned(),
        "--claim".to_owned(),
        hex(&claim.0),
        "--key".to_owned(),
        hex(&key(5).0),
        "--bytes".to_owned(),
        "4".to_owned(),
        "--fill".to_owned(),
        "3".to_owned(),
    ];
    let mut child = start_client("writer", &arguments, |command| {
        command.process_group(0);
    });
    // The next launch of the same scope takes the tensor: the server kills
    // the child, waits for it to exit and passes write access on.
    let mut relaunched = worker(&server.socket, scope("flow", 0), 2, claim);
    let (got, descriptors) = relaunched
        .get(vec![key(5)], Mode::Write, Vec::new())
        .unwrap();
    assert_eq!(got.tensors.len(), 1);
    // Write access passed on only once the fence completed: the previous writer had exited
    // when the response arrived.
    let status = child
        .try_wait()
        .unwrap()
        .expect("the previous writer was out before write access passed on");
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(libc::SIGKILL)
    );
    let descriptor = descriptors.into_iter().next().unwrap();
    assert_eq!(contents(descriptor), [3; 4]);
}

/// A worker of `scope` in `epoch`.
pub(crate) fn epoch_worker(socket: &Path, scope: Scope, epoch: u64, claim: Claim) -> Client {
    Client::connect(
        socket,
        Role::Worker {
            scope,
            generation: 1,
            claim,
            epoch,
        },
    )
    .unwrap()
}

/// The names of the tensors the server retains, sorted.
fn retained_names(client: &mut Client) -> Vec<String> {
    let mut names: Vec<String> = client
        .list()
        .unwrap()
        .tensors
        .into_iter()
        .map(|tensor| tensor.name)
        .collect();
    names.sort();
    names
}

/// The engines of one epoch on a host each claim, through the node's daemon,
/// the scopes they place, each as its own claimant (the independent replicas
/// of the epoch's configuration, and a process that replaces one of them):
/// one engine's claim leaves the storage another engine of the epoch retains
/// under its own scope, and a claim that retires the epoch ends it.
#[test]
fn an_engine_s_claim_keeps_another_engine_of_its_epoch_retained() {
    let server = Running::start();
    let mut claim = ::storage::ClaimClient::connect(&server.socket, "model").unwrap();
    let mut observer = head(&server.socket);
    let token = claim
        .claim(
            Claimant::Engine(1),
            1,
            vec![scope("model-0", 0)],
            Vec::new(),
        )
        .unwrap();

    // The first replica's worker publishes its exclusive planes.
    let mut first = epoch_worker(&server.socket, scope("model-0", 0), 1, token);
    let planes = memfd(&[1; 4]);
    publish(
        &mut first,
        vec![tensor(key(1), "planes", 0, 0, Sharing::Private)],
        &[(host(4), planes.as_fd())],
    )
    .unwrap();
    assert_eq!(retained_names(&mut observer), vec!["planes"]);

    // The second replica of the same epoch claims its own scope, and the
    // first replica's relaunch, another engine, claims the first one's again.
    let second = claim
        .claim(
            Claimant::Engine(2),
            1,
            vec![scope("model-1", 0)],
            Vec::new(),
        )
        .unwrap();
    assert_eq!(second, token);
    assert_eq!(retained_names(&mut observer), vec!["planes"]);
    let relaunch = claim
        .claim(
            Claimant::Engine(3),
            1,
            vec![scope("model-0", 0)],
            Vec::new(),
        )
        .unwrap();
    assert_eq!(relaunch, token);
    assert_eq!(retained_names(&mut observer), vec!["planes"]);

    // The next epoch's claim that retires epoch 1 ends its storage.
    claim
        .claim(Claimant::Head, 2, vec![scope("model-0", 0)], vec![1])
        .unwrap();
    assert!(retained_names(&mut observer).is_empty());
}

/// The server keeps an epoch's storage of a scope while any claimant of the
/// epoch names it: another claimant's claim that does not name the scope
/// ends nothing, and the storage ends once its own claimant claims again
/// without it.
#[test]
fn a_claimant_s_claim_never_ends_another_claimant_s_retention() {
    let server = Running::start();
    let mut daemon = head(&server.socket);
    let token = daemon
        .claim(
            Claimant::Engine(1),
            1,
            vec![scope("model-0", 0)],
            Vec::new(),
        )
        .unwrap();
    let mut first = epoch_worker(&server.socket, scope("model-0", 0), 1, token);
    let planes = memfd(&[1; 4]);
    publish(
        &mut first,
        vec![tensor(key(1), "planes", 0, 0, Sharing::Private)],
        &[(host(4), planes.as_fd())],
    )
    .unwrap();

    // Another claimant of the epoch names other scopes alone, and the head on
    // the epoch's behalf names none: the first claimant's storage stays.
    daemon
        .claim(
            Claimant::Engine(2),
            1,
            vec![scope("model-1", 0)],
            Vec::new(),
        )
        .unwrap();
    daemon
        .claim(Claimant::Head, 1, Vec::new(), Vec::new())
        .unwrap();
    assert_eq!(retained_names(&mut daemon), vec!["planes"]);

    // Its own claimant claims again without the scope: the storage ends.
    daemon
        .claim(Claimant::Engine(1), 1, Vec::new(), Vec::new())
        .unwrap();
    assert!(retained_names(&mut daemon).is_empty());
}

/// An epoch that serves on after an update moved one of its replicas ends that replica's storage
/// alone: `Unclaim` ends the epoch's retention of the moved scope whichever claimant named it,
/// and the other replica's storage, and a later claim of the same claimant, keep the epoch's
/// other scope.
#[test]
fn an_unclaim_ends_an_epochs_scope_and_keeps_its_others() {
    let server = Running::start();
    let mut claim = ::storage::ClaimClient::connect(&server.socket, "model").unwrap();
    let mut observer = head(&server.socket);
    let token = claim
        .claim(
            Claimant::Engine(1),
            1,
            vec![scope("model-0", 0)],
            Vec::new(),
        )
        .unwrap();
    claim
        .claim(
            Claimant::Engine(2),
            1,
            vec![scope("model-1", 0)],
            Vec::new(),
        )
        .unwrap();
    for (index, name, group) in [(1, "moved", "model-0"), (2, "staying", "model-1")] {
        let mut worker = epoch_worker(&server.socket, scope(group, 0), 1, token);
        let planes = memfd(&[1; 4]);
        publish(
            &mut worker,
            vec![tensor(key(index), name, 0, 0, Sharing::Private)],
            &[(host(4), planes.as_fd())],
        )
        .unwrap();
    }
    assert_eq!(retained_names(&mut observer), vec!["moved", "staying"]);

    assert_eq!(claim.unclaim(1, vec![scope("model-0", 0)]).unwrap(), 1);
    assert_eq!(retained_names(&mut observer), vec!["staying"]);
    claim
        .claim(
            Claimant::Engine(2),
            1,
            vec![scope("model-1", 0)],
            Vec::new(),
        )
        .unwrap();
    assert_eq!(retained_names(&mut observer), vec!["staying"]);
}

/// Two epochs of one deployment share a scope without touching each other's
/// storage: the head keeps one claim token for both, each epoch's `retain`
/// releases its own tensors alone, and a claim that retires an epoch releases
/// the tensors no other epoch retains.
#[test]
fn epochs_retain_their_own_storage_and_a_claim_retires_one() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let first_claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    head.publish(vec![1]).unwrap();

    // Epoch 1's worker publishes shared weights, its exclusive planes and a
    // buffer of its own.
    let mut first = epoch_worker(&server.socket, scope("text", 0), 1, first_claim);
    let storages = [memfd(&[1; 4]), memfd(&[2; 4]), memfd(&[3; 4])];
    publish(
        &mut first,
        vec![
            tensor(key(1), "weights", 0, 0, Sharing::Shared),
            tensor(key(2), "planes", 1, 0, Sharing::Private),
            tensor(key(3), "buffer", 2, 0, Sharing::Private),
        ],
        &[
            (host(4), storages[0].as_fd()),
            (host(4), storages[1].as_fd()),
            (host(4), storages[2].as_fd()),
        ],
    )
    .unwrap();

    // Epoch 2 claims the same scope under the same token: epoch 1's worker
    // stays current.
    let second_claim = head
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    assert_eq!(first_claim, second_claim);
    let mut second = epoch_worker(&server.socket, scope("text", 0), 2, second_claim);
    let (got, _) = second.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(got.tensors.len(), 1);
    let (got, _) = second.get(vec![key(2)], Mode::Standby, Vec::new()).unwrap();
    assert_eq!(got.tensors.len(), 1);
    let buffer = memfd(&[4; 4]);
    publish(
        &mut second,
        vec![tensor(key(4), "buffer", 0, 0, Sharing::Private)],
        &[(host(4), buffer.as_fd())],
    )
    .unwrap();

    // Epoch 2's worker retains what it uses; epoch 1's buffer, which it
    // never took, stays epoch 1's.
    assert_eq!(
        second
            .retain(vec![key(1), key(2), key(4)], Vec::new())
            .unwrap(),
        0
    );
    assert_eq!(
        retained_names(&mut head),
        vec!["buffer", "buffer", "planes", "weights"]
    );
    let listing = head.list().unwrap();
    let planes = listing
        .tensors
        .iter()
        .find(|tensor| tensor.name == "planes")
        .unwrap();
    let epochs: Vec<u64> = planes
        .retainers
        .iter()
        .map(|retainer| retainer.epoch)
        .collect();
    assert_eq!(epochs, vec![1, 2]);

    // Epoch 1's worker keeps writing what it holds.
    first
        .retain(vec![key(1), key(2), key(3)], Vec::new())
        .unwrap();

    // The commit of epoch 2 retires epoch 1: its buffer goes, what epoch 2
    // retains stays.
    head.claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    assert_eq!(
        retained_names(&mut head),
        vec!["buffer", "planes", "weights"]
    );
    let listing = head.list().unwrap();
    assert!(
        listing
            .tensors
            .iter()
            .all(|tensor| tensor.retainers.iter().all(|retainer| retainer.epoch == 2)),
        "{listing:?}"
    );
}

/// The engine of `epoch` of the deployment as a build before host region reservations speaks
/// (versions up to [`::storage::protocol::HOST_RESERVATIONS`] less one): a head whose attachment
/// of a switch host region states the units its stores need, which the server still serves to
/// such a head.
pub(crate) fn engine_head_before_reservations(socket: &Path, epoch: u64, claim: Claim) -> Client {
    let window = service::Versions::new(
        ::storage::protocol::VERSIONS.oldest(),
        ::storage::protocol::HOST_RESERVATIONS - 1,
    );
    let head = Client::connect_speaking(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch,
            generation: 0,
            claim: Some(claim),
        },
        window,
    )
    .unwrap();
    assert!(head.version() < ::storage::protocol::HOST_RESERVATIONS);
    head
}

/// The engine of `epoch` of the deployment: a head of that epoch, launched under `claim`.
pub(crate) fn engine_head(socket: &Path, epoch: u64, claim: Claim) -> Client {
    Client::connect(
        socket,
        Role::Head {
            deployment: "model".into(),
            epoch,
            generation: 0,
            claim: Some(claim),
        },
    )
    .unwrap()
}

/// The read-only tensors `worker` puts, each of four bytes in host storage of its own, under
/// `keys`.
fn put_read_only(worker: &mut Client, keys: &[Key]) {
    let storages: Vec<std::fs::File> = keys.iter().map(|key| memfd(&[key.0[0]; 4])).collect();
    let tensors = keys
        .iter()
        .enumerate()
        .map(|(index, key)| {
            let name = format!("tensor-{}", key.0[0]);
            tensor(*key, &name, index as u32, 0, Sharing::Shared)
        })
        .collect();
    let storages: Vec<_> = storages
        .iter()
        .map(|storage| (host(4), storage.as_fd()))
        .collect();
    publish(worker, tensors, &storages).unwrap();
}

/// The keys of `keys` whose read-only tensors `worker` reads, in key order.
fn readable(worker: &mut Client, keys: &[Key]) -> Vec<Key> {
    let (found, _) = worker.get(keys.to_vec(), Mode::Read, Vec::new()).unwrap();
    let mut readable: Vec<Key> = found.tensors.iter().map(|tensor| tensor.key).collect();
    readable.sort();
    readable
}

/// Independent replicas read each other's committed tensors while each candidate's stay
/// private. A group commit publishes all successors together, regardless of the numerical order
/// of the epoch identifiers; only the claiming head publishes, and a set naming an epoch it did
/// not claim publishes none.
#[test]
fn independent_replicas_publish_successors_as_a_group() {
    let server = Running::start();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 9, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon
        .claim(Claimant::Head, 3, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![9, 3]).unwrap();
    let mut first = epoch_worker(&server.socket, scope("text", 0), 9, claim);
    let mut second = epoch_worker(&server.socket, scope("text", 0), 3, claim);
    put_read_only(&mut first, &[key(1)]);
    put_read_only(&mut second, &[key(2)]);
    assert_eq!(readable(&mut first, &[key(1), key(2)]), [key(1), key(2)]);
    assert_eq!(readable(&mut second, &[key(1), key(2)]), [key(1), key(2)]);

    daemon
        .claim(Claimant::Head, 4, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon
        .claim(Claimant::Head, 8, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut candidate = epoch_worker(&server.socket, scope("text", 0), 4, claim);
    let mut peer = epoch_worker(&server.socket, scope("text", 0), 8, claim);
    put_read_only(&mut candidate, &[key(3)]);
    put_read_only(&mut peer, &[key(4)]);
    let mut candidate_head = engine_head(&server.socket, 4, claim);
    assert_eq!(
        server_error(candidate_head.publish(vec![4])),
        ErrorKind::Invalid
    );
    assert!(readable(&mut first, &[key(3), key(4)]).is_empty());
    assert_eq!(readable(&mut candidate, &[key(3), key(4)]), [key(3)]);

    // A rejected set publishes none of its otherwise valid members.
    assert_eq!(
        server_error(daemon.publish(vec![4, 99])),
        ErrorKind::Invalid
    );
    assert!(readable(&mut first, &[key(3), key(4)]).is_empty());
    daemon.publish(vec![4, 8]).unwrap();
    assert_eq!(readable(&mut first, &[key(3), key(4)]), [key(3), key(4)]);
}

/// A listing states which epochs map each tensor as a get grants it: a tensor an epoch claimed
/// and not published put is mapped by that epoch alone until its publication, after which every
/// epoch of the deployment maps it. A worker that counts what the listing names as retained
/// counts only what its own epoch maps.
#[test]
fn a_listing_states_which_epochs_map_a_tensor_as_a_get_grants_it() {
    let server = Running::start();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 4, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon
        .claim(Claimant::Head, 5, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut serving = epoch_worker(&server.socket, scope("text", 0), 4, claim);
    let mut target = epoch_worker(&server.socket, scope("text", 0), 5, claim);
    put_read_only(&mut serving, &[key(1)]);

    // Epoch 4 is claimed and not published: its tensor is its own.
    let listed = |daemon: &mut Client| {
        let listing = daemon.list().unwrap();
        let tensor = listing
            .tensors
            .into_iter()
            .find(|tensor| tensor.key == key(1))
            .expect("the listing names the tensor");
        (tensor.publisher, tensor.maps_in(4), tensor.maps_in(5))
    };
    assert_eq!(listed(&mut daemon), (4, true, false));
    assert_eq!(readable(&mut serving, &[key(1)]), [key(1)]);
    assert!(readable(&mut target, &[key(1)]).is_empty());

    // Once epoch 4 is published every epoch maps it, by the listing and by a get alike.
    daemon.publish(vec![4]).unwrap();
    assert_eq!(listed(&mut daemon), (4, true, true));
    assert_eq!(readable(&mut target, &[key(1)]), [key(1)]);
}

/// A rollback discards what the epoch on trial published: the read-only tensors it alone put
/// leave the server. Until then the serving epoch reads none of them, and its put of a key the
/// epoch on trial holds is refused, since the trial's processes read that copy; once the trial is
/// discarded, the serving epoch puts the key with its own bytes.
#[test]
fn a_rollback_discards_what_the_epoch_on_trial_published() {
    let server = Running::start();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut serving_worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut trial_worker = epoch_worker(&server.socket, scope("text", 0), 2, claim);

    // Epoch 2 publishes two read-only tensors.
    let trial_bytes = [memfd(b"bad!"), memfd(b"new!")];
    publish(
        &mut trial_worker,
        vec![
            tensor(key(6), "weights", 0, 0, Sharing::Shared),
            tensor(key(7), "other", 1, 0, Sharing::Shared),
        ],
        &[
            (host(4), trial_bytes[0].as_fd()),
            (host(4), trial_bytes[1].as_fd()),
        ],
    )
    .unwrap();

    // The serving epoch reads none of them and retains none.
    let (got, _) = serving_worker
        .get(vec![key(6), key(7)], Mode::Read, Vec::new())
        .unwrap();
    assert!(got.tensors.is_empty());
    assert_eq!(got.missing, vec![key(6), key(7)]);
    serving_worker.retain(vec![key(6)], Vec::new()).unwrap();
    // Nor does it take the place of the copy the trial reads: its put is refused, and the trial
    // reads its own bytes.
    let serving_bytes = memfd(b"good");
    let refused = publish(
        &mut serving_worker,
        vec![tensor(key(6), "weights", 0, 0, Sharing::Shared)],
        &[(host(4), serving_bytes.as_fd())],
    );
    assert_eq!(server_error(refused), ErrorKind::Invalid);
    let (_, mut descriptors) = trial_worker
        .get(vec![key(6)], Mode::Read, Vec::new())
        .unwrap();
    assert_eq!(contents(descriptors.remove(0)), b"bad!");

    // The rollback retires epoch 2: what it alone put leaves the server, and the serving
    // epoch's put of the key holds its own bytes.
    daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], vec![2])
        .unwrap();
    assert!(retained_names(&mut daemon).is_empty());
    publish(
        &mut serving_worker,
        vec![tensor(key(6), "weights", 0, 0, Sharing::Shared)],
        &[(host(4), serving_bytes.as_fd())],
    )
    .unwrap();
    let (_, mut descriptors) = serving_worker
        .get(vec![key(6)], Mode::Read, Vec::new())
        .unwrap();
    assert_eq!(contents(descriptors.remove(0)), b"good");
}

/// What the serving epoch published stays the serving epoch's to read when
/// only the epoch on trial still retains it: a previous epoch restarted on
/// its weights maps the cache segments it published again.
#[test]
fn a_epoch_reads_what_it_published_that_only_a_epoch_on_trial_retains() {
    let server = Running::start();
    let mut daemon = head(&server.socket);
    let claim = daemon
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    daemon.publish(vec![1]).unwrap();
    let mut serving = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let planes = memfd(&[1; 4]);
    publish(
        &mut serving,
        vec![tensor(key(10), "planes", 0, 0, Sharing::Private)],
        &[(host(4), planes.as_fd())],
    )
    .unwrap();
    daemon
        .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut trial = epoch_worker(&server.socket, scope("text", 0), 2, claim);
    trial.get(vec![key(10)], Mode::Standby, Vec::new()).unwrap();
    serving.retain(Vec::new(), Vec::new()).unwrap();
    serving.close().unwrap();

    let mut restarted = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let (got, _) = restarted
        .get(vec![key(10)], Mode::Standby, Vec::new())
        .unwrap();
    assert_eq!(got.tensors.len(), 1, "{:?}", got.missing);
}

#[test]
fn host_storage_is_admitted_before_allocation_and_retires_with_its_owner() {
    for refused in [true, false] {
        let server = Running::reserving(if refused { u64::MAX } else { 0 });
        let mut head = head(&server.socket);
        let claim = head
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap();
        let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let result = worker.allocate(Location::Host { numa_node: None }, 4096, None);
        if refused {
            assert_eq!(server_error(result), ErrorKind::Resource);
            assert!(worker.list().unwrap().tensors.is_empty());
            continue;
        }
        let (storage, record, descriptor) = result.unwrap();
        assert!(record.bytes >= 4096, "{record:?}");
        let mut file = std::fs::File::from(descriptor);
        file.write_all(b"cache bytes").unwrap();
        let mut cache = tensor(key(42), "staged cache", 0, 0, Sharing::Private);
        cache.bytes = 4096;
        cache.shape = vec![4096];
        worker.put(vec![storage], vec![cache]).unwrap();
        file.seek(std::io::SeekFrom::Start(0)).unwrap();
        let mut bytes = [0; 11];
        file.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"cache bytes");
        assert_eq!(worker.list().unwrap().tensors.len(), 1);
        worker.close().unwrap();
        assert_eq!(head.keep_weights(vec![1], vec![key(42)]).unwrap(), 0);
        let mut resumed = epoch_worker(&server.socket, scope("text", 0), 1, claim);
        let (_, descriptors) = resumed
            .get(vec![key(42)], Mode::Standby, Vec::new())
            .unwrap();
        let descriptor = descriptors.into_iter().next().unwrap();
        let mut restored = std::fs::File::from(descriptor);
        restored.seek(std::io::SeekFrom::Start(0)).unwrap();
        restored.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"cache bytes");
        resumed.close().unwrap();
        assert_eq!(head.keep_weights(vec![1], Vec::new()).unwrap(), 1);
        assert!(head.list().unwrap().tensors.is_empty());
    }
}

/// A running server takes the settings it reads when it acts: new host storage its reserve
/// refused is admitted once the operator lowers the reserve, and the server states the settings
/// it serves with from then on. A setting fixed when its processes start is refused, and the
/// server serves on with the settings it had.
#[test]
fn a_running_server_takes_the_settings_it_reads_when_it_acts() {
    let server = Running::reserving(u64::MAX);
    let mut head = head(&server.socket);
    let claim = head
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut worker = epoch_worker(&server.socket, scope("text", 0), 1, claim);
    let host = Location::Host { numa_node: None };
    let refused = worker.allocate(host, 4096, None);
    assert_eq!(server_error(refused), ErrorKind::Resource);

    let mut operator = Client::connect(&server.socket, Role::Operator).unwrap();
    // The trace the test's server records is a setting it serves with, kept by the change.
    let lowered = ::storage::ServerSettings {
        host_reserve_gib: Some(0),
        transfer_deadline_s: 5,
        shoot_down_s: 5,
        server_trace: Some(trace_directory()),
        ..::storage::ServerSettings::default()
    };
    operator.configure(lowered.clone()).unwrap();
    let (_, admitted, _) = worker.allocate(host, 4096, None).unwrap();
    assert!(admitted.bytes >= 4096, "{admitted:?}");
    assert_eq!(operator.status().unwrap().settings.server, lowered);

    let listening = ::storage::ServerSettings {
        tcp: Some("127.0.0.1:0".parse().unwrap()),
        ..lowered.clone()
    };
    assert_eq!(
        server_error(operator.configure(listening)),
        ErrorKind::Invalid
    );
    assert_eq!(operator.status().unwrap().settings.server, lowered);
}

/// A server serves a client in the newest protocol version both windows hold: a client of the
/// server's window, or of a later one that holds its newest, is welcomed and served, and a client
/// whose window shares no version is refused at its hello with the typed refusal naming both
/// windows.
#[test]
fn a_server_serves_the_newest_protocol_version_both_speak() {
    use ::storage::protocol::{Refusal, Request, Response, VERSIONS, VersionRefusal};

    let server = Running::start();
    let timeout = crate::PATIENCE;
    let connect = |oldest: u32, newest: u32| {
        let stream = std::os::unix::net::UnixStream::connect(&server.socket).unwrap();
        let mut connection = service::Connection::new(stream).unwrap();
        let hello = Hello {
            oldest,
            newest: Some(newest),
            role: Role::Operator,
        };
        connection.send(&ClientMessage::Hello(hello)).unwrap();
        let welcome = connection.recv::<ServerMessage>(timeout).unwrap().unwrap();
        (connection, welcome)
    };

    let newest = VERSIONS.newest();
    let (_, welcome) = connect(newest, newest + 1);
    assert_eq!(welcome, ServerMessage::Welcome(Welcome::Accepted));
    let (_, welcome) = connect(VERSIONS.oldest() - 1, newest + 1);
    assert_eq!(
        welcome,
        ServerMessage::Welcome(Welcome::Agreed { version: newest })
    );

    let (mut connection, welcome) = connect(VERSIONS.oldest(), newest);
    assert_eq!(
        welcome,
        ServerMessage::Welcome(Welcome::of_version(
            &Hello::new(VERSIONS, Role::Operator),
            newest
        ))
    );
    let listed = ClientMessage::Request {
        id: 7,
        request: Request::List,
    };
    connection.send(&listed).unwrap();
    let response = connection.recv::<ServerMessage>(timeout).unwrap().unwrap();
    assert!(
        matches!(
            response,
            ServerMessage::Response {
                id: 7,
                response: Response::Listing(_)
            }
        ),
        "{response:?}"
    );

    for offered in [VERSIONS.oldest() - 1, newest + 1] {
        let (_, welcome) = connect(offered, offered);
        assert_eq!(
            welcome,
            ServerMessage::Welcome(Welcome::Refused {
                refusal: Refusal::Version(VersionRefusal {
                    offered,
                    spoken: newest,
                    offered_newest: Some(offered),
                    spoken_oldest: Some(VERSIONS.oldest()),
                }),
            }),
            "a client of protocol {offered}"
        );
    }
}

#[test]
fn one_key_keeps_a_copy_at_each_location() {
    let server = Running::start();
    let mut head = head(&server.socket);
    let claim = head
        .claim(
            Claimant::Head,
            0,
            vec![scope("text", 0), scope("text", 1)],
            Vec::new(),
        )
        .unwrap();
    let near = Location::Host { numa_node: Some(0) };
    let far = Location::Host { numa_node: Some(1) };
    let on = |location| StorageRecord {
        location,
        bytes: 4,
        segment: None,
        fabric: None,
    };

    // Two ranks publish what one key names, each at its own location.
    let mut first = worker(&server.socket, scope("text", 0), 1, claim);
    let mut second = worker(&server.socket, scope("text", 1), 1, claim);
    let storage = memfd(b"aaaa");
    publish(
        &mut first,
        vec![tensor(key(1), "near", 0, 0, Sharing::Shared)],
        &[(on(near), storage.as_fd())],
    )
    .unwrap();
    let storage = memfd(b"bbbb");
    publish(
        &mut second,
        vec![tensor(key(1), "far", 0, 0, Sharing::Shared)],
        &[(on(far), storage.as_fd())],
    )
    .unwrap();

    // A get selects the copy where the caller needs it, or every copy.
    let (got, descriptors) = second.get(vec![key(1)], Mode::Read, vec![far]).unwrap();
    assert_eq!(got.storages.len(), 1);
    let (record, descriptor) = got.storages.into_iter().zip(descriptors).next().unwrap();
    assert_eq!(record.location, far);
    assert_eq!(contents(descriptor), b"bbbb");
    let (every, _) = second.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(every.storages.len(), 2);
    let elsewhere = Location::Host { numa_node: Some(2) };
    assert_eq!(
        second
            .get(vec![key(1)], Mode::Read, vec![elsewhere])
            .unwrap()
            .0
            .missing,
        vec![key(1)]
    );

    // A put of the same key at a location with a copy shares that copy.
    let storage = memfd(b"cccc");
    publish(
        &mut first,
        vec![tensor(key(1), "again", 0, 0, Sharing::Shared)],
        &[(on(far), storage.as_fd())],
    )
    .unwrap();
    let (_, descriptors) = first.get(vec![key(1)], Mode::Read, vec![far]).unwrap();
    let descriptor = descriptors.into_iter().next().unwrap();
    assert_eq!(contents(descriptor), b"bbbb");

    // Each copy lives while some scope retains it at its location.
    second.retain(Vec::new(), Vec::new()).unwrap();
    first.retain(vec![key(1)], vec![near]).unwrap();
    let listed: Vec<(Key, Location)> = head
        .list()
        .unwrap()
        .tensors
        .into_iter()
        .map(|tensor| (tensor.key, tensor.location))
        .collect();
    assert_eq!(listed, vec![(key(1), near)]);
}

/// The GPU the quota tests reserve on, which no process touches: the server
/// never interprets a storage, so a memfd stands for device storage.
pub(crate) const GPU: [u8; 16] = [0x5a; 16];

/// A storage of `bytes` on [`GPU`], of KV cache `segment` when given.
pub(crate) fn device(bytes: u64, segment: Option<::storage::Segment>) -> StorageRecord {
    StorageRecord {
        location: Location::Device { gpu: GPU },
        bytes,
        segment,
        fabric: None,
    }
}

/// The deployment's quota of [`GPU`] as `client` reads it.
pub(crate) fn quota_of(client: &mut Client) -> ::storage::Quota {
    let quotas = client.usage(vec![GPU]).unwrap().quotas;
    assert_eq!(quotas.len(), 1, "{quotas:?}");
    quotas.into_iter().next().unwrap()
}

/// The bytes of `quota`'s reservations of `item` held by exactly `epochs`.
pub(crate) fn reserved(quota: &::storage::Quota, tag: StorageTag, epochs: &[u64]) -> u64 {
    quota.bytes(|reservation| reservation.tag == tag && reservation.epochs == epochs)
}
