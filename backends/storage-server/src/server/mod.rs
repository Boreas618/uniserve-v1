//! The storage server's single-threaded event loop, request dispatch, child coordination, and
//! serving lifecycle.

mod exec;
mod kv_storage;
mod moves;
mod peers;
mod quota;
mod serve;
mod sessions;
mod shoot;
mod tensors;
mod trace;
mod transfers;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io;
use std::net::TcpListener;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rustix::event::{PollFd, PollFlags, poll};

use ::storage::protocol::{
    Child, Claim, Claimant, ClientMessage, ErrorKind, Event, Hello, Key, Location, Priority,
    Refusal, Request, Response, Retainer, Role, Scope, ServerMessage, Sharing, StorageRecord,
    TaskStatus, Usage, VERSIONS, Welcome,
};
use service::{Connection, Endpoint, Endpoints, State};

use crate::ClientId;
use crate::child::{Children, Program};
use crate::{child, directory, host_name, memory};
pub use exec::Handoff;
use kv_storage::{KvStorage, Task};
pub(crate) use peers::Secrets;
pub use serve::{Rendering, Storage, list};
use shoot::ShootDowns;

type StorageId = u64;
/// One copy of a tensor: its key and where its storage lies.
type TensorId = (Key, Location);

/// What the owner of a server's thread asks of its loop, and the descriptor that wakes it to
/// read the ask: to stop, or to pass the server on across an exec.
pub struct Control {
    /// An eventfd: written when the owner asks, drained by the loop.
    wake: OwnedFd,
    stop: AtomicBool,
    /// The exec asked for, with the settings the server serves with after it; taken by the loop.
    exec: Mutex<Option<Option<::storage::Settings>>>,
}

impl Control {
    /// A control that asks nothing yet.
    ///
    /// # Errors
    ///
    /// Fails when the eventfd cannot be created.
    pub fn new() -> io::Result<Self> {
        let wake = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        )?;
        Ok(Self {
            wake,
            stop: AtomicBool::new(false),
            exec: Mutex::new(None),
        })
    }

    /// The descriptor the loop waits on beside its clients.
    fn wake(&self) -> BorrowedFd<'_> {
        self.wake.as_fd()
    }

    /// Whether the owner asked the server to stop.
    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// The exec the owner asked for since the last call, with the settings it names.
    fn exec(&self) -> Option<Option<::storage::Settings>> {
        service::lock(&self.exec).take()
    }

    /// Asks the server to stop.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.notify();
    }

    /// Asks the server to pass itself on across an exec, serving with `settings` after it, or
    /// with its own when unset.
    pub fn ask_exec(&self, settings: Option<::storage::Settings>) {
        *service::lock(&self.exec) = Some(settings);
        self.notify();
    }

    fn notify(&self) {
        if let Err(error) = rustix::io::write(&self.wake, &1_u64.to_ne_bytes()) {
            tracing::warn!(%error, "waking the storage server's thread failed");
        }
    }
}

/// A process that holds or may hold access to a tensor.
#[derive(Clone)]
struct Holder {
    /// The client while it is connected.
    client: Option<ClientId>,
    pid: i32,
    pidfd: Arc<OwnedFd>,
    scope: Scope,
    generation: u64,
    claim: Claim,
    /// The epoch the process belongs to.
    epoch: u64,
}

impl Holder {
    /// The retention the holder's requests act under.
    fn retainer(&self) -> Retainer {
        Retainer {
            scope: self.scope.clone(),
            epoch: self.epoch,
        }
    }
}

struct Client {
    connection: Connection,
    /// The peer process of a connection on the host; 0 for a connection
    /// from another host.
    pid: i32,
    /// The peer process, held so that its identity cannot be reused; `None`
    /// for a connection from another host, which may only make a head's
    /// transfer requests or a peer's requests.
    pidfd: Option<Arc<OwnedFd>>,
    role: Option<Role>,
    /// The version of the protocol the connection agreed on at its hello; 0 before it.
    version: u32,
    /// The server's child whose channel the connection is, which alone speaks as that child.
    child: Option<Child>,
    /// Requests received and not yet responded, in arrival order.
    queue: VecDeque<(u64, Request, Vec<OwnedFd>)>,
    /// Whether a request taken from the queue waits for the Transfer
    /// Server, which holds the queue until it gets its response.
    held: bool,
    /// For a connection from another host that said hello and has not proved its deployment's
    /// peer secret yet, the challenge its proof answers ([`peers`]).
    challenge: Option<peers::Challenge>,
}

struct StorageEntry {
    record: StorageRecord,
    /// Keeps the physical storage alive.
    _descriptor: OwnedFd,
    /// Tensors over the storage; the storage is released with its last.
    tensors: usize,
    /// Exclusive tensors over the storage: positive iff the Transfer Server maps it writable.
    exclusive_tensors: usize,
    /// For the host copy of an epoch's weights ([`moves`]): the GPU the
    /// storage left, which a restore returns it to.
    moved_from: Option<[u8; 16]>,
    /// Whether a move is filling the storage, which holds no tensor until
    /// the move ends.
    moving: bool,
    /// Whether the storage is a rank's part of a buffer pool's host region
    /// ([`sessions`]), which holds no tensor and lives with its deployment.
    part: bool,
}

struct TensorEntry {
    name: String,
    storage: StorageId,
    offset: u64,
    dtype: String,
    shape: Vec<u64>,
    strides: Vec<u64>,
    access: Sharing,
    /// The scopes of the epochs that retain the tensor. An epoch retains what
    /// its workers use until they release it or the head retires the
    /// epoch, so an epoch's storage outlives its processes and is released
    /// with the epoch.
    retainers: BTreeSet<Retainer>,
    /// The deployment and epoch whose worker put the tensor: an epoch on
    /// trial keeps what it publishes to itself until its commit.
    publisher: (String, u64),
    /// The process that may write an exclusive tensor.
    writer: Option<Holder>,
    /// Processes that map an exclusive tensor in standby.
    standby: Vec<Holder>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct Deployment {
    claim: Claim,
    head: Option<ClientId>,
    /// The epochs claimed and not retired.
    epochs: BTreeSet<u64>,
    /// Per epoch claimed and not retired, the scopes each of its claimants
    /// named last ([`Request::Claim`]): the epoch retains its storage of
    /// every scope one of them names.
    claimed: BTreeMap<u64, BTreeMap<Claimant, BTreeSet<Scope>>>,
    /// Committed epochs whose tensors every replica may read.
    published: BTreeSet<u64>,
    /// The epochs a rollback retired while on trial: what they publish
    /// while their processes leave stays theirs.
    discarded: BTreeSet<u64>,
}

impl Deployment {
    /// Uncommitted and discarded epochs keep their outputs private. An epoch that has since been
    /// committed and published is never private even if an earlier rolled-back attempt reused the
    /// same epoch number.
    fn private(&self) -> BTreeSet<u64> {
        let trial = self.epochs.difference(&self.published);
        trial
            .chain(self.discarded.difference(&self.published))
            .copied()
            .collect()
    }
}

/// What handling a request came to.
enum Handling {
    Response(Response, Vec<Attachment>),
    /// The request waits for these processes to be shot down.
    Wait(Vec<Holder>),
    /// A peer's exposure, checked and resolved, responded once the Transfer
    /// Server placed its ranges.
    Exposing(transfers::Exposing),
    /// The end of a peer's written exposure by this number, responded once the Transfer Server
    /// copied its places into its ranges.
    Landing(u64),
    /// A response whose descriptors travel with it and are not the
    /// server's to keep: the queue pairs of a session.
    Descriptors(Response, Vec<OwnedFd>),
    /// A head's weight move, checked, responded once its copies ended: its
    /// deployment, its direction and its storages.
    Moving {
        deployment: String,
        to_host: bool,
        items: Vec<moves::Item>,
    },
}

/// A descriptor that travels with a reply or an event.
#[derive(Clone, Copy)]
enum Attachment {
    Storage(StorageId),
}

/// The server's state and its listening socket.
pub struct Server {
    listener: UnixListener,
    /// The TCP listener other hosts reach the server through (heads, peers
    /// and other hosts' Transfer Servers), with the address it is bound to.
    tcp: Option<(TcpListener, std::net::SocketAddr)>,
    clients: BTreeMap<ClientId, Client>,
    next_client: ClientId,
    storages: HashMap<StorageId, StorageEntry>,
    next_storage: StorageId,
    /// Every retained tensor by its key and where its storage lies: a key
    /// names what the bytes are, its storage where they lie, and a key
    /// has at most one copy at each location.
    tensors: HashMap<TensorId, TensorEntry>,
    /// Where each key's copies lie.
    copies: HashMap<Key, Vec<Location>>,
    deployments: HashMap<String, Deployment>,
    shootdowns: ShootDowns,
    /// What the server serves with, which it goes on serving with across an exec unless the
    /// exec names other settings.
    settings: ::storage::Settings,
    /// The GPUs' quotas: what the processes reserve and the quotas
    /// the epochs state ([`quota`]).
    quotas: quota::Quotas,
    kv_storage: KvStorage,
    transfers: transfers::Transfers,
    /// The epochs' weights moving between GPUs and host storage.
    moves: moves::Moves,
    /// Events to send once the request being handled gets its response.
    events: Vec<(ClientId, Event, Vec<Attachment>)>,
    /// The executable the server runs its children from; `None` for a server that runs
    /// none.
    program: Option<Program>,
    /// An exec of the process under way, with the settings the server serves with after it,
    /// which passes the server on once nothing is in flight ([`exec`]).
    exec: Option<::storage::Settings>,
    /// The sessions of engine epochs with the deployments' buffer pools,
    /// and the pools' thread.
    sessions: sessions::Sessions,
    /// The readiness record the server published, which [`Request::Status`] responds; `None`
    /// until the server serves.
    readiness: Option<::storage::Readiness>,
    /// The cluster directory: this node's reports, and on the leader's node every node's
    /// ([`directory`]).
    directory: directory::Directory,
    /// The server's trace, while `storage_config.server_trace` names its directory ([`trace`]).
    trace: trace::Trace,
}

impl Server {
    /// Serve on `listener`, which the caller bound with mode 0600, with `settings`, running
    /// `children` when given.
    ///
    /// # Errors
    ///
    /// Fails when the listener cannot be made non-blocking or the buffer pools' thread cannot
    /// start.
    pub fn new(
        listener: UnixListener,
        settings: ::storage::Settings,
        children: Option<Children>,
    ) -> io::Result<Self> {
        listener.set_nonblocking(true)?;
        let (program, connector, transfer) = child::supervisors(children, &settings.server)?;
        let mut server = Self {
            listener,
            tcp: None,
            clients: BTreeMap::new(),
            next_client: 1,
            storages: HashMap::new(),
            next_storage: 1,
            tensors: HashMap::new(),
            copies: HashMap::new(),
            deployments: HashMap::new(),
            shootdowns: ShootDowns::new(settings.server.shoot_down())?,
            quotas: quota::Quotas::default(),
            kv_storage: KvStorage::new(connector),
            transfers: transfers::Transfers::new(transfer),
            program,
            moves: moves::Moves::default(),
            events: Vec::new(),
            exec: None,
            sessions: sessions::Sessions::new(&settings.server)?,
            readiness: None,
            directory: directory::Directory::new(host_name()?, &settings)?,
            trace: trace::Trace::open(settings.server.server_trace.as_deref()),
            settings,
        };
        let trace = server.settings.server.buffer_pool_trace.clone();
        server.watch_pools(trace);
        server.traced(|_| serde_json::json!({ "kind": "start" }));
        Ok(server)
    }

    /// Builds the readiness record for this server on `socket` (using `peer`, or the bound TCP
    /// endpoint when `None`, and the server's current settings), records it for
    /// [`Request::Status`], and returns it for the caller to publish beside the socket.
    pub fn prepare_readiness(
        &mut self,
        socket: &Path,
        peer: Option<Endpoint>,
    ) -> ::storage::Readiness {
        let record = readiness(socket, peer.or_else(|| self.tcp_endpoint()), &self.settings);
        self.readiness = Some(record.clone());
        record
    }

    /// The path the listening socket is bound to.
    ///
    /// # Errors
    ///
    /// Fails when the socket's address cannot be read or names no path.
    pub fn socket(&self) -> io::Result<std::path::PathBuf> {
        self.listener
            .local_addr()?
            .as_pathname()
            .map(Path::to_path_buf)
            .ok_or_else(|| io::Error::other("the listening socket is bound to no path"))
    }

    /// The TCP endpoint other hosts reach the server at, as it is bound; `None` when it accepts
    /// local connections only.
    pub fn tcp_endpoint(&self) -> Option<Endpoint> {
        self.tcp
            .as_ref()
            .map(|(_, address)| Endpoint::tcp(*address))
    }

    /// From now on, records the trace of every buffer pool's inputs in the
    /// directory `trace` (the architecture documentation;
    /// `buffer_pool::replay` replays it and checks the pool's tables after every input).
    pub fn watch_pools(&mut self, trace: Option<std::path::PathBuf>) {
        self.sessions.watch_pools(trace);
    }

    /// `configure`: see [`Request::Configure`]. Every part of the server that reads a setting
    /// when it acts is given the new value.
    fn configure(
        &mut self,
        settings: &::storage::ServerSettings,
    ) -> Result<Handling, (ErrorKind, String)> {
        if self.settings.server.restarts(settings) {
            return Err(invalid(
                "the settings differ in one a running server cannot take: the state-holding \
                 process serves with them once it executed its image again",
            ));
        }
        self.sessions.configure(settings);
        self.shootdowns.configure(settings);
        self.kv_storage.configure(settings);
        self.transfers.process.configure(settings);
        self.directory.configure(settings);
        if let Some(transfer_server) = self.transfers.client {
            self.events.push((
                transfer_server,
                Event::Pace {
                    chunk_us: settings.transfer_chunk_us,
                    progress_ms: settings.transfer_progress_ms,
                },
                Vec::new(),
            ));
        }
        self.settings.server = settings.clone();
        tracing::info!(?settings, "serving with new settings");

        if let Some(record) = &mut self.readiness {
            record.settings = self.settings.clone();
            if let Some(Endpoint::Unix(socket)) = &record.endpoints.storage
                && let Err(error) = service::host::publish(socket, record)
            {
                tracing::warn!(%error, "the readiness record states the earlier settings");
            }
        }
        Ok(Handling::Response(Response::Configured, Vec::new()))
    }

    /// Also accept connections from other hosts on `listener`, which carry no descriptors.
    /// Returns the endpoint it is bound at.
    ///
    /// # Errors
    ///
    /// Fails when the listener's address cannot be read or it cannot be made non-blocking.
    pub fn listen_tcp(&mut self, listener: TcpListener) -> io::Result<Endpoint> {
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        self.tcp = Some((listener, address));
        Ok(Endpoint::tcp(address))
    }

    /// Serve until `control` asks the server to stop, or until an exec it asked for may pass
    /// the server on: then returns the settings the exec under way serves with after it, with
    /// which the caller completes it ([`Server::freeze`]).
    ///
    /// # Errors
    ///
    /// Fails when the wait fails or the buffer pools' thread ended.
    pub fn run(&mut self, control: &Control) -> io::Result<Option<::storage::Settings>> {
        while !control.stopping() {
            if let Some(settings) = control.exec() {
                self.begin_exec(settings);
            }
            if self.ready_to_hand_over()? {
                return Ok(self.exec.take());
            }
            self.turn(control.wake())?;
        }
        Ok(None)
    }

    /// One wait and the work it makes ready.
    fn turn(&mut self, wake: BorrowedFd<'_>) -> io::Result<()> {
        let ids: Vec<ClientId> = self.clients.keys().copied().collect();
        let pidfds = self.shootdowns.pending_pidfds();
        // The buffer pool's thread's notices.
        let notices = self.sessions.wake();
        let mut fds = Vec::with_capacity(4 + ids.len() + pidfds.len());
        fds.push(PollFd::new(&self.listener, PollFlags::IN));
        fds.push(PollFd::new(&wake, PollFlags::IN));
        fds.push(PollFd::new(&notices, PollFlags::IN));
        let tcp = self.tcp.as_ref().map(|(listener, _)| listener);
        if let Some(listener) = tcp {
            fds.push(PollFd::new(listener, PollFlags::IN));
        }
        let first = fds.len();
        for id in &ids {
            let client = &self.clients[id];
            let mut flags = PollFlags::IN;
            if client.connection.wants_write() {
                flags |= PollFlags::OUT;
            }
            fds.push(PollFd::new(&client.connection, flags));
        }
        for pidfd in &pidfds {
            fds.push(PollFd::new(pidfd.as_ref(), PollFlags::IN));
        }
        if let Some(pidfd) = self.kv_storage.pidfd() {
            fds.push(PollFd::new(pidfd, PollFlags::IN));
        }
        if let Some(timer) = self.kv_storage.restart_timer() {
            fds.push(PollFd::from_borrowed_fd(timer, PollFlags::IN));
        }
        if let Some(pidfd) = self.transfers.process.pidfd() {
            fds.push(PollFd::new(pidfd, PollFlags::IN));
        }
        if let Some(timer) = self.transfers.process.restart_timer() {
            fds.push(PollFd::from_borrowed_fd(timer, PollFlags::IN));
        }
        // A shoot-down's next question to NVML.
        if let Some(timer) = self.shootdowns.timer() {
            fds.push(PollFd::from_borrowed_fd(timer, PollFlags::IN));
        }
        // The directory's period and the master's events.
        for descriptor in self.directory.descriptors() {
            fds.push(PollFd::from_borrowed_fd(descriptor, PollFlags::IN));
        }
        // Every wait is a descriptor's: the loop sleeps until one is ready.
        match poll(&mut fds, None) {
            Ok(_) | Err(rustix::io::Errno::INTR) => {}
            Err(error) => return Err(error.into()),
        }
        let accept = !fds[0].revents().is_empty();
        if !fds[1].revents().is_empty() {
            drain(wake);
        }
        let accept_tcp = tcp.is_some() && !fds[3].revents().is_empty();
        let ready: Vec<ClientId> = ids
            .iter()
            .zip(&fds[first..first + ids.len()])
            .filter(|(_, fd)| !fd.revents().is_empty())
            .map(|(id, _)| *id)
            .collect();
        drop(fds);

        if accept {
            self.accept();
        }
        if accept_tcp {
            self.accept_tcp();
        }
        for id in ready {
            self.read(id);
        }
        let running: Vec<Arc<OwnedFd>> = self.shootdowns.running_pidfds();
        if self.shootdowns.advance() {
            self.settle_shootdowns();
            let shootdowns = &self.shootdowns;
            self.sessions
                .settle_gone(|pidfd| shootdowns.finished(pidfd));
            self.trace_shot(&running);
        }
        self.kv_storage.reap();
        // The Transfer Server's tasks its lost connection left end once its process exited.
        let running = self.transfers.process.pid();
        self.transfers.process.reap();
        let lost = self.transfers.tasks.len();
        self.settle_lost_tasks();
        if running.is_some() && self.transfers.process.pid().is_none() {
            self.traced(|_| serde_json::json!({ "kind": "transfer_reaped" }));
        } else if self.transfers.tasks.len() < lost {
            self.traced(|_| serde_json::json!({ "kind": "tasks_settled" }));
        }
        self.start_children();
        self.step_directory();
        self.take_notices();
        self.settle_lost();
        self.send_events();
        self.serve_queues();
        self.flush_and_reap();
        Ok(())
    }

    /// Take every pending connection.
    fn accept(&mut self) {
        loop {
            let stream = match self.listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return,
                Err(error) => {
                    tracing::warn!(%error, "accepting a storage client failed");
                    return;
                }
            };
            match self.admit(stream) {
                Ok(client) => {
                    let id = self.next_client;
                    self.next_client += 1;
                    self.clients.insert(id, client);
                }
                Err(error) => tracing::warn!(%error, "a storage client could not be admitted"),
            }
        }
    }

    /// Take every pending connection from another host.
    fn accept_tcp(&mut self) {
        loop {
            let Some((listener, _)) = &self.tcp else {
                return;
            };
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return,
                Err(error) => {
                    tracing::warn!(%error, "accepting a remote storage client failed");
                    return;
                }
            };
            let connection = match Connection::new(stream) {
                Ok(connection) => connection,
                Err(error) => {
                    tracing::warn!(%error, "a remote storage client could not be admitted");
                    continue;
                }
            };
            let id = self.next_client;
            self.next_client += 1;
            self.clients.insert(
                id,
                Client {
                    connection,
                    pid: 0,
                    pidfd: None,
                    role: None,
                    version: 0,
                    child: None,
                    queue: VecDeque::new(),
                    held: false,
                    challenge: None,
                },
            );
        }
    }

    /// Starts each child whose start is due, and admits the server's end of its channel as that
    /// child's client: the connection only it speaks as its child on.
    fn start_children(&mut self) {
        let Some(program) = &self.program else {
            return;
        };
        let mut started = Vec::new();
        if let Some(child) = self.kv_storage.start_due(program) {
            started.push(child);
        }
        let process = &mut self.transfers.process;
        if let Some(child) = process.child()
            && let Some(connection) = process.start_due(program)
            && let (Some(pid), Some(pidfd)) = (process.pid(), process.pidfd())
        {
            started.push((child, connection, pid, Arc::clone(pidfd)));
        }
        for (child, connection, pid, pidfd) in started {
            let id = self.next_client;
            self.next_client += 1;
            self.clients.insert(
                id,
                Client {
                    connection,
                    pid: pid.cast_signed(),
                    pidfd: Some(pidfd),
                    role: None,
                    version: 0,
                    child: Some(child),
                    queue: VecDeque::new(),
                    held: false,
                    challenge: None,
                },
            );
        }
    }

    /// A connection's peer process, held by a pidfd so that its identity
    /// cannot be reused while the server refers to it.
    fn admit(&self, stream: UnixStream) -> io::Result<Client> {
        let credentials = rustix::net::sockopt::socket_peercred(&stream)?;
        let pid = credentials.pid;
        let pidfd = rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty())?;
        Ok(Client {
            connection: Connection::new(stream)?,
            pid: pid.as_raw_nonzero().get(),
            pidfd: Some(Arc::new(pidfd)),
            role: None,
            version: 0,
            child: None,
            queue: VecDeque::new(),
            held: false,
            challenge: None,
        })
    }

    /// Read what a client sent and queue its requests. A client whose
    /// connection closed has its received requests responded, then is
    /// disconnected.
    fn read(&mut self, id: ClientId) {
        let mut failed = false;
        let mut frames = Vec::new();
        if let Some(client) = self.clients.get_mut(&id) {
            loop {
                match client.connection.try_recv_with::<ClientMessage>() {
                    Ok(Some(frame)) => frames.push(frame),
                    Ok(None) => break,
                    Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                        tracing::warn!(pid = client.pid, %error, "a storage client sent an unreadable message");
                        failed = true;
                        break;
                    }
                    Err(error) => {
                        tracing::warn!(pid = client.pid, %error, "a storage client failed");
                        failed = true;
                        break;
                    }
                }
            }
        }
        for (message, descriptors) in frames {
            match message {
                ClientMessage::Hello(hello) => {
                    let answer = self.welcome(id, hello);
                    // A connection from another host refused at its hello is served no more.
                    failed |= matches!(
                        answer,
                        ServerMessage::Welcome(Welcome::Refused {
                            refusal: Refusal::Unproven { .. } | Refusal::Remote
                        })
                    );
                    if let Some(client) = self.clients.get_mut(&id) {
                        let _ = client.connection.send(&answer);
                    }
                    if self.kv_storage.client() == Some(id) {
                        self.offer_parts();
                        self.send_events();
                    }
                }
                ClientMessage::Proof(proof) => {
                    let welcome = self.proven(id, &proof);
                    failed |= matches!(welcome, Welcome::Refused { .. });
                    if let Some(client) = self.clients.get_mut(&id) {
                        let _ = client.connection.send(&ServerMessage::Welcome(welcome));
                    }
                }
                ClientMessage::Request {
                    id: request,
                    request: body,
                } => {
                    if let Some(client) = self.clients.get_mut(&id) {
                        client.queue.push_back((request, body, descriptors));
                    }
                }
            }
        }
        let closed = self
            .clients
            .get(&id)
            .is_some_and(|client| client.connection.is_closed());
        if closed && !failed {
            self.serve_queue(id);
        }
        if closed || failed {
            self.disconnect(id);
        }
    }

    /// Answer a client's hello: admit its role in the newest version of the protocol both speak,
    /// or refuse it; a connection from another host, which must prove its deployment's peer
    /// secret first, is challenged instead ([`peers`]).
    fn welcome(&mut self, id: ClientId, hello: Hello) -> ServerMessage {
        let refused = |refusal| ServerMessage::Welcome(Welcome::Refused { refusal });
        let version = match hello.agree(VERSIONS) {
            Ok(version) => version,
            Err(refusal) => return refused(refusal),
        };
        let secrets = self.sessions.secrets();
        let Some(client) = self.clients.get_mut(&id) else {
            return refused(Refusal::Repeated);
        };
        if client.role.is_some() || client.challenge.is_some() {
            return refused(Refusal::Repeated);
        }
        if client.pidfd.is_none() {
            // Another host: a head or a peer of one deployment, served once it proved the
            // deployment's peer secret.
            return match peers::Challenge::new(hello, version, &secrets) {
                Ok(challenge) => {
                    let nonce = challenge.nonce();
                    client.challenge = Some(challenge);
                    ServerMessage::Challenge { nonce }
                }
                Err(refusal) => {
                    tracing::warn!(%refusal, "refused a connection from another host");
                    refused(refusal)
                }
            };
        }
        ServerMessage::Welcome(self.admit_role(id, hello, version))
    }

    /// Answer the proof of a connection from another host that the server challenged: admit its
    /// hello's role once the proof is right under its deployment's peer secret, or refuse it.
    fn proven(&mut self, id: ClientId, proof: &::storage::protocol::Proof) -> Welcome {
        let secrets = self.sessions.secrets();
        let Some(challenge) = self
            .clients
            .get_mut(&id)
            .and_then(|client| client.challenge.take())
        else {
            return Welcome::Refused {
                refusal: Refusal::Unproven {
                    reason: "it sent a proof the server did not ask for".into(),
                },
            };
        };
        match challenge.proven(proof, &secrets) {
            Ok((hello, version)) => self.admit_role(id, hello, version),
            Err(refusal) => {
                tracing::warn!(%refusal, "refused a connection from another host");
                Welcome::Refused { refusal }
            }
        }
    }

    /// Admit a client's role, which its hello states, in `version`: a connection from another
    /// host only once it proved its deployment's peer secret.
    fn admit_role(&mut self, id: ClientId, hello: Hello, version: u32) -> Welcome {
        let refused = |refusal| Welcome::Refused { refusal };
        let Some(client) = self.clients.get_mut(&id) else {
            return refused(Refusal::Repeated);
        };
        let stated = match hello.role {
            Role::Connector => Some(Child::Connector),
            Role::Transfer => Some(Child::TransferServer),
            _ => None,
        };
        if let (Some(child), _) | (None, Some(child)) = (stated, client.child)
            && stated != client.child
        {
            return refused(Refusal::Child { child });
        }
        let pid = client.pid;
        let welcome = Welcome::of_version(&hello, version);
        client.version = version;
        client.role = Some(hello.role);
        match stated {
            Some(Child::Connector) => {
                self.kv_storage.connect(id);
                tracing::info!(pid, "the Mooncake connector connected");
            }
            Some(Child::TransferServer) => {
                self.transfers.client = Some(id);
                self.transfers.process.connected();
                tracing::info!(pid, "the Transfer Server connected");
                // Its own connections to other hosts prove the deployments' secrets.
                self.give_peer_secrets();
            }
            None => {}
        }
        self.trace_hello(id);
        welcome
    }

    /// Respond to every client's waiting requests that can be responded now.
    fn serve_queues(&mut self) {
        let ids: Vec<ClientId> = self.clients.keys().copied().collect();
        for id in ids {
            self.serve_queue(id);
        }
    }

    /// Respond to one client's waiting requests in order, until one waits.
    fn serve_queue(&mut self, id: ClientId) {
        loop {
            let Some(client) = self.clients.get_mut(&id) else {
                return;
            };
            if client.held {
                return;
            }
            let Some((request_id, request, descriptors)) = client.queue.pop_front() else {
                return;
            };
            let started = std::time::Instant::now();
            let first = self.next_storage;
            let result = self.handle(id, &request, descriptors);
            let handled = started.elapsed();
            if !matches!(result, Ok(Handling::Wait(_))) && self.trace.on() {
                let status = self.trace.status(&result);
                self.trace_request(id, &request, first, status);
            }
            match result {
                Ok(Handling::Response(reply, storages)) => {
                    self.respond(id, request_id, reply, &storages);
                    self.send_events();
                    let served = started.elapsed();
                    tracing::debug!(
                        request = <&str>::from(&request),
                        handled_us = u64::try_from(handled.as_micros()).unwrap_or(u64::MAX),
                        served_us = u64::try_from(served.as_micros()).unwrap_or(u64::MAX),
                        "a request held the server"
                    );
                }
                Ok(Handling::Descriptors(reply, descriptors)) => {
                    let borrowed: Vec<BorrowedFd<'_>> =
                        descriptors.iter().map(AsFd::as_fd).collect();
                    self.respond_with(id, request_id, reply, &borrowed);
                    self.send_events();
                }
                Ok(Handling::Exposing(exposing)) => {
                    self.begin_exposure(id, request_id, exposing);
                    self.send_events();
                }
                Ok(Handling::Landing(exposure)) => {
                    self.begin_landing(id, request_id, exposure);
                    self.send_events();
                }
                Ok(Handling::Moving {
                    deployment,
                    to_host,
                    items,
                }) => {
                    self.begin_move(id, request_id, deployment, to_host, items);
                    self.send_events();
                }
                Ok(Handling::Wait(victims)) => {
                    let status = self
                        .trace
                        .on()
                        .then(|| self.trace.status(&Ok(Handling::Wait(victims.clone()))));
                    for victim in victims {
                        let gpus = self.gpus_held_by(&victim.pidfd);
                        self.shootdowns
                            .start(victim.pid, Arc::clone(&victim.pidfd), gpus);
                    }
                    if let Some(status) = status {
                        self.trace_request(id, &request, first, status);
                    }
                    if let Some(client) = self.clients.get_mut(&id) {
                        client.queue.push_front((request_id, request, Vec::new()));
                    }
                    return;
                }
                Err((kind, message)) => {
                    self.respond(id, request_id, Response::Error { kind, message }, &[]);
                }
            }
        }
    }

    /// Send a reply with the descriptors of `storages`, in order.
    fn respond(&mut self, id: ClientId, request: u64, reply: Response, attachments: &[Attachment]) {
        let descriptors: Vec<BorrowedFd<'_>> = attachments
            .iter()
            .filter_map(|attachment| match attachment {
                Attachment::Storage(storage) => self
                    .storages
                    .get(storage)
                    .map(|entry| entry._descriptor.as_fd()),
            })
            .collect();
        send_reply(&mut self.clients, id, request, reply, &descriptors);
    }

    /// Send a reply with `descriptors`, in order.
    fn respond_with(
        &mut self,
        id: ClientId,
        request: u64,
        reply: Response,
        descriptors: &[BorrowedFd<'_>],
    ) {
        send_reply(&mut self.clients, id, request, reply, descriptors);
    }

    /// Handle one request. A request that needs previous writers shot down
    /// changes nothing and returns [`Handling::Wait`].
    fn handle(
        &mut self,
        id: ClientId,
        request: &Request,
        descriptors: Vec<OwnedFd>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let client = &self.clients[&id];
        let local = client.pidfd.is_some();
        let role = client
            .role
            .clone()
            .ok_or_else(|| invalid("a request precedes the client's hello"))?;
        match (request, role) {
            (Request::List, _) => Ok(Handling::Response(
                Response::Listing(self.listing()),
                Vec::new(),
            )),
            (Request::Status, _) => match &self.readiness {
                Some(readiness) => Ok(Handling::Response(
                    Response::Status(Box::new(readiness.clone())),
                    Vec::new(),
                )),
                None => Err(resource(io::Error::other("the server does not serve yet"))),
            },
            (Request::Claim { .. }, Role::Head { .. }) if !local => Err(invalid(
                "a deployment is claimed at its host's server, not from another host",
            )),
            (
                Request::Submit { .. }
                | Request::OpenSession { .. }
                | Request::CloseSession { .. }
                | Request::Cancel { .. }
                | Request::Throttle { .. },
                role,
            ) => self.transfer_request(id, request, &role),
            (
                Request::Measured { .. }
                | Request::Copied { .. }
                | Request::Registered { .. }
                | Request::Deregistered { .. },
                Role::Transfer,
            ) => self.transfer_report(request),
            (
                Request::Expose {
                    deployment,
                    ranges,
                    transport,
                    write,
                },
                role @ Role::Peer { .. },
            ) => {
                Self::peer_of(&role, deployment)?;
                self.expose(id, deployment, ranges, *transport, *write)
            }
            (Request::Unexpose { exposure, land }, Role::Peer { .. }) => {
                Ok(self.unexpose(id, *exposure, *land))
            }
            (Request::Peers { secret }, role) => self.admit_peers(id, &role, *secret),
            (Request::Finished { task, results }, Role::Connector) => {
                self.finished(*task, results);
                Ok(Handling::Response(Response::Finished, Vec::new()))
            }
            (
                Request::Open(open),
                Role::Head {
                    deployment,
                    epoch,
                    generation,
                    claim,
                },
            ) => {
                if !local {
                    return Err(invalid(
                        "a session is opened on the host: its queue pairs travel as descriptors",
                    ));
                }
                self.session_claim(&deployment, epoch, claim)?;
                self.sessions
                    .open_pool(id, (&deployment, epoch, generation), open)
            }
            (
                Request::Close,
                Role::Head {
                    deployment,
                    epoch,
                    generation,
                    ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session is closed on the host that opened it"));
                }
                self.sessions
                    .close_pool(id, (&deployment, epoch, generation))
            }
            (
                Request::PlaceRemote {
                    region,
                    memory,
                    part,
                    endpoint,
                    runs,
                    layout,
                },
                Role::Head {
                    deployment,
                    epoch,
                    claim,
                    ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.session_claim(&deployment, epoch, claim)?;
                self.sessions.place_remote(
                    id,
                    (&deployment, epoch),
                    (region, memory, *part),
                    (endpoint, layout.clone()),
                    runs,
                )
            }
            (
                Request::Grant {
                    region,
                    segment,
                    first,
                    units,
                },
                Role::Head {
                    deployment,
                    epoch,
                    claim,
                    ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.session_claim(&deployment, epoch, claim)?;
                self.sessions
                    .grant(id, (&deployment, epoch), region, *segment, (*first, *units))
            }
            (
                Request::Withdraw { region, segment },
                Role::Head {
                    deployment, epoch, ..
                },
            ) => {
                // A withdrawal only takes memory out of the session, so its opener makes one
                // under any claim: an engine whose epoch was retired withdraws its segments
                // before its ranks release them.
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.sessions
                    .withdraw(id, (&deployment, epoch), region, *segment)
            }
            (
                Request::Borrow {
                    deployment,
                    session,
                    owner,
                },
                role @ Role::Peer { .. },
            ) => {
                Self::peer_of(&role, deployment)?;
                self.sessions
                    .borrow_lend(id, deployment, (*session, *owner))
            }
            (
                Request::Return {
                    deployment,
                    session,
                    owner,
                },
                role @ Role::Peer { .. },
            ) => {
                Self::peer_of(&role, deployment)?;
                self.sessions
                    .return_lend(id, deployment, (*session, *owner))
            }
            (
                Request::Pages {
                    region,
                    part,
                    pages,
                    upload,
                },
                Role::Head { deployment, .. },
            ) => self.pages_for(id, &deployment, (region, *part), pages, *upload),
            (Request::Configure { settings }, Role::Operator) => self.configure(settings),
            (
                Request::Claim {
                    claimant,
                    scopes,
                    epoch,
                    retire,
                },
                Role::Head { deployment, .. },
            ) => {
                let (handling, rolled_back) =
                    self.claim(id, &deployment, (*claimant, scopes), *epoch, retire)?;
                for old in rolled_back {
                    self.sessions.roll_back(&deployment, old);
                }
                Ok(handling)
            }
            (Request::Publish { epochs }, Role::Head { deployment, .. }) => {
                let (handling, newly) = self.publish_epochs(id, &deployment, epochs)?;
                for epoch in newly {
                    self.sessions.commit_update(&deployment, epoch);
                }
                Ok(handling)
            }
            (Request::Unclaim { epoch, scopes }, Role::Head { deployment, .. }) => {
                self.unclaim(id, &deployment, *epoch, scopes)
            }
            (Request::KeepWeights { epochs, cache_keys }, Role::Head { deployment, .. }) => {
                self.keep_weights(id, &deployment, epochs, cache_keys)
            }
            (Request::Offload { epoch }, Role::Head { deployment, .. }) => {
                self.check_move(id, &deployment, *epoch, true)
            }
            (Request::Restore { epoch }, Role::Head { deployment, .. }) => {
                self.check_move(id, &deployment, *epoch, false)
            }
            (
                Request::Allocated {
                    request,
                    bytes,
                    failure,
                },
                Role::Transfer,
            ) => {
                let descriptor = descriptors.into_iter().next();
                self.allocated(*request, *bytes, failure.as_deref(), descriptor);
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            (Request::Usage { gpus }, role) => {
                let deployment = match &role {
                    Role::Head { deployment, .. } => Some(deployment.clone()),
                    Role::Worker { scope, .. } => Some(scope.deployment.clone()),
                    Role::Transfer | Role::Peer { .. } | Role::Operator | Role::Connector => None,
                };
                let quotas = self.quotas_of(gpus, deployment.as_deref());
                let tasks = deployment
                    .as_deref()
                    .map(|deployment| self.transfers.totals(deployment))
                    .unwrap_or_default();
                Ok(Handling::Response(
                    Response::Usage(Usage {
                        quotas,
                        host: self.host_storage().map_err(resource)?,
                        tasks,
                    }),
                    Vec::new(),
                ))
            }
            (Request::Quota { .. }, Role::Worker { scope, claim, .. })
                if !self.claimed_by(&scope.deployment, claim) =>
            {
                Err(stale_claim(client.pid, &scope))
            }
            (
                Request::Quota {
                    gpu,
                    total,
                    limit,
                    reservations,
                },
                Role::Worker { scope, epoch, .. },
            ) => self.reserve(
                id,
                quota::Reserver::Worker { scope, epoch },
                *gpu,
                *total,
                *limit,
                reservations,
            ),
            (
                Request::Quota {
                    gpu,
                    total,
                    reservations,
                    ..
                },
                Role::Transfer,
            ) => self.reserve(
                id,
                quota::Reserver::Transfer,
                *gpu,
                *total,
                None,
                reservations,
            ),
            (Request::Program { program }, Role::Head { .. }) => match program {
                None => Ok(Handling::Response(
                    Response::Programmed { start: None },
                    Vec::new(),
                )),
                Some(_) => Err(invalid(
                    "Storage Server executes no KV program packages",
                )),
            },
            (Request::ProgramRecords, Role::Head { .. }) => Ok(Handling::Response(
                Response::ProgramRecords {
                    records: Vec::new(),
                },
                Vec::new(),
            )),
            (Request::Spans { since }, Role::Head { .. }) => {
                let mut spans = service::span::spans(&service::span::records());
                spans.retain(|span| span.end >= *since);
                Ok(Handling::Response(Response::Spans { spans }, Vec::new()))
            }
            (
                Request::Holdings {
                    deployment,
                    node,
                    tiers,
                },
                role @ Role::Peer { .. },
            ) => {
                Self::peer_of(&role, deployment)?;
                self.directory
                    .record(deployment, node.clone(), Some(id), tiers.clone());
                Ok(Handling::Response(Response::Recorded, Vec::new()))
            }
            (Request::Hits { chains }, Role::Head { deployment, .. }) => {
                if !self.directory.has_leader() && self.directory.needs_local_refresh() {
                    match self.sessions.holdings() {
                        Ok(holdings) => self.directory.record_local(holdings),
                        Err(error) => {
                            tracing::warn!(%error, "the buffer pools' holdings are not read");
                        }
                    }
                }
                let shapes = self.sessions.deployment_shapes(&deployment);
                let hits = self.directory.hits(&deployment, chains, &shapes);
                Ok(Handling::Response(Response::Hits { hits }, Vec::new()))
            }
            (
                request,
                Role::Worker {
                    scope,
                    generation,
                    claim,
                    epoch,
                },
            ) => {
                let pidfd = client
                    .pidfd
                    .clone()
                    .ok_or_else(|| invalid("a worker connects on its host"))?;
                let holder = Holder {
                    client: Some(id),
                    pid: client.pid,
                    pidfd,
                    scope,
                    generation,
                    claim,
                    epoch,
                };
                match request {
                    Request::Retain { keys, at } => self.retain(&holder, keys, at),
                    Request::Get { keys, mode, at } => self.get(&holder, keys, *mode, at),
                    Request::Put { tensors, storages } => {
                        self.put(&holder, tensors, storages, descriptors)
                    }
                    Request::AllocateHost { key, name, bytes } => {
                        self.allocate_host(&holder, *key, name, *bytes)
                    }
                    Request::Promote { keys } => self.promote(&holder, keys),
                    Request::Release { keys } => self.release(&holder, keys),
                    Request::Place {
                        region,
                        memory,
                        part,
                        runs,
                        layout,
                    } => {
                        if !self.current(&holder) {
                            return Err(tensors::stale(&holder));
                        }
                        self.sessions.place(
                            &holder.scope.deployment,
                            (region, memory, *part),
                            runs,
                            layout.clone(),
                        )
                    }
                    Request::HostPart {
                        region,
                        part,
                        bytes,
                        numa_node,
                    } => self.host_part(&holder, (region, *part), *bytes, *numa_node),
                    _ => Err(invalid(&format!(
                        "{} is not a worker request",
                        <&str>::from(request)
                    ))),
                }
            }
            (request, role) => Err(invalid(&format!(
                "{} is not a request of {role:?}",
                <&str>::from(request)
            ))),
        }
    }

    /// Refuses a head's session request unless the head states `deployment`'s current claim and
    /// `epoch` is an epoch the claim holds. The token is the server's own, issued to the claim's
    /// holder, which passes it only to the processes it launches: a process that names the
    /// deployment in its hello without it opens, grows and places nothing of the deployment's
    /// buffer pool. The connection that passes this check at [`Request::Open`] owns the session
    /// from then on ([`sessions::Sessions::open_pool`]).
    fn session_claim(
        &self,
        deployment: &str,
        epoch: u64,
        claim: Option<Claim>,
    ) -> Result<(), (ErrorKind, String)> {
        let Some(claim) = claim else {
            return Err(invalid(&format!(
                "a head of {deployment} that states no claim reaches no session: a session \
                 opens only under the deployment's current claim"
            )));
        };
        let held = self
            .deployments
            .get(deployment)
            .is_some_and(|entry| entry.claim == claim && entry.epochs.contains(&epoch));
        if !held {
            return Err(invalid(&format!(
                "a head of epoch {epoch} of {deployment} states no current claim of the \
                 deployment that holds the epoch"
            )));
        }
        Ok(())
    }

    /// Whether `claim` is `deployment`'s current claim: a worker's request reaches the
    /// deployment's storage, its quota and its Transfer Server only under it.
    fn claimed_by(&self, deployment: &str, claim: Claim) -> bool {
        self.deployments
            .get(deployment)
            .is_some_and(|entry| entry.claim == claim)
    }

    /// The copies of `key` at the locations `at` selects.
    fn copies_of(&self, key: &Key, at: &[Location]) -> Vec<TensorId> {
        self.copies
            .get(key)
            .into_iter()
            .flatten()
            .filter(|location| selected(at, location))
            .map(|location| (*key, *location))
            .collect()
    }

    /// Resolves rank `rank`'s part of the host region `region` of `deployment` to its storage id
    /// and byte size for transfer span resolution.
    fn resolve_part_storage(
        &self,
        deployment: &str,
        region: &str,
        rank: u32,
    ) -> Option<(StorageId, u64)> {
        let storage = self.sessions.part_storage_id(deployment, region, rank)?;
        let entry = self.storages.get(&storage)?;
        Some((storage, entry.record.bytes))
    }

    /// Dispatches a Transfer Server progress or completion report to its owner and records
    /// completion in the server trace.
    fn on_transfer_progress(
        &mut self,
        task: u64,
        owner: transfers::Owner,
        bytes: u64,
        end: Option<TaskStatus>,
    ) {
        let finished = end.is_some();
        match (owner, end) {
            (transfers::Owner::Client(client), Some(status)) => {
                let ended = Event::TaskEnded {
                    task,
                    bytes,
                    status,
                };
                self.events.push((client, ended, Vec::new()));
            }
            (transfers::Owner::Client(client), None) => {
                self.events
                    .push((client, Event::TaskProgress { task, bytes }, Vec::new()));
            }
            (transfers::Owner::Move { number, index }, Some(status)) => {
                self.moved(number, index, &status);
            }
            (transfers::Owner::Pool { number }, Some(status)) => {
                if let TaskStatus::Failed { failure, message } = &status {
                    tracing::warn!(task, ?failure, %message, "a buffer pool's transfer task failed");
                }
                let pid = self.transfers.process.pid();
                self.sessions.transfer_ended(number, &status, pid);
            }
            (transfers::Owner::Move { .. } | transfers::Owner::Pool { .. }, None) => {}
        }
        if finished {
            self.traced(|_| serde_json::json!({ "kind": "task_end", "task": task }));
        }
    }

    /// Dispatches the failed end of a transfer task whose Transfer Server exited.
    fn on_transfer_lost_ended(
        &mut self,
        task: u64,
        owner: transfers::Owner,
        bytes: u64,
        failed: TaskStatus,
    ) {
        match owner {
            transfers::Owner::Client(client) => {
                self.events.push((
                    client,
                    Event::TaskEnded {
                        task,
                        bytes,
                        status: failed,
                    },
                    Vec::new(),
                ));
            }
            transfers::Owner::Move { number, index } => self.moved(number, index, &failed),
            transfers::Owner::Pool { number } => self.sessions.end_pool_task(number, false),
        }
    }

    /// See [`Request::HostPart`], from the worker `holder`.
    fn host_part(
        &mut self,
        holder: &Holder,
        (region, part): (&str, u32),
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.current(holder) {
            return Err(tensors::stale(holder));
        }
        let deployment = holder.scope.deployment.clone();
        let limit = match self
            .sessions
            .check_host_part(&deployment, (region, part), bytes)?
        {
            Ok((limit, storage)) => {
                return Ok(Handling::Response(
                    Response::HostPart { units: limit },
                    vec![Attachment::Storage(storage)],
                ));
            }
            Err(limit) => limit,
        };
        let total = u64::from(limit) * bytes;
        self.admit_host(total)?;
        let descriptor = memory::shared_memory("evoserve-host-region", total, numa_node, false)
            .map_err(resource)?;
        let storage = self.next_storage;
        self.next_storage += 1;
        self.storages.insert(
            storage,
            StorageEntry {
                record: StorageRecord {
                    location: Location::Host { numa_node },
                    bytes: total,
                    segment: None,
                    fabric: None,
                },
                _descriptor: descriptor,
                tensors: 0,
                exclusive_tensors: 0,
                moved_from: None,
                moving: false,
                part: true,
            },
        );
        self.sessions
            .insert_host_part(&deployment, (region, part), storage, bytes);
        self.offer_parts();
        tracing::info!(
            deployment,
            region,
            part,
            bytes = total,
            "created a part of a host region"
        );
        Ok(Handling::Response(
            Response::HostPart { units: limit },
            vec![Attachment::Storage(storage)],
        ))
    }

    /// Gives the connector every part of a host region it does not map yet.
    fn offer_parts(&mut self) {
        let Some(connector) = self.kv_storage.client() else {
            return;
        };
        let kv_storage = &mut self.kv_storage;
        let to_offer = self
            .sessions
            .unoffered_parts(|pool| kv_storage.mark_offered(pool));
        for (pool, shape, limit, storage) in to_offer {
            self.events.push((
                connector,
                Event::Pool {
                    pool,
                    shape,
                    slots: u64::from(limit),
                },
                vec![Attachment::Storage(storage)],
            ));
        }
    }

    /// See [`Request::Pages`], from the head `id` of `deployment`, which
    /// runs a task of its buffer pool on another host.
    fn pages_for(
        &mut self,
        id: ClientId,
        deployment: &str,
        (region, part): (&str, u32),
        pages: &[(Key, u32)],
        upload: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        if !self.kv_storage.is_connected() {
            return Err((
                ErrorKind::Unavailable,
                "no connector is connected".to_owned(),
            ));
        }
        let pool = self
            .sessions
            .pages_pool(deployment, (region, part), pages)?;
        self.offer_parts();
        let task = self.assign(Task {
            owner: kv_storage::Owner::Client(id),
            pool,
            pages: pages.to_vec(),
            upload,
        });
        Ok(Handling::Response(Response::Submitted { task }, Vec::new()))
    }

    /// Handles a closed connection's effect on open buffer pool sessions and peer borrows.
    fn sessions_client_gone(&mut self, id: ClientId, client: &Client) {
        match &client.role {
            Some(Role::Peer { .. }) => {
                // Its borrows are released only once what may still read their blocks is
                // revoked (`transfers`), never on the close alone.
                let asked = self.sessions.peer_gone(id);
                self.revoke(asked);
            }
            Some(Role::Head {
                deployment,
                epoch,
                generation,
                ..
            }) => {
                let engine = (deployment.clone(), *epoch, *generation);
                if let Some(pool) = self.sessions.opened_by(&engine, id) {
                    self.follow_engine(engine, pool, client);
                }
            }
            _ => {}
        }
    }

    /// Follows the processes of `engine`, whose main process's connection closed, until all exit
    /// and leave every GPU used by the epoch.
    fn follow_engine(
        &mut self,
        engine: sessions::Engine,
        pool: crate::buffer_pool::ClientId,
        opener: &Client,
    ) {
        let (deployment, epoch, generation) = &engine;
        let mut processes: Vec<(i32, Arc<OwnedFd>)> = Vec::new();
        if let Some(pidfd) = &opener.pidfd {
            processes.push((opener.pid, Arc::clone(pidfd)));
        }
        for client in self.clients.values() {
            if let (
                Some(Role::Worker {
                    scope,
                    epoch: of,
                    generation: launched,
                    ..
                }),
                Some(pidfd),
            ) = (&client.role, &client.pidfd)
                && scope.deployment == *deployment
                && of == epoch
                && launched == generation
            {
                processes.push((client.pid, Arc::clone(pidfd)));
            }
        }
        let mut gpus = BTreeSet::new();
        for tensor in self.tensors.values() {
            let of_engine = |holder: &Holder| {
                holder.scope.deployment == *deployment
                    && holder.epoch == *epoch
                    && holder.generation == *generation
            };
            let holders = tensor.writer.iter().chain(&tensor.standby);
            processes.extend(
                holders
                    .filter(|holder| of_engine(holder))
                    .map(|holder| (holder.pid, Arc::clone(&holder.pidfd))),
            );
            let retained = tensor.retainers.iter().any(|retainer| {
                retainer.scope.deployment == *deployment && retainer.epoch == *epoch
            });
            if retained
                && let Some(storage) = self.storages.get(&tensor.storage)
                && let Location::Device { gpu } = storage.record.location
            {
                gpus.insert(gpu);
            }
        }
        let mut followed: Vec<(i32, Arc<OwnedFd>)> = Vec::new();
        for (pid, pidfd) in processes {
            if !followed.iter().any(|(_, known)| Arc::ptr_eq(known, &pidfd)) {
                gpus.extend(self.gpus_held_by(&pidfd));
                followed.push((pid, pidfd));
            }
        }
        for (pid, pidfd) in &followed {
            let gpus = gpus.iter().copied().collect();
            self.shootdowns.follow(*pid, Arc::clone(pidfd), gpus);
        }
        let followed: Vec<Arc<OwnedFd>> = followed.into_iter().map(|(_, pidfd)| pidfd).collect();
        tracing::info!(
            deployment,
            epoch,
            generation,
            processes = followed.len(),
            "an engine's main process left; its session closes once its processes are out"
        );
        self.sessions.mark_engine_gone(engine, pool, followed);
    }

    /// Runs the notices of the buffer pool's thread and its remote helpers.
    fn take_notices(&mut self) {
        let notices = self.sessions.take_notices();
        for notice in notices {
            let connector_connected = self.kv_storage.is_connected();
            match self.sessions.prepare_notice(notice, connector_connected) {
                None => {}
                Some(sessions::Dispatch::CancelTransfer(number)) => {
                    self.cancel_pool_transfer(number);
                }
                Some(sessions::Dispatch::Pages {
                    number,
                    upload,
                    local,
                }) => {
                    self.offer_parts();
                    for (pool, pages, keys) in local {
                        self.assign(Task {
                            owner: kv_storage::Owner::Pool { number, keys },
                            pool,
                            pages,
                            upload,
                        });
                    }
                }
                Some(sessions::Dispatch::Transfer {
                    session,
                    number,
                    local,
                    remote,
                }) => {
                    let local_ok = match local {
                        Some(spans) => self
                            .submit_for(
                                transfers::Owner::Pool { number },
                                &session.0,
                                &spans,
                                Priority::Request,
                                None,
                            )
                            .map(|_| ())
                            .map_err(|(_, message)| message),
                        None => Ok(()),
                    };
                    let port = self.tcp.as_ref().map(|(_, address)| address.port());
                    self.sessions
                        .finish_transfer_start(session, number, local_ok, remote, port);
                }
            }
        }
    }

    /// Ends the lost tasks whose child process has exited: the pools' tasks and the connector
    /// tasks of heads of other hosts.
    fn settle_lost(&mut self) {
        self.sessions
            .settle_lost([self.transfers.process.pid(), self.kv_storage.pid()]);
        for (client, task, pages) in self.kv_storage.take_settled_lost() {
            let results = vec![false; pages];
            let event = Event::PagesMoved { task, results };
            self.events.push((client, event, Vec::new()));
        }
    }

    /// A client is gone: its role ends, but its access stays recorded until
    /// it is released or its process shot down, since the process may
    /// still map the storage.
    fn disconnect(&mut self, id: ClientId) {
        let Some(client) = self.clients.remove(&id) else {
            return;
        };
        self.directory.gone(id);
        let deployments = &self.deployments;
        self.quotas.disconnect(id, |deployment, epoch| {
            deployments
                .get(deployment)
                .is_some_and(|entry| entry.epochs.contains(&epoch))
        });
        match &client.role {
            Some(Role::Connector) if self.kv_storage.client() == Some(id) => self.connector_gone(),
            Some(Role::Transfer) if self.transfers.client == Some(id) => {
                self.transfer_server_gone();
                self.moves_lost_allocations();
            }
            _ => {}
        }
        self.sessions_client_gone(id, &client);
        self.transfer_client_gone(id);
        if let Some(Role::Head { deployment, .. }) = &client.role
            && let Some(entry) = self.deployments.get_mut(deployment)
            && entry.head == Some(id)
        {
            entry.head = None;
            tracing::info!(deployment, "the deployment's head disconnected");
        }
        for tensor in self.tensors.values_mut() {
            for holder in tensor.writer.iter_mut().chain(tensor.standby.iter_mut()) {
                if holder.client == Some(id) {
                    holder.client = None;
                }
            }
        }
        let role = match &client.role {
            Some(Role::Head { .. }) if client.pidfd.is_some() => "head",
            Some(Role::Worker { .. }) => "worker",
            Some(Role::Transfer) => "transfer",
            _ => "other",
        };
        if role != "other" {
            self.traced(|_| {
                serde_json::json!({ "kind": "disconnect", "client": trace::client(id), "role": role })
            });
        }
        self.send_events();
        client.connection.shutdown();
    }

    /// Write pending replies and drop closed clients.
    fn flush_and_reap(&mut self) {
        let mut gone = Vec::new();
        for (id, client) in &mut self.clients {
            if client.connection.try_flush().is_err() {
                gone.push(*id);
            }
        }
        for id in gone {
            self.disconnect(id);
        }
    }

    /// Send the events queued while handling requests.
    fn send_events(&mut self) {
        for (id, event, attachments) in std::mem::take(&mut self.events) {
            let descriptors: Vec<BorrowedFd<'_>> = attachments
                .iter()
                .filter_map(|attachment| match attachment {
                    Attachment::Storage(storage) => self
                        .storages
                        .get(storage)
                        .map(|entry| entry._descriptor.as_fd()),
                })
                .collect();
            let Some(client) = self.clients.get_mut(&id) else {
                continue;
            };
            if let Err(error) = client
                .connection
                .send_with(&ServerMessage::Event(event), &descriptors)
            {
                tracing::warn!(pid = client.pid, %error, "an event to a storage client failed");
            }
        }
    }

    /// Hand `task` to the connector; without one, the task fails at once.
    /// Returns the task's number.
    fn assign(&mut self, task: Task) -> u64 {
        match self.kv_storage.assign(task) {
            Ok((id, connector, event)) => {
                self.events.push((connector, event, Vec::new()));
                id
            }
            Err((id, task)) => {
                self.complete(id, task, &[]);
                id
            }
        }
    }

    /// The connector reported the results of `task`.
    fn finished(&mut self, task: u64, results: &[bool]) {
        let Some(entry) = self.kv_storage.finish(task) else {
            return;
        };
        self.complete(task, entry, results);
    }

    /// End `task`, numbered `id`, with the connector's `results`, one per
    /// page of the task; a page without a result failed.
    fn complete(&mut self, id: u64, task: Task, results: &[bool]) {
        let moved: Vec<bool> = (0..task.pages.len())
            .map(|index| results.get(index).copied().unwrap_or(false))
            .collect();
        match task.owner {
            kv_storage::Owner::Pool { number, keys } => {
                self.sessions.pool_pages_moved(number, &keys, &moved);
            }
            kv_storage::Owner::Client(client) => {
                let event = Event::PagesMoved {
                    task: id,
                    results: moved,
                };
                self.events.push((client, event, Vec::new()));
            }
        }
    }

    /// Reports this node's pages to the cluster directory once its period came.
    fn step_directory(&mut self) {
        self.directory.take_events();
        if !self.directory.due() {
            return;
        }
        // On a non-leader node, report holdings upstream to the leader every period. On the
        // leader / single-node server, only `Request::Hits` consumes the local view, so defer
        // reading `BufferPool::holdings` until `Request::Hits` arrives to avoid blocking the
        // buffer-pool thread during decode when no routing hits are queried.
        if !self.directory.has_leader() {
            self.directory.mark_local_stale();
            return;
        }
        match self.sessions.holdings() {
            Ok(holdings) => self.directory.report(holdings, &self.sessions.secrets()),
            Err(error) => tracing::warn!(%error, "the buffer pools' holdings are not read"),
        }
    }

    /// The connector's connection closed: its tasks are lost, and the next
    /// connector maps every pool again. Each ends as failed once the
    /// connector's process has exited, since it may move pages until then.
    fn connector_gone(&mut self) {
        tracing::warn!("the Mooncake connector disconnected");
        let disconnected = self.kv_storage.disconnect();
        for (number, pid) in disconnected.pool {
            self.sessions.pool_task_lost(number, pid);
        }
        for (client, task, pages) in disconnected.clients {
            let results = vec![false; pages];
            let event = Event::PagesMoved { task, results };
            self.events.push((client, event, Vec::new()));
        }
    }
}

/// Binds the TCP `endpoint` other hosts reach the server at (port 0 picks one).
pub(super) fn bind_tcp(endpoint: &Endpoint) -> io::Result<TcpListener> {
    match endpoint {
        Endpoint::Tcp { host, port } => TcpListener::bind((host.as_str(), *port)),
        Endpoint::Unix(_) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("other hosts reach a server over TCP, not at {endpoint}"),
        )),
    }
}

/// The readiness record of a server of this process on `socket`, accepting other hosts on
/// `peer`, serving with `settings`.
pub(super) fn readiness(
    socket: &Path,
    peer: Option<Endpoint>,
    settings: &::storage::Settings,
) -> ::storage::Readiness {
    service::Readiness::of_process(
        State::Serving,
        None,
        Endpoints {
            storage: Some(Endpoint::unix(socket)),
            peer,
            ..Endpoints::default()
        },
        settings.clone(),
    )
}

/// Send client `id` the reply to `request`, with `descriptors` in order.
fn send_reply(
    clients: &mut BTreeMap<ClientId, Client>,
    id: ClientId,
    request: u64,
    reply: Response,
    descriptors: &[BorrowedFd<'_>],
) {
    let Some(client) = clients.get_mut(&id) else {
        return;
    };
    let message = ServerMessage::Response {
        id: request,
        response: reply,
    };
    if let Err(error) = client.connection.send_with(&message, descriptors) {
        tracing::warn!(pid = client.pid, %error, "a reply to a storage client failed");
    }
}

/// Whether a request's locations `at` select `location`: every location
/// when it lists none.
fn selected(at: &[Location], location: &Location) -> bool {
    at.is_empty() || at.contains(location)
}

fn invalid(message: &str) -> (ErrorKind, String) {
    (ErrorKind::Invalid, message.to_owned())
}

/// The refusal of a request of process `pid` of `scope`, whose claim is not its deployment's
/// current one.
fn stale_claim(pid: i32, scope: &Scope) -> (ErrorKind, String) {
    (
        ErrorKind::Invalid,
        format!("process {pid} of {scope} belongs to a previous head of its deployment"),
    )
}

fn resource(error: io::Error) -> (ErrorKind, String) {
    (ErrorKind::Resource, error.to_string())
}

/// Read everything a wake descriptor holds.
fn drain(wake: BorrowedFd<'_>) {
    let mut buffer = [0_u8; 64];
    // SAFETY: a nonblocking read into a local buffer.
    while unsafe { libc::read(wake.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len()) } > 0 {}
}
