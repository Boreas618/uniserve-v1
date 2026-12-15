//! Transport listeners, connected clients, priority request queues, peer process-identity
//! tracking (`pidfd`), and outbound event buffering for the storage server.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io;
use std::net::TcpListener;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ::storage::protocol::{Child, Event, Request, Response, Role, ServerMessage};
use hlse_core::device_storage::DeviceStorage;
use service::{Connection, Endpoint};

use super::succession::MustBeEmpty;
use super::{StorageId, peers};
use crate::ClientId;

/// Outcome of serving one request from a client's high- or low-priority lane.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StepQueue {
    /// Served one request and the client can continue draining this lane.
    Continued,
    /// The lane had no ready request, or the client became `held` / `Wait`-blocked.
    Stopped,
}

/// A descriptor that travels with a reply or an event.
#[derive(Clone, Copy)]
pub(super) enum Attachment {
    Storage(StorageId),
}

pub(super) struct Client {
    pub(super) connection: Connection,
    /// The peer process of a connection on the host; 0 for a connection from another host.
    pub(super) pid: i32,
    /// The peer process, held so that its identity cannot be reused; `None` for a connection
    /// from another host, which may only make a head's transfer requests or a peer's requests.
    pub(super) pidfd: Option<Arc<OwnedFd>>,
    pub(super) role: Option<Role>,
    /// The version of the protocol the connection agreed on at its hello; 0 before it.
    pub(super) version: u32,
    /// The server's child whose channel the connection is, which alone speaks as that child.
    pub(super) child: Option<Child>,
    /// High-priority serving, completion, reclaim, and control-plane requests, served ahead of
    /// maintenance and inspection traffic.
    pub(super) high: VecDeque<(u64, Request, Vec<OwnedFd>)>,
    /// Low-priority maintenance, inspection, and background requests, served after all ready
    /// high-priority queues are drained.
    pub(super) low: VecDeque<(u64, Request, Vec<OwnedFd>)>,
    /// Whether a request taken from the queue waits for an asynchronous operation on a
    /// non-multiplexed client, holding its queue until that response is sent.
    pub(super) held: bool,
    /// For a connection from another host that said hello and has not proved its deployment's
    /// peer secret yet, the challenge its proof answers ([`peers`]).
    pub(super) challenge: Option<peers::Challenge>,
    /// Whether this local engine head explicitly opted into executing same-PID delegated
    /// [`Event::LocalCopy`] spans via [`Request::SetLocalCopy`].
    pub(super) local_copy_enabled: bool,
    /// A stop confirmation on a second connection can overtake an unacknowledged
    /// submission. Its original connection can still deliver that frame until it closes.
    pub(super) cancelled_tokens: BTreeSet<[u8; 16]>,
    /// Whether the connection gave its deployment's claim over to another connection
    /// (`Request::TakeClaim`): the server answers it nothing more and ends its sending side once
    /// every response and event it owed the connection was written, so the peer reads all of it
    /// before the end.
    pub(super) retiring: bool,
}

impl Client {
    pub(super) fn new(
        connection: Connection,
        pid: i32,
        pidfd: Option<Arc<OwnedFd>>,
        child: Option<Child>,
    ) -> Self {
        Self {
            connection,
            pid,
            pidfd,
            role: None,
            version: 0,
            child,
            high: VecDeque::new(),
            low: VecDeque::new(),
            held: false,
            challenge: None,
            local_copy_enabled: false,
            cancelled_tokens: BTreeSet::new(),
            retiring: false,
        }
    }

    pub(super) fn push_request(&mut self, id: u64, request: Request, descriptors: Vec<OwnedFd>) {
        if is_high_priority(&request) {
            self.high.push_back((id, request, descriptors));
        } else {
            self.low.push_back((id, request, descriptors));
        }
    }

    /// Multiplexed connections (`Transfer`, `Head`, `Worker`, `Peer`) tag every RPC with its own
    /// wire `request_id` and may submit concurrent requests or completions (`LocalCopyDone`,
    /// `Reclaimed`, `WindowEnd`, `Released`, `Allocated`, `Expose`, `Unexpose`, `Borrow`,
    /// `Return`) while another request on the same socket is suspended in `ReclaimQueue` or
    /// waiting on Transfer Server settlement.
    pub(super) fn is_multiplexed(&self) -> bool {
        matches!(
            self.role,
            Some(Role::Transfer | Role::Head { .. } | Role::Worker { .. } | Role::Peer { .. })
        )
    }
}

/// Classifies every protocol request into the high-priority serving/completion lane (`true`) or
/// the low-priority maintenance/inspection/background lane (`false`). Exhaustive by design so new
/// requests must declare their scheduling priority explicitly.
pub(super) fn is_high_priority(request: &Request) -> bool {
    match request {
        // Serving hot path, delegated copy/transfer/connector completions, reclaim progress,
        // resource releases, measurement windows, and live KV session/migration operations.
        Request::LocalCopyDone { .. }
        | Request::SetLocalCopy { .. }
        | Request::Reclaimed { .. }
        | Request::ReclaimFailed { .. }
        | Request::ReleasePlan { .. }
        | Request::CommandDone { .. }
        | Request::WindowBegin { .. }
        | Request::WindowEnd { .. }
        | Request::Allocated { .. }
        | Request::AllocatedBatch { .. }
        | Request::Released { .. }
        | Request::Copied { .. }
        | Request::Registered { .. }
        | Request::Deregistered { .. }
        | Request::Measured { .. }
        | Request::Finished { .. }
        | Request::Allocate { .. }
        | Request::AllocateBatch { .. }
        | Request::Put { .. }
        | Request::Get { .. }
        | Request::Grant { .. }
        | Request::Withdraw { .. }
        | Request::Segments { .. }
        | Request::Retain { .. }
        | Request::Release { .. }
        | Request::Promote { .. }
        | Request::Quota { .. }
        | Request::Usage { .. }
        | Request::RequestReclaim { .. }
        | Request::ExpirePending { .. }
        | Request::Open(_)
        | Request::Close
        | Request::Place { .. }
        | Request::PlaceRemote { .. }
        | Request::HostPart { .. }
        | Request::AttachHost(_)
        | Request::ReserveHost { .. }
        | Request::EndReservation { .. }
        | Request::DetachHost { .. }
        | Request::Borrow { .. }
        | Request::Follow { .. }
        | Request::Return { .. }
        | Request::Expose { .. }
        | Request::Unexpose { .. }
        | Request::WatchFabric { .. }
        | Request::FabricEvicted { .. }
        | Request::ConfirmStopped { .. }
        | Request::Pages { .. }
        | Request::Submit { .. }
        | Request::OpenSession { .. }
        | Request::CloseSession { .. }
        | Request::Cancel { .. }
        | Request::Claim { .. }
        | Request::Publish { .. }
        | Request::GiveUp { .. }
        | Request::TakeClaim { .. }
        | Request::Peers { .. } => true,
        // O(N) snapshots, status/telemetry polls, background weight
        // moves/derivations/cleanups, and admin/program configuration.
        Request::List
        | Request::Status
        | Request::Spans { .. }
        | Request::Weights { .. }
        | Request::PeerWeights { .. }
        | Request::Offload { .. }
        | Request::Restore { .. }
        | Request::Derive { .. }
        | Request::KeepWeights { .. }
        | Request::Unretain { .. }
        | Request::Unclaim { .. }
        | Request::Program { .. }
        | Request::ProgramRecords
        | Request::Throttle { .. }
        | Request::Configure { .. } => false,
    }
}

/// Owns the server's transport listeners, active client connections, peer process-identity
/// handles, queued outbound events, and low-priority scheduling cursor.
pub(super) struct Connections {
    pub(super) listener: UnixListener,
    /// The TCP listener other hosts reach the server through (heads, peers and other hosts'
    /// Transfer Servers), with the address it is bound to.
    pub(super) tcp: Option<(TcpListener, std::net::SocketAddr)>,
    pub(super) clients: BTreeMap<ClientId, Client>,
    pub(super) next_client: ClientId,
    /// The process behind each worker and local head the ledger may name, by its connection's
    /// number: kept while its connection is open or the ledger knows it, so that a fence or a
    /// follow reaches it after its connection closed.
    pub(super) peers: HashMap<ClientId, (i32, Arc<OwnedFd>)>,
    /// Events to send once the request being handled gets its response.
    pub(super) events: Vec<(ClientId, Event, Vec<Attachment>)>,
    /// Round-robin cursor over connected clients for the low-priority request lane so one client's
    /// maintenance burst cannot starve another's.
    pub(super) low_cursor: ClientId,
}

impl Connections {
    /// Initializes connection state on a newly bound Unix listening socket.
    pub(super) fn new(listener: UnixListener) -> io::Result<Self> {
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            tcp: None,
            clients: BTreeMap::new(),
            next_client: 1,
            peers: HashMap::new(),
            events: Vec::new(),
            low_cursor: 0,
        })
    }

    /// Reconstructs connection state restored across a live server switchover.
    pub(super) fn from_parts(
        listener: UnixListener,
        tcp: Option<(TcpListener, std::net::SocketAddr)>,
        clients: BTreeMap<ClientId, Client>,
        next_client: ClientId,
        peers: HashMap<ClientId, (i32, Arc<OwnedFd>)>,
    ) -> Self {
        Self {
            listener,
            tcp,
            clients,
            next_client,
            peers,
            events: Vec::new(),
            low_cursor: 0,
        }
    }

    /// The path the Unix listening socket is bound to.
    pub(super) fn socket(&self) -> io::Result<PathBuf> {
        self.listener
            .local_addr()?
            .as_pathname()
            .map(Path::to_path_buf)
            .ok_or_else(|| io::Error::other("the listening socket is bound to no path"))
    }

    /// Starts accepting remote TCP connections on `listener` and returns its bound endpoint.
    pub(super) fn listen_tcp(&mut self, listener: TcpListener) -> io::Result<Endpoint> {
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        self.tcp = Some((listener, address));
        Ok(Endpoint::tcp(address))
    }

    /// The bound TCP endpoint, if remote connections are enabled.
    pub(super) fn tcp_endpoint(&self) -> Option<Endpoint> {
        self.tcp
            .as_ref()
            .map(|(_, address)| Endpoint::tcp(*address))
    }

    /// The bound TCP port, if remote connections are enabled.
    pub(super) fn tcp_port(&self) -> Option<u16> {
        self.tcp.as_ref().map(|(_, address)| address.port())
    }

    /// Inserts a newly admitted client and returns its assigned [`ClientId`].
    pub(super) fn insert_client(&mut self, client: Client) -> ClientId {
        let id = self.next_client;
        self.next_client += 1;
        self.clients.insert(id, client);
        id
    }

    /// Accepts every pending local Unix socket connection.
    pub(super) fn accept(&mut self) {
        loop {
            let stream = match self.listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return,
                Err(error) => {
                    tracing::warn!(%error, "accepting a storage client failed");
                    return;
                }
            };
            match admit_unix(stream) {
                Ok(client) => {
                    self.insert_client(client);
                }
                Err(error) => tracing::warn!(%error, "a storage client could not be admitted"),
            }
        }
    }

    /// Accepts every pending remote TCP connection.
    pub(super) fn accept_tcp(&mut self) {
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
            self.insert_client(Client::new(connection, 0, None, None));
        }
    }

    /// The protocol version agreed on at `Hello` for `client`, or `0` if unknown / not connected.
    pub(super) fn version(&self, client: ClientId) -> u32 {
        self.clients.get(&client).map_or(0, |c| c.version)
    }

    /// Queues an outbound event for `client`.
    pub(super) fn push_event(
        &mut self,
        client: ClientId,
        event: Event,
        attachments: Vec<Attachment>,
    ) {
        self.events.push((client, event, attachments));
    }

    /// Queues an outbound [`Event::Reclaim`] for `(client, gpu)`, coalescing in place with any
    /// already-queued unsent [`Event::Reclaim`] for the same `(client, gpu)` in the current turn
    /// (stopping at any intervening [`Event::LiftReclaim`] for that GPU) so at most one reclaim
    /// notification is emitted per `(client, gpu)` per turn.
    pub(super) fn push_reclaim_event(&mut self, client: ClientId, gpu: [u8; 16], bytes: u64) {
        for (queued_client, event, _) in self.events.iter_mut().rev() {
            if *queued_client != client {
                continue;
            }
            match event {
                Event::Reclaim {
                    gpu: queued_gpu,
                    bytes: queued_bytes,
                } if *queued_gpu == gpu => {
                    *queued_bytes = (*queued_bytes).max(bytes);
                    return;
                }
                Event::LiftReclaim { gpu: queued_gpu } if *queued_gpu == gpu => break,
                _ => {}
            }
        }
        self.events
            .push((client, Event::Reclaim { gpu, bytes }, Vec::new()));
    }

    /// Clears `client.held` if `client` is still connected.
    pub(super) fn clear_held(&mut self, id: ClientId) {
        if let Some(client) = self.clients.get_mut(&id) {
            client.held = false;
        }
    }

    /// Sends client `id` the reply to `request`, carrying `descriptors` in order.
    pub(super) fn send_reply(
        &mut self,
        id: ClientId,
        request: u64,
        reply: Response,
        descriptors: &[BorrowedFd<'_>],
    ) {
        let Some(client) = self.clients.get_mut(&id) else {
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

    /// Flushes outbound buffers on all clients and returns IDs whose sockets errored. A retiring
    /// connection whose buffer emptied has its sending side ended: its peer reads what was sent
    /// and then the end, and closes it, which disconnects it here.
    pub(super) fn flush_failed(&mut self) -> Vec<ClientId> {
        let mut gone = Vec::new();
        for (id, client) in &mut self.clients {
            match client.connection.try_flush() {
                Err(_) => gone.push(*id),
                Ok(true) if client.retiring => {
                    client.retiring = false;
                    if rustix::net::shutdown(
                        std::os::fd::AsFd::as_fd(&client.connection),
                        rustix::net::Shutdown::Write,
                    )
                    .is_err()
                    {
                        gone.push(*id);
                    }
                }
                Ok(_) => {}
            }
        }
        gone
    }

    /// Retains only peer process handles still referenced by a live connection or the ledger.
    pub(super) fn prune_peers(&mut self, ledger: &DeviceStorage) {
        let clients = &self.clients;
        self.peers
            .retain(|id, _| clients.contains_key(id) || ledger.proc(*id).is_some());
    }
}

impl MustBeEmpty for Connections {
    /// Proves that every client queue, challenge, held request, outbound buffer, and event queue
    /// is empty so connections can checkpoint cleanly across a switchover boundary.
    fn is_empty(&self) -> bool {
        let Self {
            listener: _,
            tcp: _,
            clients,
            next_client: _,
            peers: _,
            events,
            low_cursor: _,
        } = self;
        events.is_empty()
            && clients.values().all(|client| {
                let Client {
                    connection,
                    pid: _,
                    pidfd: _,
                    role: _,
                    version: _,
                    child: _,
                    high,
                    low,
                    held,
                    challenge,
                    local_copy_enabled: _,
                    cancelled_tokens: _,
                    retiring,
                } = client;
                !*held
                    && !*retiring
                    && high.is_empty()
                    && low.is_empty()
                    && challenge.is_none()
                    && connection.can_checkpoint()
            })
    }
}

/// Atomically obtains a pidfd for the peer of `stream` via Linux's `SO_PEERPIDFD` socket option
/// (eliminating the `SO_PEERCRED` -> `pidfd_open` PID-reuse TOCTOU window), falling back to
/// `pidfd_open(pid)` only when the kernel reports `ENOPROTOOPT` / `EOPNOTSUPP`.
fn peer_pidfd(stream: &UnixStream, pid: rustix::process::Pid) -> io::Result<OwnedFd> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};

    let mut raw_fd: libc::c_int = -1;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: `raw_fd` and `len` are valid writable buffers matching `SO_PEERPIDFD`'s `int`
    // out-parameter contract. On success the kernel installs a fresh `O_CLOEXEC` pidfd in
    // `raw_fd` owned exclusively by this process.
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERPIDFD,
            (&raw mut raw_fd).cast(),
            &raw mut len,
        )
    };
    if rc == 0 && raw_fd >= 0 {
        // SAFETY: `getsockopt(SO_PEERPIDFD)` returned a valid newly opened file descriptor.
        return Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) });
    }
    let err = io::Error::last_os_error();
    if matches!(
        err.raw_os_error(),
        Some(libc::ENOPROTOOPT | libc::EOPNOTSUPP)
    ) {
        return rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty())
            .map_err(io::Error::from);
    }
    Err(err)
}

/// Admits a local Unix connection and pins its peer process via a pidfd so its identity cannot be
/// reused while the server refers to it.
pub(super) fn admit_unix(stream: UnixStream) -> io::Result<Client> {
    let credentials = rustix::net::sockopt::socket_peercred(&stream)?;
    let pid = credentials.pid;
    let pidfd = peer_pidfd(&stream, pid)?;
    Ok(Client::new(
        Connection::new(stream)?,
        pid.as_raw_nonzero().get(),
        Some(Arc::new(pidfd)),
        None,
    ))
}
