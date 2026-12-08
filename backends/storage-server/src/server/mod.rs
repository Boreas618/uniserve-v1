//! The storage server's single-threaded event loop, request dispatch, child coordination, and
//! serving lifecycle.

mod derives;
mod exposures;
mod holders;
mod kv_storage;
mod ledger;
mod moves;
mod peers;
mod quota;
mod reclaim;
mod serve;
mod sessions;
mod shoot;
mod succession;
mod tensors;
mod trace;
mod transfers;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io;
use std::net::TcpListener;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;

use rustix::event::{PollFd, PollFlags, poll};

use ::storage::protocol::{
    Allocation, Child, Claim, ClientMessage, ErrorKind, Event, Hello, Key, Location, Priority,
    Refusal, Request, Response, Role, ServerMessage, StorageRecord, TaskStatus, Usage, VERSIONS,
    Welcome,
};
use hlse_core::device_storage::{ProcIdentity, Refusal as LedgerRefusal};
use service::{Connection, Endpoint};

use crate::ClientId;
use crate::child::{Children, Program};
pub use crate::control::Control;
use crate::control::{bind_tcp, drain, invalid, readiness, resource, stale_claim};
use crate::{child, directory, memory};
use kv_storage::{KvStorage, Task};
use ledger::{Answer, Backing, DeviceStorage, GPUS, Input, Names, PARTS, refused};
pub use serve::{Handle, Rendering, Storage, list};
use shoot::ShootDowns;
pub use succession::{Succession, Switchover};

type StorageId = u64;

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
    /// High-priority serving, completion, reclaim, and control-plane requests, served ahead of
    /// maintenance and inspection traffic.
    high: VecDeque<(u64, Request, Vec<OwnedFd>)>,
    /// Low-priority maintenance, inspection, and background requests, served in bounded slices
    /// only after all ready high-priority queues are drained.
    low: VecDeque<(u64, Request, Vec<OwnedFd>)>,
    /// Whether a request taken from the queue waits for an asynchronous operation on a
    /// non-multiplexed client, holding its queue until that response is sent.
    held: bool,
    /// For a connection from another host that said hello and has not proved its deployment's
    /// peer secret yet, the challenge its proof answers ([`peers`]).
    challenge: Option<peers::Challenge>,
}

impl Client {
    fn new(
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
        }
    }

    fn push_request(&mut self, id: u64, request: Request, descriptors: Vec<OwnedFd>) {
        if is_high_priority(&request) {
            self.high.push_back((id, request, descriptors));
        } else {
            self.low.push_back((id, request, descriptors));
        }
    }

    fn queues_empty(&self) -> bool {
        self.high.is_empty() && self.low.is_empty()
    }

    /// Multiplexed connections (`Transfer`, `Head`, `Worker`) tag every RPC with its own wire
    /// `request_id` and may submit concurrent completions (`LocalCopyDone`, `Reclaimed`,
    /// `WindowEnd`, `Released`, `Allocated`) while another request on the same socket is suspended
    /// in `ReclaimQueue` or waiting on Transfer Server settlement.
    pub(super) fn is_multiplexed(&self) -> bool {
        matches!(
            self.role,
            Some(Role::Transfer | Role::Head { .. } | Role::Worker { .. })
        )
    }
}

/// Classifies every protocol request into the high-priority serving/completion lane (`true`) or
/// the low-priority maintenance/inspection/background lane (`false`). Exhaustive by design so new
/// requests must declare their scheduling priority explicitly.
fn is_high_priority(request: &Request) -> bool {
    match request {
        // Serving hot path, delegated copy/transfer/connector completions, reclaim progress,
        // resource releases, measurement windows, and live KV session/handoff operations.
        Request::LocalCopyDone { .. }
        | Request::Reclaimed { .. }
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
        | Request::Tail { .. }
        | Request::Retain { .. }
        | Request::Unretain { .. }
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
        | Request::DetachHost { .. }
        | Request::Borrow { .. }
        | Request::Return { .. }
        | Request::Expose { .. }
        | Request::Unexpose { .. }
        | Request::Pages { .. }
        | Request::Submit { .. }
        | Request::OpenSession { .. }
        | Request::CloseSession { .. }
        | Request::Cancel { .. }
        | Request::Claim { .. }
        | Request::Publish { .. }
        | Request::Peers { .. }
        | Request::Hits { .. } => true,
        // O(N) snapshots, status/telemetry polls, periodic directory reports, background weight
        // moves/derivations/cleanups, and admin/program configuration.
        Request::List
        | Request::Status
        | Request::Spans { .. }
        | Request::Holdings { .. }
        | Request::Weights { .. }
        | Request::PeerWeights { .. }
        | Request::Offload { .. }
        | Request::Restore { .. }
        | Request::Derive { .. }
        | Request::KeepWeights { .. }
        | Request::Unclaim { .. }
        | Request::Program { .. }
        | Request::ProgramRecords
        | Request::Throttle { .. }
        | Request::Configure { .. } => false,
    }
}

/// Maximum low-priority maintenance/inspection requests served per `Server::step` turn before
/// returning to `poll(2)` so newly arriving high-priority requests and buffer-pool notices preempt
/// maintenance bursts immediately.
const LOW_PRIORITY_SLICE: usize = 1;

/// Outcome of serving one request from a client's high- or low-priority lane.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StepQueue {
    /// Served one request and the client can continue draining this lane.
    Continued,
    /// The lane had no ready request, or the client became `held` / `Wait`-blocked.
    Stopped,
}

/// What handling a request came to.
enum Handling {
    Response(Response, Vec<Attachment>),
    /// The request waits for the fences the ledger started, or that run already, to end: it is
    /// taken again once one ends.
    Wait,
    /// The request is responded later, once what it started ends (a device allocation, a weight
    /// move): its client's queue is held meanwhile.
    Held,
    /// A peer's exposure, checked and resolved, responded once the Transfer
    /// Server placed its ranges.
    Exposing(transfers::Exposing),
    /// The end of a peer's written exposure by this number, responded once the Transfer Server
    /// copied its places into its ranges.
    Landing(u64),
    /// A response whose descriptors travel with it and are not the
    /// server's to keep: the queue pairs of a session.
    Descriptors(Response, Vec<OwnedFd>),
}

impl Handling {
    fn ok(response: Response) -> Self {
        Self::Response(response, Vec::new())
    }
}

/// A descriptor that travels with a reply or an event.
#[derive(Clone, Copy)]
enum Attachment {
    Storage(StorageId),
}

/// An in-flight same-PID device-to-device buffer-pool import delegated to the importing engine
/// head ([`Event::LocalCopy`]), retained until [`Request::LocalCopyDone`] or head disconnect so
/// fallback to the Transfer Server or clean failure always settles the pool task.
struct PendingLocalCopy {
    head: ClientId,
    session: (String, u64),
    spans: Vec<::storage::protocol::Span>,
}

/// The server's state and its listening socket.
pub struct Server {
    listener: UnixListener,
    /// The TCP listener other hosts reach the server through (heads, peers
    /// and other hosts' Transfer Servers), with the address it is bound to.
    tcp: Option<(TcpListener, std::net::SocketAddr)>,
    clients: BTreeMap<ClientId, Client>,
    next_client: ClientId,
    /// The descriptor of every storage the server holds, with its record: the ledger's
    /// storages by the ledger's numbers, and the parts of host regions from [`PARTS`] on.
    storages: HashMap<StorageId, Backing>,
    /// The number the next part of a host region takes.
    next_part: StorageId,
    /// The only record of the storage the server retains, its claims, epochs, writers, quotas,
    /// weight moves and session authority ([`ledger`]).
    ledger: DeviceStorage,
    /// Monotonic counter incremented on every ledger, storage-table, or GPU-total mutation so a
    /// handover's pre-copied ledger snapshot stays valid across the boundary without re-encoding.
    ledger_version: u64,
    /// What the ledger's numbers of deployments, scopes, locations and claimants stand for.
    names: Names,
    /// The storage part of every quota, kept as the ledger's storages change ([`quota::Tally`]).
    tally: quota::Tally,
    /// The process behind each worker and local head the ledger may name, by its connection's
    /// number: kept while its connection is open or the ledger knows it, so that a fence or a
    /// follow reaches it after its connection closed.
    peers: HashMap<ClientId, (i32, Arc<OwnedFd>)>,
    /// The allocations the Transfer Server makes for the ledger, by the ledger's storage number.
    allocating: BTreeMap<StorageId, tensors::Pending>,
    /// Each GPU's total storage, as the last process that reserved on it stated it.
    totals: BTreeMap<[u8; 16], u64>,
    /// Non-blocking per-GPU reclaim queue, FIFO pending admissions, and serial device windows.
    reclaim: reclaim::Coordinator,
    shootdowns: ShootDowns,
    /// What the server serves with, which it goes on serving with across an exec unless the
    /// exec names other settings.
    settings: ::storage::Settings,
    kv_storage: KvStorage,
    transfers: transfers::Transfers,
    /// The epochs' weights moving between GPUs and host storage.
    moves: moves::Moves,
    derives: derives::Derives,
    /// Helper threads reading another host's retained weights (`Request::PeerWeights`).
    peer_weights: usize,
    /// Events to send once the request being handled gets its response.
    events: Vec<(ClientId, Event, Vec<Attachment>)>,
    /// The executable the server runs its children from; `None` for a server that runs
    /// none.
    program: Option<Program>,
    /// A switchover of the server to a successor process under way ([`succession`]).
    switching: Option<succession::Switching>,
    /// Same-PID local device-to-device buffer-pool imports delegated directly to the importing
    /// engine head (`Event::LocalCopy`), keyed by pool task `number`.
    local_copies: BTreeMap<u64, PendingLocalCopy>,
    /// Delegated local copies whose engine head requested Transfer Server fallback while the
    /// Transfer Server was still starting up.
    fallback_local_copies: Vec<((String, u64), u64, Vec<::storage::protocol::Span>)>,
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
    /// The node the server serves, by its name in the deployment (an entry of its `hosts`, or
    /// this host's name for a deployment of one node): the cluster directory knows the node's
    /// reports by it, and the node's buffer-pool traces are recorded under it.
    node: String,
    /// Round-robin cursor over connected clients for the low-priority request lane so one client's
    /// maintenance burst cannot starve another's.
    low_cursor: ClientId,
    /// True when the previous `serve_queues` turn stopped after serving a bounded low-priority
    /// slice while additional unblocked low-priority requests remain queued; triggers a zero-wait
    /// `poll(2)` pass so newly arrived high-priority frames and notices preempt them immediately.
    pending_low_slice: bool,
}

impl Server {
    /// Serve the node `node` on `listener`, which the caller bound with mode 0600, with
    /// `settings`, running `children` when given.
    ///
    /// # Errors
    ///
    /// Fails when the listener cannot be made non-blocking or the buffer pools' thread cannot
    /// start.
    pub fn new(
        listener: UnixListener,
        node: String,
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
            next_part: PARTS,
            // The location numbers below `GPUS` are the GPUs the quotas hold on, each given to
            // a GPU's UUID as the server first sees it.
            ledger: DeviceStorage::new((0..GPUS).collect()),
            ledger_version: 0,
            names: Names::default(),
            tally: quota::Tally::default(),
            peers: HashMap::new(),
            allocating: BTreeMap::new(),
            totals: BTreeMap::new(),
            reclaim: reclaim::Coordinator::new()?,
            shootdowns: ShootDowns::new(settings.server.shoot_down())?,
            kv_storage: KvStorage::new(connector),
            transfers: transfers::Transfers::new(transfer),
            program,
            moves: moves::Moves::default(),
            derives: derives::Derives::default(),
            peer_weights: 0,
            events: Vec::new(),
            switching: None,
            local_copies: BTreeMap::new(),
            fallback_local_copies: Vec::new(),
            sessions: sessions::Sessions::new(&settings.server)?,
            readiness: None,
            directory: directory::Directory::new(node.clone(), &settings)?,
            trace: trace::Trace::open(settings.server.server_trace.as_deref()),
            settings,
            node,
            low_cursor: 0,
            pending_low_slice: false,
        };
        server.count_all();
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

    /// From now on, records the trace of every buffer pool's inputs in the node's directory
    /// under `trace` (`buffer_pool::trace::node_directory`; the architecture documentation;
    /// `buffer_pool::replay` replays it and checks the pool's tables after every input).
    pub fn watch_pools(&mut self, trace: Option<std::path::PathBuf>) {
        let trace = trace
            .map(|directory| crate::buffer_pool::trace::node_directory(&directory, &self.node));
        self.sessions.watch_pools(trace);
    }

    /// Releases the server's listeners and trace synchronously after a completed switchover, then
    /// drops the large storage descriptor table and ledger off the critical path so the caller's
    /// switchover boundary does not block on tens of thousands of `close(2)` calls.
    pub(super) fn drop_after_switchover(self) {
        let Self {
            listener,
            tcp,
            clients,
            storages,
            ledger,
            names,
            tally,
            peers,
            allocating,
            totals,
            reclaim,
            shootdowns,
            kv_storage,
            transfers,
            moves,
            derives,
            events,
            switching,
            local_copies,
            fallback_local_copies,
            sessions,
            directory,
            trace,
            ..
        } = self;
        drop((
            listener,
            tcp,
            clients,
            peers,
            allocating,
            totals,
            reclaim,
            shootdowns,
            kv_storage,
            moves,
            derives,
            events,
            switching,
            local_copies,
            fallback_local_copies,
            directory,
            trace,
        ));
        let heavy = (storages, ledger, names, tally, sessions, transfers);
        let _ = std::thread::Builder::new()
            .name("storage-retire".into())
            .spawn(move || drop(heavy));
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

    /// Serve, holding the listening socket's `lock`, until `control` asks the server to stop,
    /// returning `false`, or until a switchover it asked for left the server to its successor,
    /// returning `true`: the server then holds nothing it may act on, and the caller lets it go
    /// with the lock, without the socket's cleanup ([`SocketLock::disarm`]).
    ///
    /// # Errors
    ///
    /// Fails when the wait fails, the buffer pools' thread ended, or the successor did not
    /// answer a boundary that left ([`succession`]).
    pub fn run(&mut self, control: &Control, lock: &service::host::SocketLock) -> io::Result<bool> {
        platform::set_slow_op_sink(service::warn_slow_op);
        while !control.stopping() {
            if control.child_restarts_suppressed() {
                self.kv_storage.suppress_restarts();
                self.transfers.process.suppress_restarts();
            }
            if let Some(switchover) = control.switchover() {
                self.begin_switchover(switchover);
            }
            if let Some(predecessor) = control.rebinding() {
                self.rebind(predecessor)?;
            }
            if let Some(outcome) = self.step_switchover(lock)? {
                self.retire()?;
                // The success is told once the server let go of everything: its owner then
                // knows the thread ends without acting on anything ([`Control::switched`]).
                control.switchover_done();
                let _ = outcome.send(Ok(()));
                return Ok(true);
            }
            self.turn(control.wake())?;
        }
        // The state the server stops with, after the last input its ledger took.
        self.traced(|_| serde_json::json!({ "kind": "stop" }));
        Ok(false)
    }

    /// One wait and the work it makes ready.
    fn turn(&mut self, wake: BorrowedFd<'_>) -> io::Result<()> {
        let pause_clients = self
            .switching
            .as_ref()
            .is_some_and(succession::Switching::pause_client_intake);
        let ids: Vec<ClientId> = self.clients.keys().copied().collect();
        let pidfds = self.shootdowns.pending_pidfds();
        // The buffer pool's thread's notices.
        let notices = self.sessions.wake();
        let mut fds = Vec::with_capacity(4 + ids.len() + pidfds.len());
        let wake_idx = fds.len();
        fds.push(PollFd::new(&wake, PollFlags::IN));
        fds.push(PollFd::new(&notices, PollFlags::IN));
        let accept_idx = (!pause_clients).then(|| {
            let idx = fds.len();
            fds.push(PollFd::new(&self.listener, PollFlags::IN));
            idx
        });
        let tcp_idx = (!pause_clients)
            .then(|| {
                self.tcp.as_ref().map(|(listener, _)| {
                    let idx = fds.len();
                    fds.push(PollFd::new(listener, PollFlags::IN));
                    idx
                })
            })
            .flatten();
        let mut polled_clients = Vec::with_capacity(ids.len());
        for id in &ids {
            let client = &self.clients[id];
            let mut flags = PollFlags::empty();
            if !pause_clients || client.child.is_some() {
                flags |= PollFlags::IN;
            }
            if client.connection.wants_write() {
                flags |= PollFlags::OUT;
            }
            if !flags.is_empty() {
                let idx = fds.len();
                fds.push(PollFd::new(&client.connection, flags));
                polled_clients.push((*id, idx));
            }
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
        // Pending admission/reclaim deadline timer.
        if let Some(timer) = self.reclaim.timer() {
            fds.push(PollFd::from_borrowed_fd(timer, PollFlags::IN));
        }
        // The directory's period and the master's events.
        for descriptor in self.directory.descriptors() {
            fds.push(PollFd::from_borrowed_fd(descriptor, PollFlags::IN));
        }
        // Replies from a switchover's successor wake the main loop without waiting for `STEP`.
        if let Some(switching) = &self.switching {
            fds.push(PollFd::from_borrowed_fd(switching.link_fd(), PollFlags::IN));
        }
        // Every wait is a descriptor's: the loop sleeps until one is ready, runs a zero-wait poll
        // when unblocked low-priority work was deferred behind a slice bound (so newly arrived
        // high-priority frames and pool notices still preempt immediately), or sleeps until a
        // switchover's next step is due.
        let pending_low = std::mem::take(&mut self.pending_low_slice);
        let step = if pending_low {
            Some(rustix::time::Timespec {
                tv_sec: 0,
                tv_nsec: 0,
            })
        } else {
            self.switching.as_ref().map(|switching| {
                let wait = switching.wait();
                rustix::time::Timespec {
                    tv_sec: wait.as_secs().try_into().unwrap_or(i64::MAX),
                    tv_nsec: i64::from(wait.subsec_nanos()),
                }
            })
        };
        match poll(&mut fds, step.as_ref()) {
            Ok(_) | Err(rustix::io::Errno::INTR) => {}
            Err(error) => return Err(error.into()),
        }
        if !fds[wake_idx].revents().is_empty() {
            drain(wake);
        }
        let accept = accept_idx.is_some_and(|idx| !fds[idx].revents().is_empty());
        let accept_tcp = tcp_idx.is_some_and(|idx| !fds[idx].revents().is_empty());
        let ready: Vec<ClientId> = polled_clients
            .into_iter()
            .filter(|(_, idx)| !fds[*idx].revents().is_empty())
            .map(|(id, _)| id)
            .collect();
        drop(fds);

        let ready_count = ready.len();
        let wall_start = std::time::Instant::now();
        let cpu_start = service::thread_cpu_us();

        if accept {
            self.accept();
        }
        if accept_tcp {
            self.accept_tcp();
        }
        for id in ready {
            if !pause_clients
                || self
                    .clients
                    .get(&id)
                    .is_some_and(|client| client.child.is_some())
            {
                self.read(id);
            }
        }
        let ended = self.shootdowns.advance();
        if !ended.is_empty() {
            self.settle_shootdowns(ended);
            self.prune();
            self.on_any_gpu_space_freed();
        }
        self.step_reclaim_timer();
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
        self.drain_pending_pool_transfers();
        self.settle_lost();
        self.drain_freed_gpus();
        self.send_events();
        self.serve_queues();
        // Keep draining freed GPUs, serializing newly generated events (such as `Event::Reclaim` /
        // `Event::LiftReclaim` emitted by `drain_freed_gpus` or client disconnect), and flushing
        // sockets until quiescent so `poll()` never sleeps with unsent events buffered in memory.
        loop {
            self.drain_freed_gpus();
            self.send_events();
            self.flush_and_reap();
            if self.reclaim.has_freed_gpus()
                || !self.events.is_empty()
                || self.transfers.has_unsent_releases()
            {
                continue;
            }
            break;
        }
        let wall_us = u64::try_from(wall_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        if wall_us >= service::loop_stall_threshold_us() {
            let cpu_us = service::thread_cpu_us().saturating_sub(cpu_start);
            service::warn_slow_loop(
                "storage-server",
                "turn",
                wall_us,
                cpu_us,
                format_args!("clients={} ready={ready_count}", self.clients.len()),
            );
        }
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
            self.clients
                .insert(id, Client::new(connection, 0, None, None));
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
                Client::new(connection, pid.cast_signed(), Some(pidfd), Some(child)),
            );
        }
    }

    /// A connection's peer process, held by a pidfd so that its identity
    /// cannot be reused while the server refers to it.
    fn admit(&self, stream: UnixStream) -> io::Result<Client> {
        let credentials = rustix::net::sockopt::socket_peercred(&stream)?;
        let pid = credentials.pid;
        let pidfd = rustix::process::pidfd_open(pid, rustix::process::PidfdFlags::empty())?;
        Ok(Client::new(
            Connection::new(stream)?,
            pid.as_raw_nonzero().get(),
            Some(Arc::new(pidfd)),
            None,
        ))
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
                        client.push_request(request, body, descriptors);
                    }
                }
            }
        }
        let closed = self
            .clients
            .get(&id)
            .is_some_and(|client| client.connection.is_closed());
        if closed && !failed {
            self.serve_closing_queue(id);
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
        let pidfd = client.pidfd.clone();
        let welcome = Welcome::of_version(&hello, version);
        client.version = version;
        client.role = Some(hello.role.clone());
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
        if let Some(pidfd) = pidfd {
            self.enter_ledger(id, &hello.role, (pid, pidfd));
        }
        welcome
    }

    /// A local client's hello as the ledger states it: a worker is launched under the claim
    /// token it states and connects; a head connects as a head of its deployment. Either is
    /// followed by its pidfd from then on, which a fence or a session's follow reaches.
    fn enter_ledger(&mut self, id: ClientId, role: &Role, (pid, pidfd): (i32, Arc<OwnedFd>)) {
        match role {
            Role::Worker {
                scope,
                generation,
                claim,
                epoch,
            } => {
                self.peers.insert(id, (pid, pidfd));
                let identity = ProcIdentity {
                    deployment: self.names.deployment_id(&scope.deployment),
                    scope: self.names.scope_id(scope),
                    generation: *generation,
                };
                self.report(Input::LaunchProc {
                    proc_id: id,
                    identity,
                    epoch: *epoch,
                    token: Some(ledger::token(*claim)),
                });
                self.report(Input::ConnectProc { proc_id: id });
                self.reclaim_proc_connected(id, identity.deployment, *epoch, false);
            }
            Role::Head {
                deployment, epoch, ..
            } => {
                self.peers.insert(id, (pid, pidfd));
                let dep_id = self.names.deployment_id(deployment);
                self.report(Input::HeadConnect {
                    head: id,
                    deployment: dep_id,
                });
                // Register all local heads as live `ReclaimQueue` requesters (so daemon
                // `Request::Restore` can suspend and trigger reclaim), while only engine heads
                // (`epoch > 0`) are recorded as reclaimable targets.
                self.reclaim_proc_connected(id, dep_id, *epoch, *epoch > 0);
            }
            Role::Connector | Role::Transfer | Role::Peer { .. } | Role::Operator => {}
        }
    }

    /// Respond to waiting requests with strict two-lane priority: drain every ready high-priority
    /// request across all clients first, then serve at most [`LOW_PRIORITY_SLICE`] ready
    /// low-priority request in round-robin order before returning to `poll(2)`.
    fn serve_queues(&mut self) {
        self.serve_high_queues();

        let ids: Vec<ClientId> = self.clients.keys().copied().collect();
        if ids.is_empty() {
            self.pending_low_slice = false;
            return;
        }
        let start = ids.iter().position(|&id| id > self.low_cursor).unwrap_or(0);
        let mut low_served = 0_usize;
        let mut waited_clients = Vec::new();
        for offset in 0..ids.len() {
            if low_served >= LOW_PRIORITY_SLICE {
                break;
            }
            let id = ids[(start + offset) % ids.len()];
            match self.serve_one(id, false) {
                StepQueue::Continued => {
                    self.low_cursor = id;
                    low_served += 1;
                    // Re-drain any high-priority work unblocked while handling this low slice.
                    self.serve_high_queues();
                }
                StepQueue::Stopped => {
                    if self
                        .clients
                        .get(&id)
                        .is_some_and(|client| !client.held && !client.low.is_empty())
                    {
                        waited_clients.push(id);
                    }
                }
            }
        }
        self.pending_low_slice = self.clients.iter().any(|(&id, client)| {
            !client.held && !client.low.is_empty() && !waited_clients.contains(&id)
        });
    }

    /// Drain every ready high-priority request across all clients.
    fn serve_high_queues(&mut self) {
        let ids: Vec<ClientId> = self.clients.keys().copied().collect();
        for id in ids {
            while self.serve_one(id, true) == StepQueue::Continued {}
        }
    }

    /// Drain every ready high-priority request of client `id`, and schedule a zero-wait follow-up
    /// turn if unblocked low-priority work remains queued on `id`.
    fn serve_queue(&mut self, id: ClientId) {
        while self.serve_one(id, true) == StepQueue::Continued {}
        if self
            .clients
            .get(&id)
            .is_some_and(|client| !client.held && !client.low.is_empty())
        {
            self.pending_low_slice = true;
        }
    }

    /// Drain all remaining high- and low-priority requests of a closing client before disconnect.
    fn serve_closing_queue(&mut self, id: ClientId) {
        while self.serve_one(id, true) == StepQueue::Continued {}
        while self.serve_one(id, false) == StepQueue::Continued {}
    }

    /// Serve at most one request from client `id`'s high-priority (`high = true`) or low-priority
    /// (`high = false`) lane.
    fn serve_one(&mut self, id: ClientId, high: bool) -> StepQueue {
        let Some(client) = self.clients.get_mut(&id) else {
            return StepQueue::Stopped;
        };
        if client.held {
            return StepQueue::Stopped;
        }
        let queued = if high {
            client.high.pop_front()
        } else {
            client.low.pop_front()
        };
        let Some((request_id, request, descriptors)) = queued else {
            return StepQueue::Stopped;
        };
        let started = std::time::Instant::now();
        // The storages this request frees are collected apart from those of a request whose
        // handling serves this one's queue (a device allocation's end serves the worker's).
        let outer = self.transfers.freeing.replace(Vec::new());
        let result = self.handle((id, request_id), &request, descriptors);
        let freeing = std::mem::replace(&mut self.transfers.freeing, outer).unwrap_or_default();
        let handled = started.elapsed();
        if self.trace.on() {
            let status = self.trace.status(&result);
            self.trace_request(id, &request, status);
        }
        match result {
            // A request that freed storage whose creating handle the Transfer Server holds is
            // responded once that storage left its GPU. The Transfer Server's own reports
            // are never held: its report of the release would queue behind them.
            Ok(Handling::Response(reply, storages))
                if !freeing.is_empty() && self.transfers.client != Some(id) =>
            {
                self.respond_once_released((id, request_id), (reply, storages), freeing);
                self.send_events();
                let multiplexed = self.clients.get(&id).is_some_and(Client::is_multiplexed);
                if multiplexed {
                    StepQueue::Continued
                } else {
                    StepQueue::Stopped
                }
            }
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
                StepQueue::Continued
            }
            Ok(Handling::Descriptors(reply, descriptors)) => {
                let borrowed: Vec<BorrowedFd<'_>> = descriptors.iter().map(AsFd::as_fd).collect();
                send_reply(&mut self.clients, id, request_id, reply, &borrowed);
                self.send_events();
                StepQueue::Continued
            }
            Ok(Handling::Exposing(exposing)) => {
                self.begin_exposure(id, request_id, exposing);
                self.send_events();
                StepQueue::Stopped
            }
            Ok(Handling::Landing(exposure)) => {
                self.begin_landing(id, request_id, exposure);
                self.send_events();
                StepQueue::Stopped
            }
            Ok(Handling::Held) => {
                // Multiplexed connections (`Transfer`, `Head`, `Worker`) tag each RPC with its own
                // `request_id`: never head-of-line block their queue when one request suspends in
                // `ReclaimQueue` or awaits Transfer Server work, or concurrent `LocalCopyDone`/
                // `Reclaimed`/`WindowEnd`/`Released`/`Allocated` reports would stall behind it.
                let multiplexed = self.clients.get(&id).is_some_and(Client::is_multiplexed);
                if !multiplexed && let Some(client) = self.clients.get_mut(&id) {
                    client.held = true;
                }
                self.send_events();
                if multiplexed {
                    StepQueue::Continued
                } else {
                    StepQueue::Stopped
                }
            }
            Ok(Handling::Wait) => {
                // The fences the ledger started run: the request is taken again, as it
                // came, once one ends.
                if let Some(client) = self.clients.get_mut(&id) {
                    if high {
                        client.high.push_front((request_id, request, Vec::new()));
                    } else {
                        client.low.push_front((request_id, request, Vec::new()));
                    }
                }
                StepQueue::Stopped
            }
            Err((kind, message)) => {
                self.respond(id, request_id, Response::Error { kind, message }, &[]);
                StepQueue::Continued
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
                    .map(|entry| entry.descriptor.as_fd()),
            })
            .collect();
        send_reply(&mut self.clients, id, request, reply, &descriptors);
    }

    /// Handle request `request` of client `id`. A request the ledger has wait for fences
    /// changes nothing and returns [`Handling::Wait`].
    fn handle(
        &mut self,
        (id, request_id): (ClientId, u64),
        request: &Request,
        descriptors: Vec<OwnedFd>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let client = &self.clients[&id];
        let local = client.pidfd.is_some();
        let pid = client.pid;
        let role = client
            .role
            .clone()
            .ok_or_else(|| invalid("a request precedes the client's hello"))?;
        match (request, role) {
            (Request::List, _) => Ok(Handling::ok(Response::Listing(Box::new(self.listing())))),
            (Request::Weights { deployment }, role @ Role::Peer { .. }) => {
                Self::peer_of(&role, deployment)?;
                self.retained_weights(deployment)
            }
            // A process of this host that places an epoch's ranks on its GPUs before any of them
            // starts (`engine --describe`) reads what the host retains as an operator: it holds
            // no claim, and the read retains nothing.
            (Request::Weights { deployment }, Role::Operator) if local => {
                self.retained_weights(deployment)
            }
            (Request::Status, _) => match &self.readiness {
                Some(readiness) => Ok(Handling::ok(Response::Status(Box::new(readiness.clone())))),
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
                self.open_session(id, (&deployment, epoch, generation), claim, open)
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
                let what = format!(
                    "closing the session of engine {generation} of epoch {epoch} of {deployment}"
                );
                match self.take(Input::CloseSession {
                    head: id,
                    epoch,
                    generation,
                }) {
                    Answer::Refused(reason) => Err(refused(reason, &what)),
                    _ => Ok(Handling::Response(Response::Closed, Vec::new())),
                }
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
                    following,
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
                let holders = self.segment_holders(&deployment);
                // The run: the request's first segment, then each that follows it.
                let run = std::iter::once((*segment, *units))
                    .chain(following.iter().copied())
                    .collect();
                self.sessions
                    .grant(id, (&deployment, epoch), region, (*first, run), holders)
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
                Request::Segments { region },
                Role::Head {
                    deployment, epoch, ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.sessions.segments(id, (&deployment, epoch), region)
            }
            (
                Request::Tail {
                    region,
                    bound_bytes,
                },
                Role::Head {
                    deployment, epoch, ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.sessions
                    .tail(id, (&deployment, epoch), region, *bound_bytes)
            }
            (
                Request::AttachHost(attach),
                Role::Head {
                    deployment,
                    epoch,
                    claim,
                    ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session's host region is attached on its host"));
                }
                self.session_claim(&deployment, epoch, claim)?;
                self.sessions.attach_host(id, (&deployment, epoch), attach)
            }
            (
                Request::DetachHost { region },
                Role::Head {
                    deployment, epoch, ..
                },
            ) => {
                if !local {
                    return Err(invalid("a session's host region is detached on its host"));
                }
                let (retired, released) =
                    self.sessions
                        .detach_host(id, (&deployment, epoch), region)?;
                self.release_host_parts(released);
                Ok(Handling::ok(Response::HostDetached { retired }))
            }
            (Request::Reclaimed { gpu, exhausted }, Role::Head { epoch, .. }) => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "reclaimed must be reported by a local engine head (epoch > 0)",
                    ));
                }
                self.reclaimed(id, *gpu, *exhausted)
            }
            (
                Request::LocalCopyDone {
                    number,
                    ok,
                    fallback,
                },
                Role::Head { epoch, .. },
            ) => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "local_copy_done must be reported by a local engine head (epoch > 0)",
                    ));
                }
                self.local_copy_done(id, *number, *ok, *fallback)
            }
            (
                Request::ExpirePending { deployment, epoch },
                Role::Head {
                    deployment: caller_deployment,
                    ..
                },
            ) => {
                if !local || deployment != &caller_deployment {
                    return Err(invalid(
                        "expire_pending must name the caller's own deployment on this host",
                    ));
                }
                self.expire_pending_for(deployment, *epoch)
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
                // A claim that waits for fences has retired nothing yet: it is taken again. One
                // that was taken may have retired epochs or rolled trials back, ending their
                // storage: what they left in the pool's tables leaves with it.
                if !matches!(handling, Handling::Wait) {
                    self.reclaim_segments(&deployment);
                    let dep_id = self.names.deployment_id(&deployment);
                    for &old in retire {
                        self.reclaim_epoch_retired(dep_id, old);
                    }
                    self.on_any_gpu_space_freed();
                }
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
                self.begin_move((id, request_id), &deployment, *epoch, true)
            }
            (Request::Restore { epoch }, Role::Head { deployment, .. }) => {
                self.begin_move((id, request_id), &deployment, *epoch, false)
            }
            (
                Request::Allocated {
                    request,
                    bytes,
                    fabric,
                    failure,
                },
                Role::Transfer,
            ) => {
                let descriptor = descriptors.into_iter().next();
                self.allocated(*request, (*bytes, *fabric), failure.as_deref(), descriptor);
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            (
                Request::AllocatedBatch {
                    request,
                    storages,
                    failure,
                },
                Role::Transfer,
            ) => {
                self.worker_allocated_batch(*request, storages, failure.as_deref(), descriptors);
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            (Request::Released { storages }, Role::Transfer) => {
                self.released(storages);
                self.on_any_gpu_space_freed();
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            (Request::Usage { gpus }, role) => {
                let deployment = match &role {
                    Role::Head { deployment, .. } => Some(deployment.clone()),
                    Role::Worker { scope, .. } => Some(scope.deployment.clone()),
                    Role::Transfer | Role::Peer { .. } | Role::Operator | Role::Connector => None,
                };
                let quotas = self.quotas_for(Some(id), gpus, deployment.as_deref());
                let tasks = deployment
                    .as_deref()
                    .map(|deployment| self.transfers.totals(deployment))
                    .unwrap_or_default();
                Ok(Handling::ok(Response::Usage(Usage {
                    quotas,
                    host: self.host_storage().map_err(resource)?,
                    tasks,
                })))
            }
            (
                Request::Quota {
                    gpu,
                    total,
                    limit,
                    outside_limit,
                    reservations,
                },
                Role::Worker { scope, .. },
            ) => self.reserve(
                (id, request_id),
                tensors::Reserver::Worker {
                    deployment: scope.deployment,
                },
                *gpu,
                (*total, *limit, *outside_limit),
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
                (id, request_id),
                tensors::Reserver::Transfer,
                *gpu,
                (*total, None, None),
                reservations,
            ),
            (Request::WindowBegin { gpu }, Role::Worker { .. }) if local => self.window_begin(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::Proc(id),
                *gpu,
            ),
            (Request::WindowBegin { gpu }, Role::Transfer) => self.window_begin(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::TransferServer,
                *gpu,
            ),
            (
                Request::WindowEnd {
                    gpu,
                    total,
                    tag,
                    bytes,
                },
                Role::Worker { .. },
            ) if local => self.window_end(
                id,
                hlse_core::device_storage::WindowOwner::Proc(id),
                *gpu,
                *total,
                *tag,
                *bytes,
            ),
            (
                Request::WindowEnd {
                    gpu,
                    total,
                    tag,
                    bytes,
                },
                Role::Transfer,
            ) => self.window_end(
                id,
                hlse_core::device_storage::WindowOwner::TransferServer,
                *gpu,
                *total,
                *tag,
                *bytes,
            ),
            (Request::RequestReclaim { gpu, bytes }, Role::Worker { .. }) if local => {
                let caller = self.proc_dep_epoch(id);
                self.request_reclaim(
                    (id, request_id),
                    hlse_core::device_storage::WindowOwner::Proc(id),
                    caller,
                    *gpu,
                    *bytes,
                )
            }
            (Request::RequestReclaim { gpu, bytes }, Role::Transfer) => self.request_reclaim(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::TransferServer,
                None,
                *gpu,
                *bytes,
            ),
            (Request::Program { program }, Role::Head { .. }) => match program {
                None => Ok(Handling::ok(Response::Programmed { start: None })),
                Some(_) => Err(invalid("Storage Server executes no KV program packages")),
            },
            (Request::ProgramRecords, Role::Head { .. }) => {
                Ok(Handling::ok(Response::ProgramRecords {
                    records: Vec::new(),
                }))
            }
            (Request::Spans { since }, Role::Head { .. }) => {
                let spans = service::span::spans_in(&service::span::records(), *since, None);
                Ok(Handling::ok(Response::Spans { spans }))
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
                Ok(Handling::ok(Response::Recorded))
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
                Ok(Handling::ok(Response::Hits { hits }))
            }
            (request, Role::Worker { scope, epoch, .. }) => {
                if !local {
                    return Err(invalid("a worker connects on its host"));
                }
                match request {
                    Request::Retain { keys, at } => self.retain(id, keys, at),
                    Request::Unretain { keys, at } => self.unretain(id, keys, at),
                    Request::Get { keys, mode, at } => self.get(id, keys, *mode, at),
                    Request::Allocate {
                        location,
                        bytes,
                        segment,
                    } => self.allocate((id, request_id), *location, *bytes, *segment),
                    Request::AllocateBatch { location, sizes } => {
                        self.allocate_batch((id, request_id), *location, sizes)
                    }
                    Request::Put { storages, tensors } => self.put(id, storages, tensors),
                    Request::Derive {
                        tensors,
                        spans,
                        rounds,
                    } => self.begin_derive(
                        (id, request_id),
                        &scope.deployment,
                        tensors,
                        (spans, rounds),
                    ),
                    Request::PeerWeights { endpoint } => {
                        self.peer_weights((id, request_id), &scope.deployment, endpoint)
                    }
                    Request::Promote { keys } => self.promote(id, keys),
                    Request::Release { keys } => self.release(id, keys),
                    Request::Place {
                        region,
                        memory,
                        part,
                        runs,
                        layout,
                    } => {
                        if !self.current(id) {
                            return Err(tensors::stale(pid, &scope, epoch));
                        }
                        self.sessions.place(
                            (&scope.deployment, epoch),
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
                    } => {
                        if !self.current(id) {
                            return Err(tensors::stale(pid, &scope, epoch));
                        }
                        self.host_part(&scope.deployment, (region, *part), *bytes, *numa_node)
                    }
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

    /// See [`Request::Open`], from the local head `id` of `epoch` of `deployment`, the main
    /// process of the engine of launch `generation`, stating `claim`. The ledger opens the
    /// session only under the deployment's current claim, for an epoch the claim holds, while no
    /// session of the engine is open or closing; the buffer pool then takes the layout, and a
    /// pool that refuses it leaves no session open. The connection that opens the session owns
    /// it from then on ([`sessions::Sessions::open_pool`]).
    fn open_session(
        &mut self,
        id: ClientId,
        (deployment, epoch, generation): (&str, u64, u64),
        claim: Option<Claim>,
        layout: &::storage::runtime::Open,
    ) -> Result<Handling, (ErrorKind, String)> {
        let open = match self.take(Input::OpenSession {
            head: id,
            epoch,
            generation,
            token: tensors::stated(claim),
        }) {
            Answer::Open(open) => open,
            Answer::Refused(LedgerRefusal::StaleClaim) if claim.is_none() => {
                return Err(invalid(&format!(
                    "a head of {deployment} that states no claim reaches no session: a session \
                     opens only under the deployment's current claim"
                )));
            }
            Answer::Refused(LedgerRefusal::StaleClaim | LedgerRefusal::UnheldEpoch) => {
                return Err(invalid(&format!(
                    "a head of epoch {epoch} of {deployment} states no current claim of the \
                     deployment that holds the epoch"
                )));
            }
            Answer::Refused(LedgerRefusal::SessionOpen) => {
                return Err((
                    ErrorKind::Held,
                    format!(
                        "the session of engine {generation} of epoch {epoch} of {deployment} is \
                         open, or its engine's processes have not left yet"
                    ),
                ));
            }
            Answer::Refused(reason) => {
                return Err(refused(
                    reason,
                    &format!("opening a session of {deployment}"),
                ));
            }
            _ => {
                return Err(invalid(
                    "opening a session: the server's ledger gave no answer",
                ));
            }
        };
        match self
            .sessions
            .open_pool(id, (deployment, epoch, generation), layout)
        {
            Ok(handling) => Ok(handling),
            Err(refusal) => {
                self.report(open.refused());
                Err(refusal)
            }
        }
    }

    /// Refuses a head's session request unless the head states `deployment`'s current claim and
    /// `epoch` is an epoch the claim holds. The token is the server's own, issued to the claim's
    /// holder, which passes it only to the processes it launches: a process that names the
    /// deployment in its hello without it grows and places nothing of the deployment's buffer
    /// pool.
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
        if !self.holds(deployment, epoch, claim) {
            return Err(invalid(&format!(
                "a head of epoch {epoch} of {deployment} states no current claim of the \
                 deployment that holds the epoch"
            )));
        }
        Ok(())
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
            (transfers::Owner::Derive { number }, Some(status)) => {
                self.derived(number, &status);
            }
            (transfers::Owner::Pool { number }, Some(status)) => {
                if let TaskStatus::Failed { failure, message } = &status {
                    tracing::warn!(task, ?failure, %message, "a buffer pool's transfer task failed");
                }
                let pid = self.transfers.process.pid();
                self.sessions.transfer_ended(number, &status, pid);
            }
            (transfers::Owner::Timing { started, storages }, Some(status)) => {
                self.task_timed(started, storages, &status);
            }
            (
                transfers::Owner::Move { .. }
                | transfers::Owner::Derive { .. }
                | transfers::Owner::Pool { .. }
                | transfers::Owner::Timing { .. },
                None,
            ) => {}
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
            transfers::Owner::Derive { number } => self.derived(number, &failed),
            transfers::Owner::Pool { number } => self.sessions.end_pool_task(number, false),
            transfers::Owner::Timing { started, storages } => {
                self.task_timed(started, storages, &failed);
            }
        }
    }

    /// See [`Request::HostPart`], from a current worker of `deployment`. A rank's part of a
    /// host region lives with its deployment's buffer pool, outside the ledger: its number is
    /// one of the range the ledger never reaches ([`PARTS`]).
    fn host_part(
        &mut self,
        deployment: &str,
        (region, part): (&str, u32),
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let deployment = deployment.to_owned();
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
        // The host tiers make room for the part within their share of the host's memory.
        self.fit_host_tiers(total);
        self.admit_host(total)?;
        let (descriptor, _) =
            memory::shared_memory("hlse-host-region", total, numa_node, false).map_err(resource)?;
        let storage = self.next_part;
        self.next_part += 1;
        self.note_ledger_change();
        self.storages.insert(
            storage,
            Backing {
                record: StorageRecord {
                    location: Location::Host { numa_node },
                    bytes: total,
                    segment: None,
                    fabric: None,
                },
                descriptor,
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

    /// Keeps the host tiers within their share of the host's memory before `adding` more bytes
    /// of parts ([`sessions::Sessions::fit_host_tiers`]), and releases the parts of the host
    /// regions that retired at once.
    fn fit_host_tiers(&mut self, adding: u64) {
        let available = match platform::host::available_memory() {
            Ok(available) => available,
            Err(error) => {
                tracing::error!(%error, "the host's available memory cannot be read; no host region retires");
                return;
            }
        };
        // What the parts already take was taken from what the host has available.
        let resident: u64 = self
            .sessions
            .part_storages()
            .iter()
            .filter_map(|storage| self.storages.get(storage))
            .map(|storage| {
                rustix::fs::fstat(&storage.descriptor)
                    .map_or(0, |stat| (stat.st_blocks as u64).saturating_mul(512))
            })
            .sum();
        let released = self
            .sessions
            .fit_host_tiers(adding, available.saturating_add(resident));
        self.release_host_parts(released);
    }

    /// Releases the parts of a retired host region, each `(storage, pool)`: the server closes its
    /// storage, the Transfer Server unmaps it once no task copies it, and the connector unmaps its
    /// pool of pages once it runs no task on it. The memory returns to the host once the
    /// engines that mapped a part have let go of it too.
    fn release_host_parts(&mut self, parts: Vec<(StorageId, u64)>) {
        for (storage, pool) in parts {
            if self.storages.remove(&storage).is_some() {
                self.note_ledger_change();
            }
            self.allocation_released(Allocation::Storage { storage });
            // Host memory: nothing waits for the Transfer Server's unmap of it.
            self.mapped_freed(storage);
            if let Some((connector, event)) = self.kv_storage.release(pool) {
                self.events.push((connector, event, Vec::new()));
            }
        }
    }

    /// Frees the storages the ledger released: their descriptors close, and the Transfer Server
    /// lets go of each it holds, the allocation it was given once no task copies it and the
    /// creating handle of each it recorded a fabric handle of. A storage the Transfer Server
    /// holds is released only once it reports nothing of it left ([`Self::storage_released`]),
    /// so the request that freed it is responded when its memory has left the GPU.
    fn release_storages(&mut self, storages: &[StorageId]) {
        for storage in storages {
            if let Some(backing) = self.storages.remove(storage) {
                if let Location::Device { gpu } = backing.record.location
                    && let Some(loc) = self.names.find_gpu(&gpu)
                {
                    self.reclaim.note_freed_gpu(loc);
                }
                self.note_ledger_change();
                self.allocation_released(Allocation::Storage { storage: *storage });
                let mapped = self.mapped_freed(*storage);
                if mapped || backing.record.fabric.is_some() {
                    self.storage_released(*storage);
                }
            }
        }
    }

    /// Marks the ledger, storage table, or GPU totals changed since the last handover snapshot.
    pub(super) fn note_ledger_change(&mut self) {
        self.ledger_version = self.ledger_version.wrapping_add(1);
    }

    /// The session of `engine` closes in its buffer pool ([`sessions::Sessions::close_engine`]);
    /// the host regions it alone named become unnamed, and retire if the host tiers outgrow
    /// their share of the host's memory. Its epoch, if a claim retired it meanwhile, is no
    /// longer live: what it left in the pool's tables leaves them.
    fn close_engine(&mut self, engine: &sessions::Engine) {
        let _ = self.sessions.close_engine(engine);
        self.reclaim_segments(&engine.0);
        self.fit_host_tiers(0);
    }

    /// Withdraws from `deployment`'s buffer pool every table entry that nothing live holds, as
    /// the ledger records who holds what ([`Self::segment_holders`],
    /// [`sessions::Sessions::reclaim`]), so a later session of the layout finds only the entries
    /// a live epoch granted or holds storage for.
    fn reclaim_segments(&mut self, deployment: &str) {
        let holders = self.segment_holders(deployment);
        self.sessions.reclaim(deployment, holders);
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

    /// Runs the notices of the buffer pool's thread and its remote helpers.
    fn take_notices(&mut self) {
        let notices = self.sessions.take_notices();
        for notice in notices {
            let connector_connected = self.kv_storage.is_connected();
            let calibration = self.transfers.calibration();
            match self
                .sessions
                .prepare_notice(notice, connector_connected, calibration)
            {
                None => {}
                Some(sessions::Dispatch::CancelTransfer(number)) => {
                    self.cancel_pool_transfer(number);
                }
                Some(sessions::Dispatch::Release(parts)) => self.release_host_parts(parts),
                Some(sessions::Dispatch::PeerWeights {
                    client,
                    request,
                    result,
                }) => self.finish_peer_weights(client, request, result),
                Some(sessions::Dispatch::RegionCapLifted { engine }) => {
                    self.notify_region_cap_lifted(&engine);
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
                    local_heads,
                }) => {
                    if let Some(spans) = local {
                        if let Some((dst_head, lender_head)) = local_heads
                            && self.can_delegate_local_copy(dst_head, lender_head, &spans)
                        {
                            self.local_copies.insert(
                                number,
                                PendingLocalCopy {
                                    head: dst_head,
                                    session: session.clone(),
                                    spans: spans.clone(),
                                },
                            );
                            self.events.push((
                                dst_head,
                                Event::LocalCopy { number, spans },
                                Vec::new(),
                            ));
                            let port = self.tcp.as_ref().map(|(_, address)| address.port());
                            self.sessions.finish_transfer_start(
                                session,
                                number,
                                Ok(()),
                                remote,
                                port,
                            );
                            // Flush `Event::LocalCopy` onto `dst_head`'s Unix socket immediately
                            // rather than waiting for the rest of the notice batch, and pump any
                            // ready high-priority completions (such as `LocalCopyDone`) on it.
                            self.send_events();
                            let flush_failed = self
                                .clients
                                .get_mut(&dst_head)
                                .is_some_and(|client| client.connection.try_flush().is_err());
                            if flush_failed {
                                self.disconnect(dst_head);
                            } else if self.switching.is_none() {
                                self.read(dst_head);
                                while self.serve_one(dst_head, true) == StepQueue::Continued {}
                            }
                            continue;
                        }
                        if self.transfers.starting() {
                            self.transfers.pending_pool_transfers.push(
                                transfers::PendingPoolTransfer {
                                    session,
                                    number,
                                    local: spans,
                                    remote,
                                },
                            );
                            continue;
                        }
                        self.finish_pool_transfer(session, number, Some(spans), remote);
                    } else {
                        self.finish_pool_transfer(session, number, None, remote);
                    }
                }
            }
        }
    }

    /// Dispatches buffer pool transfers that arrived while the Transfer Server was starting up,
    /// once it has either connected or failed to start.
    fn drain_pending_pool_transfers(&mut self) {
        if self.transfers.starting() {
            return;
        }
        let pending = std::mem::take(&mut self.transfers.pending_pool_transfers);
        for transfer in pending {
            self.finish_pool_transfer(
                transfer.session,
                transfer.number,
                Some(transfer.local),
                transfer.remote,
            );
        }
        let fallbacks = std::mem::take(&mut self.fallback_local_copies);
        for (session, number, spans) in fallbacks {
            if let Err((_, message)) = self.submit_for(
                transfers::Owner::Pool { number },
                &session.0,
                &spans,
                &::storage::protocol::Rounds::default(),
                Priority::Request,
                None,
                &[],
            ) {
                tracing::warn!(
                    deployment = session.0,
                    number,
                    %message,
                    "fallback Transfer Server submission failed for delegated local copy"
                );
                self.sessions.end_pool_task(number, false);
            }
        }
    }

    /// Returns whether local import `spans` between `lender_head` and `dst_head` can run directly
    /// inside their shared `hlse engine` OS process via [`Event::LocalCopy`] instead of the
    /// Transfer Server: both heads must be local Unix clients sharing one OS PID, `dst_head` must
    /// speak [`::storage::protocol::LOCAL_COPY_VERSION`], and every span must be a device-to-device
    /// tensor copy.
    fn can_delegate_local_copy(
        &self,
        dst_head: ClientId,
        lender_head: ClientId,
        spans: &[::storage::protocol::Span],
    ) -> bool {
        if spans.is_empty() {
            return false;
        }
        let (Some(dst), Some(lender)) =
            (self.clients.get(&dst_head), self.clients.get(&lender_head))
        else {
            return false;
        };
        if dst.pidfd.is_none()
            || lender.pidfd.is_none()
            || dst.pid != lender.pid
            || dst.version < ::storage::protocol::LOCAL_COPY_VERSION
        {
            return false;
        }
        spans.iter().all(|span| {
            matches!(
                (&span.source, &span.destination),
                (
                    ::storage::protocol::Region::Tensor {
                        at: Some(::storage::Location::Device { .. }),
                        ..
                    },
                    ::storage::protocol::Region::Tensor {
                        at: Some(::storage::Location::Device { .. }),
                        ..
                    }
                )
            )
        })
    }

    /// Handles [`Request::LocalCopyDone`]: completes a same-PID delegated import or falls back to
    /// the Transfer Server when the engine host reports `fallback = true`.
    fn local_copy_done(
        &mut self,
        id: ClientId,
        number: u64,
        ok: bool,
        fallback: bool,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(pending) = self.local_copies.remove(&number) else {
            return Err(invalid(&format!(
                "local_copy_done named unknown or already completed task {number}"
            )));
        };
        if pending.head != id {
            self.local_copies.insert(number, pending);
            return Err(invalid(&format!(
                "local_copy_done for task {number} was sent by another client"
            )));
        }
        if fallback {
            if self.transfers.starting() {
                self.fallback_local_copies
                    .push((pending.session, number, pending.spans));
            } else if let Err((_, message)) = self.submit_for(
                transfers::Owner::Pool { number },
                &pending.session.0,
                &pending.spans,
                &::storage::protocol::Rounds::default(),
                Priority::Request,
                None,
                &[],
            ) {
                tracing::warn!(
                    deployment = pending.session.0,
                    number,
                    %message,
                    "fallback Transfer Server submission failed for delegated local copy"
                );
                self.sessions.end_pool_task(number, false);
            }
        } else {
            self.sessions.end_pool_task(number, ok);
        }
        Ok(Handling::ok(Response::LocalCopyNoted))
    }

    /// Fails every in-flight [`Event::LocalCopy`] task delegated to a disconnected head client.
    fn fail_local_copies_for(&mut self, id: ClientId) {
        let lost: Vec<u64> = self
            .local_copies
            .iter()
            .filter_map(|(&number, pending)| (pending.head == id).then_some(number))
            .collect();
        for number in lost {
            self.local_copies.remove(&number);
            self.sessions.end_pool_task(number, false);
        }
    }

    fn finish_pool_transfer(
        &mut self,
        session: (String, u64),
        number: u64,
        local: Option<Vec<::storage::protocol::Span>>,
        remote: sessions::RemoteTransfers,
    ) {
        let local_ok = match local {
            Some(spans) => self
                .submit_for(
                    transfers::Owner::Pool { number },
                    &session.0,
                    &spans,
                    &::storage::protocol::Rounds::default(),
                    Priority::Request,
                    None,
                    &[],
                )
                .map(|_| ())
                .map_err(|(_, message)| message),
            None => Ok(()),
        };
        let port = self.tcp.as_ref().map(|(_, address)| address.port());
        self.sessions
            .finish_transfer_start(session, number, local_ok, remote, port);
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

    /// Dispatches the Transfer Server's response to an allocation request to whichever subsystem
    /// initiated it (a worker allocation, a weight move target, or a derivation storage). Storage
    /// with a fabric handle that no subsystem still awaits is released at once, so the Transfer
    /// Server holds no creating handle of it.
    fn allocated(
        &mut self,
        storage: u64,
        allocated: (u64, Option<::storage::protocol::FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        if self.allocating.contains_key(&storage) {
            self.worker_allocated(storage, allocated, failure, descriptor);
        } else if self.moves.has_allocating(storage) {
            self.target_allocated(storage, allocated, failure, descriptor);
        } else if self.derives.has_allocating(storage) {
            self.derive_allocated(storage, allocated, failure, descriptor);
        } else if allocated.1.is_some() {
            // No allocation waits for it any more: the storage is not the server's.
            self.storage_released(storage);
        }
    }

    /// The Transfer Server ended: every allocation it owed fails, and the request, move, or
    /// derivation that waits for it learns why.
    fn transfer_allocations_lost(&mut self) {
        self.fail_worker_allocations();
        self.fail_move_allocations();
        self.fail_derive_allocations();
    }

    /// A client is gone: its role ends, but its access stays recorded until
    /// it is released or its process shot down, since the process may
    /// still map the storage.
    fn disconnect(&mut self, id: ClientId) {
        let Some(client) = self.clients.remove(&id) else {
            return;
        };
        self.directory.gone(id);
        match &client.role {
            Some(Role::Connector) if self.kv_storage.client() == Some(id) => self.connector_gone(),
            Some(Role::Transfer) if self.transfers.client == Some(id) => {
                self.transfer_server_gone();
                self.transfer_allocations_lost();
                // The Transfer Server's reservations end with its connection.
                self.report(Input::TransferServerReset);
            }
            None if client.child == Some(Child::TransferServer) => {
                // The child closed its channel before saying hello: kill it so `reap()` ends the
                // initial startup window promptly and releases waiting requests with `Unavailable`.
                self.transfers.process.kill();
            }
            _ => {}
        }
        if let Some(Role::Peer { .. }) = &client.role {
            // Its borrows are released only once what may still read their blocks is revoked
            // (`transfers`), never on the close alone.
            let asked = self.sessions.peer_gone(id);
            self.revoke(asked);
        }
        self.transfer_client_gone(id);
        self.fail_local_copies_for(id);
        match &client.role {
            Some(Role::Worker { .. }) if client.pidfd.is_some() => {
                self.reclaim_client_gone(id);
                self.clear_shadow_reservations(id);
                self.report(Input::DisconnectProc { proc_id: id });
                self.on_any_gpu_space_freed();
            }
            Some(Role::Head { deployment, .. }) if client.pidfd.is_some() => {
                tracing::info!(deployment, "a head of the deployment disconnected");
                self.reclaim_client_gone(id);
                self.report(Input::HeadDisconnect { head: id });
            }
            Some(Role::Transfer) => {
                self.reclaim_transfer_server_gone();
                self.on_any_gpu_space_freed();
            }
            _ => {}
        }
        self.prune();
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

    /// Clears any `StorageTag::Sanitizer` reservations held by disconnecting worker `id` before
    /// `DisconnectProc` runs so an ephemeral shadow sandbox stopped by `HoldShadow` or exit does
    /// not leave ghost `StorageTag::Sanitizer` bytes in `lost` for the remainder of its engine's
    /// epoch.
    fn clear_shadow_reservations(&mut self, id: ClientId) {
        let Some(shadow_item) = ::storage::protocol::StorageTag::Sanitizer.slot_id() else {
            return;
        };
        let shadow_gpus: Vec<hlse_core::device_storage::LocationId> = self
            .ledger
            .list_procs()
            .find(|(pid, _)| *pid == id)
            .map(|(_, st)| {
                st.reservations
                    .iter()
                    .filter(|((_, item), bytes)| *item == shadow_item && *bytes > 0)
                    .map(|((loc, _), _)| *loc)
                    .collect()
            })
            .unwrap_or_default();
        for gpu in shadow_gpus {
            let _ = self.take(Input::Reserve {
                proc_id: id,
                gpu,
                limit: None,
                items: vec![(shadow_item, 0)],
            });
            self.reclaim.note_freed_gpu(gpu);
        }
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
        self.send_releases();
        for (id, event, attachments) in std::mem::take(&mut self.events) {
            let descriptors: Vec<BorrowedFd<'_>> = attachments
                .iter()
                .filter_map(|attachment| match attachment {
                    Attachment::Storage(storage) => self
                        .storages
                        .get(storage)
                        .map(|entry| entry.descriptor.as_fd()),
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
        // A released part's pool is unmapped once its last task ended.
        if let Some((connector, event)) = self.kv_storage.release_due(entry.pool) {
            self.events.push((connector, event, Vec::new()));
        }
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
            Ok(holdings) => {
                let secrets = self.sessions.secrets();
                self.directory
                    .report(holdings, |deployment| secrets.get(deployment));
            }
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

#[cfg(test)]
mod tests;
