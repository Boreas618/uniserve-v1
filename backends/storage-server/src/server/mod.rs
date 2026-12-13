//! The storage server's main coordination loop, background workers (buffer-pool threads,
//! off-loop manifest/retire helpers), child supervision, and serving lifecycle.

mod connections;
mod derives;
mod dispatch;
mod exposures;
mod holders;
mod kv_storage;
mod ledger;
mod moves;
mod peers;
mod plans;
mod pool_bridge;
mod quota;
mod reclaim;
mod serve;
mod sessions;
mod shoot;
mod succession;
mod tensors;
mod trace;
mod transfers;

use std::io;
use std::net::TcpListener;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::path::Path;
use std::sync::{Arc, mpsc};

use rustix::event::{PollFd, PollFlags, poll};
use std::os::unix::net::UnixListener;

use ::storage::protocol::{Child, ErrorKind, Event, Response, Role, VERSIONS};
use service::Endpoint;

use crate::ClientId;
use crate::child::{self, Children, Program};
pub use crate::control::Control;
use crate::control::{bind_tcp, drain, invalid, readiness, resource, stale_claim};
use connections::{Attachment, Client, Connections};
use kv_storage::{KvStorage, Task};
use ledger::{Input, Store};
pub use serve::{Handle, Rendering, Storage, list};
use shoot::ShootDowns;
pub use succession::{Succession, Switchover};

type StorageId = u64;

/// What handling a request came to.
enum Handling {
    Response(Response, Vec<Attachment>),
    /// The request waits for the fences the ledger started, or that run already, to end: it is
    /// taken again once one ends.
    Wait,
    /// The request is responded later, once what it started ends (a device allocation, a weight
    /// move): its client's queue is held meanwhile.
    Held,
    /// A peer's exposure, checked and resolved, responded once the Transfer Server placed its
    /// ranges.
    Exposing {
        exposure: exposures::Exposure,
        ranges: Vec<::storage::protocol::Exposed>,
        transport: hlse::kv::Transport,
    },
    /// A response whose descriptors travel with it and are not the server's to keep: the queue
    /// pairs of a session.
    Descriptors(Response, Vec<OwnedFd>),
}

impl Handling {
    fn ok(response: Response) -> Self {
        Self::Response(response, Vec::new())
    }
}

/// The storage server's event loop state, composed by lifecycle and control/data-plane ownership.
pub struct Server {
    /// Transport sockets, connected clients, priority lanes, peer pidfds, and outbound events.
    connections: Connections,
    /// Authoritative storage ledger, backing descriptors, interned names, quota tallies, and GPU
    /// capacity totals.
    store: Store,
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
    /// The executable the server runs its children from; `None` for a server that runs none.
    program: Option<Program>,
    /// A switchover of the server to a successor process under way ([`succession`]).
    switching: Option<succession::Switching>,
    /// The sessions of engine epochs with the deployments' buffer pools, and the pools' thread.
    sessions: sessions::Sessions,
    /// The readiness record the server published, which [`::storage::protocol::Request::Status`]
    /// responds; `None` until the server serves.
    readiness: Option<::storage::Readiness>,
    /// The server's trace, while `storage_config.server_trace` names its directory ([`trace`]).
    trace: trace::Trace,
    /// The node the server serves, by its name in the deployment (an entry of its `hosts`, or
    /// this host's name for a deployment of one node): the node's buffer-pool traces are recorded
    /// under it.
    node: String,
    /// Stable 128-bit identity of this Storage Server lineage (preserved across live switchovers)
    /// stamped into Transfer Server `PeerReader` identities so peer lenders distinguish restarts.
    server_id: [u8; 16],
    /// Lazy background thread for closing retired host `memfd` descriptors off the main loop so
    /// kernel `shmem_evict_inode` page reclamation never stalls `Server::turn`.
    host_fd_closer: Option<HostFdCloser>,
    /// What this server holds to for its predecessor's build while the update that started its
    /// process may still roll back to that build: `None` for a server that started here, and
    /// from the moment its owner tells it that the update committed ([`Control::take_commit`]).
    previous: Option<Previous>,
}

/// The versions a server taken over from a predecessor holds to while the update that started
/// its process may roll back to the predecessor's build, each one that build reads or speaks:
/// a connection that agreed on a newer storage protocol version, or an image of a newer format,
/// would refuse the rollback's handover at the predecessor's build.
///
/// Buffer-pool runtime sessions are not held back: a new build's target engine opens its session
/// in its own `runtime::VERSIONS.newest()`, and a rollback closes the target engine's session
/// before handing the server back to the predecessor's build, leaving only the previous epoch's
/// session (which already agreed on the previous build's runtime version).
#[derive(Clone, Copy, Debug)]
pub(super) struct Previous {
    /// The format of the buffer pools' images the server writes for its successor: the one its
    /// predecessor wrote.
    format: u32,
    /// The newest version of the storage protocol a connection's hello agrees on: the newest
    /// its predecessor's connections agreed on.
    protocol: u32,
}

impl Server {
    /// The format of the buffer pools' images this server writes for its successor.
    fn image_format(&self) -> u32 {
        self.previous
            .map_or(crate::buffer_pool::FORMATS.newest(), |previous| {
                previous.format
            })
    }

    /// The window of the storage protocol a connection's hello agrees in.
    fn protocol(&self) -> service::Versions {
        self.previous.map_or(VERSIONS, |previous| {
            service::Versions::new(VERSIONS.oldest(), previous.protocol)
        })
    }

    /// Holds this server, which took its predecessor's over, to `previous` until the update
    /// that started its process commits.
    fn hold_to(&mut self, previous: Previous) {
        self.previous = Some(previous);
    }

    /// The update that started this process committed: the deployment never goes back to the
    /// predecessor's build, so the server writes its newest image format and agrees on the
    /// newest storage protocol version it speaks with every connection from now on.
    fn commit(&mut self) {
        if let Some(previous) = self.previous.take() {
            tracing::info!(
                ?previous,
                image_format = crate::buffer_pool::FORMATS.newest(),
                protocol = VERSIONS.newest(),
                "the update committed: the storage server writes its newest image format and \
                 speaks its newest storage protocol"
            );
        }
    }
}

/// Generates a 128-bit random Storage Server lineage identity from the kernel CSPRNG.
fn generate_server_id() -> [u8; 16] {
    let mut id = [0_u8; 16];
    let mut filled = 0;
    while filled < id.len() {
        match rustix::rand::getrandom(&mut id[filled..], rustix::rand::GetRandomFlags::empty()) {
            Ok(0) | Err(rustix::io::Errno::INTR) => continue,
            Ok(count) => filled += count,
            Err(_) => {
                let pid = u64::from(std::process::id());
                let now = crate::timer::monotonic();
                id[..8].copy_from_slice(&now.to_le_bytes());
                id[8..].copy_from_slice(&pid.to_le_bytes());
                break;
            }
        }
    }
    id
}

/// Background closer thread for retired host `memfd` descriptors so kernel `shmem_evict_inode`
/// reclamation never stalls `Server::turn`; joins cleanly when dropped.
pub(super) struct HostFdCloser {
    tx: Option<mpsc::Sender<OwnedFd>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl HostFdCloser {
    pub(super) fn send(&mut self, descriptor: OwnedFd) -> Result<(), OwnedFd> {
        match &self.tx {
            Some(tx) => tx.send(descriptor).map_err(|error| error.0),
            None => Err(descriptor),
        }
    }

    pub(super) fn spawn(descriptor: OwnedFd) -> Option<Self> {
        let (tx, rx) = mpsc::channel::<OwnedFd>();
        let handle = std::thread::Builder::new()
            .name("hlse-host-fd-close".into())
            .spawn(move || {
                while let Ok(fd) = rx.recv() {
                    drop(fd);
                }
            })
            .ok()?;
        let _ = tx.send(descriptor);
        Some(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }
}

impl Drop for HostFdCloser {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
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
        let connections = Connections::new(listener)?;
        let (program, connector, transfer) = child::supervisors(children, &settings.server)?;
        let mut server = Self {
            connections,
            store: Store::new(),
            reclaim: reclaim::Coordinator::new()?,
            shootdowns: ShootDowns::new(settings.server.shoot_down())?,
            kv_storage: KvStorage::new(connector),
            transfers: transfers::Transfers::new(transfer),
            program,
            moves: moves::Moves::default(),
            derives: derives::Derives::default(),
            switching: None,
            sessions: sessions::Sessions::new(&settings.server)?,
            readiness: None,
            trace: trace::Trace::open(settings.server.server_trace.as_deref()),
            settings,
            node,
            server_id: generate_server_id(),
            host_fd_closer: None,
            previous: None,
        };
        let trace = server.settings.server.buffer_pool_trace.clone();
        server.watch_pools(trace);
        server.traced(|_| serde_json::json!({ "kind": "start" }));
        Ok(server)
    }

    /// Builds the readiness record for this server on `socket` (using `peer`, or the bound TCP
    /// endpoint when `None`, and the server's current settings), records it for
    /// [`::storage::protocol::Request::Status`], and returns it for the caller to publish beside
    /// the socket.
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
        self.connections.socket()
    }

    /// The TCP endpoint other hosts reach the server at, as it is bound; `None` when it accepts
    /// local connections only.
    pub fn tcp_endpoint(&self) -> Option<Endpoint> {
        self.connections.tcp_endpoint()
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
            connections,
            store,
            reclaim,
            shootdowns,
            kv_storage,
            transfers,
            moves,
            derives,
            switching,
            sessions,
            trace,
            host_fd_closer,
            ..
        } = self;
        drop((
            connections,
            reclaim,
            shootdowns,
            kv_storage,
            moves,
            derives,
            switching,
            trace,
        ));
        let heavy = (store, sessions, transfers, host_fd_closer);
        let _ = std::thread::Builder::new()
            .name("storage-retire".into())
            .spawn(move || drop(heavy));
    }

    /// `configure`: see [`::storage::protocol::Request::Configure`]. Every part of the server that
    /// reads a setting when it acts is given the new value.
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
        if let Some(transfer_server) = self.transfers.client() {
            self.connections.push_event(
                transfer_server,
                Event::Pace {
                    chunk_us: settings.transfer_chunk_us,
                    progress_ms: settings.transfer_progress_ms,
                },
                Vec::new(),
            );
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
        self.connections.listen_tcp(listener)
    }

    /// Serve, holding the listening socket's `lock`, until `control` asks the server to stop,
    /// returning `false`, or until a switchover it asked for left the server to its successor,
    /// returning `true`: the server then holds nothing it may act on, and the caller lets it go
    /// with the lock, without the socket's cleanup (`SocketLock::disarm`).
    ///
    /// # Errors
    ///
    /// Fails when the wait fails, the buffer pools' thread ended, or the successor did not
    /// answer a boundary that left (`succession`).
    pub fn run(&mut self, control: &Control, lock: &service::host::SocketLock) -> io::Result<bool> {
        struct StoppedGuard<'a>(&'a Control);
        impl Drop for StoppedGuard<'_> {
            fn drop(&mut self) {
                self.0.note_stopped();
            }
        }
        let _stopped = StoppedGuard(control);
        platform::set_slow_op_sink(service::warn_slow_op);
        control.set_transfer_ready(self.transfer_ready());
        let mut poll_now = false;
        while !control.stopping() {
            if control.child_restarts_suppressed() {
                self.kv_storage.suppress_restarts();
                self.transfers.process.suppress_restarts();
            }
            while let Some(taken) = control.take_commit() {
                self.commit();
                let _ = taken.send(());
            }
            while let Some(switchover) = control.switchover() {
                self.begin_switchover(switchover);
            }
            while let Some(predecessor) = control.rebinding() {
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
            poll_now = self.turn(control.wake(), poll_now)?;
            control.set_transfer_ready(self.transfer_ready());
        }
        // The state the server stops with, after the last input its ledger took.
        self.traced(|_| serde_json::json!({ "kind": "stop" }));
        Ok(false)
    }

    /// One wait and the work it makes ready. Returns `true` when unblocked low-priority requests
    /// remain queued so the next turn runs a zero-wait poll before serving the next one.
    fn turn(&mut self, wake: BorrowedFd<'_>, poll_now: bool) -> io::Result<bool> {
        let pause_clients = self
            .switching
            .as_ref()
            .is_some_and(succession::Switching::pause_client_intake);
        let ids: Vec<ClientId> = self.connections.clients.keys().copied().collect();
        let pidfds = self.shootdowns.pending_pidfds();
        // The buffer pool's thread's notices.
        let notices = self.sessions.wake();
        let mut fds = Vec::with_capacity(4 + ids.len() + pidfds.len());
        let wake_idx = fds.len();
        fds.push(PollFd::new(&wake, PollFlags::IN));
        fds.push(PollFd::new(&notices, PollFlags::IN));
        let accept_idx = (!pause_clients).then(|| {
            let idx = fds.len();
            fds.push(PollFd::new(&self.connections.listener, PollFlags::IN));
            idx
        });
        let tcp_idx = (!pause_clients)
            .then(|| {
                self.connections.tcp.as_ref().map(|(listener, _)| {
                    let idx = fds.len();
                    fds.push(PollFd::new(listener, PollFlags::IN));
                    idx
                })
            })
            .flatten();
        let mut polled_clients = Vec::with_capacity(ids.len());
        for id in &ids {
            let client = &self.connections.clients[id];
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
        // Periodic quarantine stop-proof probes (`Request::ConfirmStopped`).
        if let Some(timer) = self.sessions.quarantine_timer() {
            fds.push(PollFd::from_borrowed_fd(timer, PollFlags::IN));
        }
        // Replies from a switchover's successor wake the main loop directly via `link_fd()`.
        if let Some(switching) = &self.switching {
            fds.push(PollFd::from_borrowed_fd(switching.link_fd(), PollFlags::IN));
        }
        // Every wait is descriptor-driven: run a zero-wait poll only when deferred low-priority
        // requests remain queued, or sleep until the switchover deadline.
        let step = if poll_now {
            Some(rustix::time::Timespec {
                tv_sec: 0,
                tv_nsec: 0,
            })
        } else {
            let switch_wait = self
                .switching
                .as_ref()
                .and_then(succession::Switching::wait);
            let follow_wait = self
                .switching
                .is_some()
                .then(|| self.shootdowns.switchover_shared_wait())
                .flatten();
            match (switch_wait, follow_wait) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
            .map(|wait| rustix::time::Timespec {
                tv_sec: wait.as_secs().try_into().unwrap_or(i64::MAX),
                tv_nsec: i64::from(wait.subsec_nanos()),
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
            self.connections.accept();
        }
        if accept_tcp {
            self.connections.accept_tcp();
        }
        for id in ready {
            if !pause_clients
                || self
                    .connections
                    .clients
                    .get(&id)
                    .is_some_and(|client| client.child.is_some())
            {
                self.read(id);
            }
        }
        self.advance_shootdowns();
        self.kv_storage.reap();
        // The Transfer Server's tasks its lost connection left end once its process exited.
        let running = self.transfers.process.pid();
        self.transfers.process.reap();
        let lost = self.transfers.in_flight.tasks.len();
        self.settle_lost_tasks();
        if running.is_some() && self.transfers.process.pid().is_none() {
            self.traced(|_| serde_json::json!({ "kind": "transfer_reaped" }));
            // A Transfer Server that exited before saying hello ends `transfers.starting()`: wake
            // any `ReclaimQueue` waiters suspended on startup measurement so they settle cleanly.
            self.on_any_gpu_space_freed();
        } else if self.transfers.in_flight.tasks.len() < lost {
            self.traced(|_| serde_json::json!({ "kind": "tasks_settled" }));
        }
        self.start_children();
        self.take_notices();
        if self.switching.is_none() {
            self.sessions.probe_due_quarantined();
        }
        self.drain_pending_pool_transfers();
        self.settle_lost();
        self.drain_freed_gpus();
        self.send_events();
        let mut more_low = self.serve_queues();
        // Keep draining freed GPUs, serializing newly generated events (such as `Event::Reclaim` /
        // `Event::LiftReclaim` emitted by `drain_freed_gpus` or client disconnect), and flushing
        // sockets until quiescent so `poll()` never sleeps with unsent events buffered in memory.
        loop {
            let had_freed = self.reclaim.has_freed_gpus();
            self.drain_freed_gpus();
            if had_freed {
                more_low |= self
                    .connections
                    .clients
                    .values()
                    .any(|client| !client.held && !client.low.is_empty());
            }
            self.release_idle_transfer_contexts();
            self.send_events();
            self.flush_and_reap();
            if self.reclaim.has_freed_gpus()
                || !self.connections.events.is_empty()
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
                format_args!(
                    "clients={} ready={ready_count}",
                    self.connections.clients.len()
                ),
            );
        }
        Ok(more_low)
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
        let server_id = self.server_id;
        let next_gen = &mut self.transfers.persistent;
        let process = &mut self.transfers.process;
        if let Some(child) = process.child()
            && let Some(connection) = process.start_due_with(program, |launch| {
                if let child::Launch::Transfer(options) = launch {
                    let generation = next_gen.next_generation();
                    options.reader = Some(::storage::protocol::PeerReader {
                        server: server_id,
                        generation,
                    });
                }
            })
            && let (Some(pid), Some(pidfd)) = (process.pid(), process.pidfd())
        {
            started.push((child, connection, pid, Arc::clone(pidfd)));
        }
        for (child, connection, pid, pidfd) in started {
            dispatch::admit_child_client(self, child, connection, pid, pidfd);
        }
    }

    /// A client is gone: its role ends, but its access stays recorded until it is released or its
    /// process shot down, since the process may still map the storage.
    fn disconnect(&mut self, id: ClientId) {
        let Some(client) = self.connections.clients.remove(&id) else {
            return;
        };
        match &client.role {
            Some(Role::Connector) if self.kv_storage.client() == Some(id) => self.connector_gone(),
            Some(Role::Transfer) if self.transfers.client() == Some(id) => {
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
            .store
            .ledger()
            .proc(id)
            .map(|st| {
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
        for id in self.connections.flush_failed() {
            self.disconnect(id);
        }
    }

    /// Send the events queued while handling requests.
    fn send_events(&mut self) {
        self.send_releases();
        for (id, event, attachments) in std::mem::take(&mut self.connections.events) {
            let descriptors = self.store.resolve_attachments(&attachments);
            let Some(client) = self.connections.clients.get_mut(&id) else {
                continue;
            };
            if let Err(error) = client.connection.send_with(
                &::storage::protocol::ServerMessage::Event(event),
                &descriptors,
            ) {
                tracing::warn!(pid = client.pid, %error, "an event to a storage client failed");
            }
        }
    }

    /// Hand `task` to the connector; without one, the task fails at once.
    /// Returns the task's number.
    fn assign(&mut self, task: Task) -> u64 {
        match self.kv_storage.assign(task) {
            Ok((id, connector, event)) => {
                self.connections.push_event(connector, event, Vec::new());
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
            self.connections.push_event(connector, event, Vec::new());
        }
        self.complete(task, entry, results);
    }

    /// End `task`, numbered `id`, with the connector's `results`, one per page of the task; a
    /// page without a result failed.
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
                self.connections.push_event(client, event, Vec::new());
            }
        }
    }

    /// The connector's connection closed: its tasks are lost, and the next connector maps every
    /// pool again. Each ends as failed once the connector's process has exited, since it may move
    /// pages until then.
    fn connector_gone(&mut self) {
        tracing::warn!("the Mooncake connector disconnected");
        let disconnected = self.kv_storage.disconnect();
        for (number, pid) in disconnected.pool {
            self.sessions.pool_task_lost(number, pid);
        }
        for (client, task, pages) in disconnected.clients {
            let results = vec![false; pages];
            let event = Event::PagesMoved { task, results };
            self.connections.push_event(client, event, Vec::new());
        }
    }
}

#[cfg(test)]
mod tests;
