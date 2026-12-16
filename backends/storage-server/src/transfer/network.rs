//! The path between hosts outside one NVLink fabric: READs this host's
//! Transfer Server posts, from storage another host's Transfer Server
//! registered with its own agent, and WRITEs into such storage from this
//! host's (a handoff's push), over the transport each span names
//! ([`Region::Remote`]): NIXL, or Mooncake Transfer Engine.
//!
//! The process has one NIXL agent with the UCX backend, over the host's
//! usable RDMA ports with the transports the server's settings state, created
//! at its first use ([`Network::agent`]), so a host whose tasks never cross
//! hosts never loads NIXL; and one Transfer Engine, which names its segment by
//! this host's name and a port of its own, created at its first use too
//! ([`Network::engine`]). Either serves both ends of a READ:
//!
//! - **Source.** The server has the Transfer Server place the byte ranges a
//!   peer asked it to expose ([`Event::Register`]) in the staging it keeps for
//!   the peer's connection on each range's end ([`register`],
//!   [`super::staging`]): storage this process created for that peer alone and
//!   registered with the agent once, which a READ's ranges are copied into
//!   first. A peer's operations reach its own places alone, never the ranges,
//!   and an operation past a place fails at the adapter of this host when it
//!   leaves the peer's staging. The exposure ([`Exposure`]) holds its places,
//!   the allocations its ranges lie in and the holds on their GPUs until the
//!   server ends it ([`Event::Deregister`]): a written exposure whose peer ended
//!   it after its task completed is landed first, its places copied into its
//!   ranges, and the Transfer Server then reports its end
//!   ([`Request::Deregistered`]). The report of a placement carries each
//!   range's place and the agent's metadata, which changes only when a staging
//!   is registered, so a peer loads it again only then.
//! - **Destination.** A task's move from another host names that host's
//!   Storage Server by its endpoint; so does a move into another host, which
//!   a WRITE copies, read from this host's storage. Before the task's pieces are queued,
//!   [`Network::pieces`] asks that server, over this process's connection to
//!   it as a [`Role::Peer`] of the task's deployment, which proves the
//!   deployment's peer secret ([`Network::admit`]), to expose the byte ranges
//!   the task's moves reach there ([`Request::Expose`]), the ranges it WRITEs
//!   apart from those it READs; loads the metadata of the agent that
//!   registered them, checks each span against its range and registers each
//!   destination with this agent; network copy threads then post the READs
//!   ([`super::threads`]). Once the task ended, its exposures end
//!   ([`Network::unexpose`]), so that the other host releases what it holds
//!   for them, GPU contexts among them: a written one landed when the task
//!   completed, which the task's end waits for. A task that ended lost keeps
//!   its exposures for the process's life ([`Leases`]), since an operation of
//!   it may still reach their places. The exposures a task makes of
//!   one host wait while this process's live exposures there and theirs
//!   would take more than the configured `peer_staging_bytes` cap of its staging, unless none is
//!   live: the bound of a peer's staging on a host.
//!
//! A source whose creator recorded its device allocation's fabric handle
//! ([`Registration::fabric`]) is copied over the NVLink fabric instead,
//! whenever the handle imports on the destination's GPU: the destination's
//! copy engines read it as they read another host's region a task names by
//! fabric handle. A handle that does not import (the GPUs share no fabric,
//! or the handle names no allocation) leaves the source to its READ, from
//! the registration the exposure made.
//!
//! An agent's name is unique to its process, so a peer whose Transfer
//! Server restarted responds with another agent: its metadata is loaded and
//! the previous agent's forgotten, and the new one makes and registers the
//! staging afresh. A Transfer Engine's segment is opened afresh at each
//! exposure, so its description states what the engine registered for it.
//! Ranges are exposed for each task, not remembered between tasks: a range's
//! allocation may change between two tasks, and each staging chunk is released
//! immediately once all places carved from it return.
//!
//! A source whose span takes the Transfer Engine is the engine's to carry: no
//! fabric handle replaces its READ.
//!
//! The connection to another host's Storage Server stays open between tasks.
//! A server that ended or restarted since closed it, which a read of the
//! connection shows: the next task finds it closed and connects afresh. A
//! request on a connection that fails fails its task.
//!
//! [`Event::Register`]: ::storage::protocol::Event::Register
//! [`Event::Deregister`]: ::storage::protocol::Event::Deregister
//! [`Request::Deregistered`]: ::storage::protocol::Request::Deregistered
//! [`Request::Expose`]: ::storage::protocol::Request::Expose
//! [`Role::Peer`]: ::storage::protocol::Role::Peer

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::os::fd::{AsFd as _, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use ::storage::Client;
use ::storage::protocol::{
    ClientMessage, Event, Extent, FabricExport, LinkEnd, PeerReader, PeerSecret, Region,
    Registration, Request, Response, Role, ServerMessage, Span, TaskFailure, TaskStatus,
};
use ::storage::settings::Transports;
use hlse::kv::Transport;

use super::TryOnce;
use super::contexts::{Contexts, Hold};
use super::fabric_cache::{CacheToken, FabricCache, WatcherScope};
use super::mooncake;
use super::nixl;
use super::ports;
use super::staging::{self, Place, Staging, StagingStreams};
use super::storage::Mapping;
use super::tcp;
use super::transport::{
    ActiveTransfer, MemoryKind, MooncakeEndpoint, NixlEndpoint, RegionHandle, RegisteredRange,
    RemoteTarget, TcpEndpoint, Transport as RdmaTransport,
};
use platform::{Admission, Background};

/// An exposure lease paired with each remote registration and its resolved transport target.
type ExposedRanges = (Lease, Vec<(Registration, RemoteTarget)>);

/// Upper bound on cached peer Storage Server slots retained in [`Network::hosts`].
/// Disconnected idle slots are pruned immediately on failure, and excess idle slots are evicted
/// in LRU order so ephemeral or disconnected hosts cannot grow memory unboundedly.
const MAX_HOSTS: usize = 256;

/// The process's NIXL agent and its connections to other hosts' Storage
/// Servers.
pub(super) struct Network {
    /// The transports the agent takes.
    transports: Transports,
    /// The node's name in its deployment, which the other nodes' Transfer Engines reach this
    /// one at.
    node: String,
    /// Optional per-peer staging cap in bytes (`ServerSettings::peer_staging_bytes`); `None` means
    /// no fixed cap beyond host/device quota.
    peer_staging_bytes: Option<u64>,
    /// Monotonic reader identity (`(server_id, generation)`) stamped on outgoing `Expose` /
    /// `Unexpose` RPCs so lenders can settle revoked fabric exposures across reconnects and
    /// Transfer Server restarts.
    reader: Option<PeerReader>,
    /// The NIXL agent once started; transient initialization errors are not cached.
    agent: TryOnce<nixl::Agent>,
    /// The Transfer Engine once started; transient initialization errors are not cached.
    engine: TryOnce<mooncake::Engine>,
    /// Built-in authenticated TCP data-plane engine used when the host has no usable RDMA ports
    /// under `Transports::Selected` (or when forced in tests).
    tcp: TryOnce<tcp::Engine>,
    /// Test-only override forcing the TCP data plane even on hosts with RDMA hardware.
    force_tcp: bool,
    /// Other hosts' Storage Servers by endpoint, each multiplexing concurrent peer RPCs over one
    /// persistent TCP connection per deployment so concurrent `Expose` and `Unexpose` calls never
    /// head-of-line block each other while preserving one `ClientId` per `(endpoint, deployment)`.
    /// Bounded by `max_hosts` with LRU eviction of idle entries.
    hosts: Mutex<HostsTable>,
    /// Peer endpoints whose NVLink fabric import failed (for example, peers in a different fabric
    /// domain), tracked independently of LRU slot eviction in `hosts` so evicting a peer slot
    /// cannot silently erase fabric reachability state.
    fabric_unreachable: Mutex<HashSet<String>>,
    /// The peer secret of each deployment, as the server stated it ([`Network::admit`]): what
    /// this process's connections to other hosts' servers for the deployment's tasks prove.
    secrets: Mutex<HashMap<String, PeerSecret>>,
    /// Process-wide lifecycle-bound NVLink fabric import cache shared with copy threads and GPU
    /// context reclaim hooks.
    fabric_cache: Arc<FabricCache>,
    /// Per-`(endpoint, deployment)` peer fabric invalidation watcher connections and background
    /// threads.
    watchers: Arc<Watchers>,
}

/// Lifecycle state of one remote `(endpoint, deployment)` fabric invalidation watcher.
enum WatcherSlotState {
    Connecting,
    Active {
        epoch: u64,
        shutdown: Arc<OwnedFd>,
    },
    /// Peer negotiated protocol version `< FABRIC_IMPORT_CACHE`; skip redialing until pruned.
    Unsupported,
}

#[derive(Default)]
struct WatchersState {
    shutting_down: bool,
    slots: HashMap<WatcherScope, WatcherSlotState>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct Watchers {
    state: Mutex<WatchersState>,
    changed: Condvar,
}

impl Drop for Network {
    fn drop(&mut self) {
        let handles = {
            let mut state = ::service::lock(&self.watchers.state);
            state.shutting_down = true;
            for slot in state.slots.values() {
                if let WatcherSlotState::Active { shutdown, .. } = slot {
                    let _ = rustix::io::write(&**shutdown, b"x");
                }
            }
            self.watchers.changed.notify_all();
            std::mem::take(&mut state.handles)
        };
        for handle in handles {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
        // Drain peer RPC slots outside `self.hosts` so each `PeerRpcChannel` stops and joins its
        // I/O thread without holding the table lock.
        let drained: HashMap<String, HostEntry> =
            std::mem::take(&mut ::service::lock(&self.hosts).entries);
        drop(drained);
        self.fabric_cache.clear_all();
    }
}

/// Bounded LRU map of peer Storage Server slots.
struct HostsTable {
    entries: HashMap<String, HostEntry>,
    max_hosts: usize,
    clock: u64,
}

struct HostEntry {
    slot: Arc<HostSlot>,
    last_used: u64,
}

impl HostsTable {
    fn new(max_hosts: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_hosts: max_hosts.max(1),
            clock: 0,
        }
    }

    /// Returns the slot for `endpoint`, inserting one if absent and evicting idle LRU entries
    /// (disconnected slots first) if the table exceeds `max_hosts`. Returns evicted slots and any
    /// NIXL peer names owned by evicted slots so the caller can drop channels and forget NIXL
    /// peers outside the table lock.
    fn get_or_insert(
        &mut self,
        endpoint: &str,
    ) -> (Arc<HostSlot>, Vec<Arc<HostSlot>>, Vec<String>) {
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;
        if let Some(entry) = self.entries.get_mut(endpoint) {
            entry.last_used = now;
            return (Arc::clone(&entry.slot), Vec::new(), Vec::new());
        }

        let slot = Arc::new(HostSlot::default());
        self.entries.insert(
            endpoint.to_owned(),
            HostEntry {
                slot: Arc::clone(&slot),
                last_used: now,
            },
        );

        let mut evicted = Vec::new();
        let mut forgotten = Vec::new();
        while self.entries.len() > self.max_hosts {
            let victim = self
                .entries
                .iter()
                .filter(|(key, entry)| {
                    key.as_str() != endpoint && Arc::strong_count(&entry.slot) == 1
                })
                .filter_map(|(key, entry)| {
                    let state = ::service::lock(&entry.slot.state);
                    // A slot whose exposures are live keeps the staging they reserved.
                    if !state.is_evictable() {
                        return None;
                    }
                    let connected = state.is_connected();
                    // Evict disconnected idle entries before connected ones, then oldest first.
                    Some(((connected, entry.last_used), key.clone()))
                })
                .min_by_key(|(rank, _)| *rank)
                .map(|(_, key)| key);

            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                let mut state = ::service::lock(&removed.slot.state);
                if let Some(peer) = state.nixl_peer.take() {
                    forgotten.push(peer);
                }
                state.nixl_metadata = None;
                drop(state);
                evicted.push(removed.slot);
            }
        }
        (slot, evicted, forgotten)
    }

    /// Returns an existing slot for `endpoint` without inserting a new entry.
    fn get(&mut self, endpoint: &str) -> Option<Arc<HostSlot>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(endpoint)?;
        entry.last_used = self.clock;
        Some(Arc::clone(&entry.slot))
    }

    /// Removes `endpoint` if it is evictable (idle, zero live exposures, no queued waiters), has
    /// no external references, and holds no open client connection, returning the removed slot and
    /// its cached NIXL peer name (if any) to be dropped/forgotten outside the lock.
    fn prune_if_disconnected(&mut self, endpoint: &str) -> Option<(Arc<HostSlot>, Option<String>)> {
        let removable = self.entries.get(endpoint).is_some_and(|entry| {
            if Arc::strong_count(&entry.slot) != 1 {
                return false;
            }
            let state = ::service::lock(&entry.slot.state);
            state.is_evictable() && !state.is_connected()
        });
        if !removable {
            return None;
        }
        let removed = self.entries.remove(endpoint)?;
        let mut state = ::service::lock(&removed.slot.state);
        let peer = state.nixl_peer.take();
        state.nixl_metadata = None;
        drop(state);
        Some((removed.slot, peer))
    }
}

/// Outcome of one multiplexed peer RPC on [`PeerRpcChannel`].
enum PeerRpcOutcome {
    Exposed {
        exposure: u64,
        metadata: Vec<u8>,
        regions: Vec<Registration>,
        /// Connection generation on which the remote server opened `exposure`.
        conn_gen: u64,
    },
    Unexposed,
}

/// One queued peer RPC command submitted to a [`PeerRpcChannel`].
struct PeerRpcCommand {
    /// Waiter key in [`HostState::pending_replies`], or `None` for fire-and-forget cleanup
    /// `Unexpose` requests emitted when a caller cancelled an in-flight `Expose`.
    call_id: Option<u64>,
    request: Request,
    /// Whether this command may reconnect and retry once if a previously idle TCP connection
    /// closes before answering.
    allow_retry: bool,
}

#[derive(Default)]
struct PeerRpcInbox {
    /// High-priority `Unexpose` queue drained ahead of `Expose` so releasing peer staging is
    /// never delayed behind incoming exposures.
    unexpose: VecDeque<PeerRpcCommand>,
    /// FIFO `Expose` queue.
    expose: VecDeque<PeerRpcCommand>,
    /// Highest connection generation requested to be closed (triggered when a task ends
    /// `TaskStatus::Lost` so the remote peer runs `client_gone` and deregisters that connection's
    /// RDMA staging before freeing it).
    retire_through_gen: u64,
    /// Callers waiting until any live connection `<= target_gen` has been closed.
    retire_waiters: Vec<(u64, std::sync::mpsc::Sender<()>)>,
    shutdown: bool,
}

struct PeerRpcShared {
    inbox: Mutex<PeerRpcInbox>,
    connected: AtomicBool,
    shutdown: AtomicBool,
    wake_write: OwnedFd,
    stop_write: OwnedFd,
}

/// Persistent multiplexed TCP RPC channel to one remote `(endpoint, deployment)` peer Storage
/// Server. All concurrent `Expose` and `Unexpose` RPCs for that `(endpoint, deployment)` share
/// one `ClientId` on the remote server (satisfying `Exposures::unexpose`'s `live.peer == peer`
/// check) while pipelining out of order by wire `request_id`.
struct PeerRpcChannel {
    shared: Arc<PeerRpcShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PeerRpcChannel {
    fn spawn(
        endpoint: String,
        deployment: String,
        secret: PeerSecret,
        reader: Option<PeerReader>,
        slot: Weak<HostSlot>,
    ) -> ::storage::Result<Self> {
        let (wake_read, wake_write) = rustix::pipe::pipe().map_err(io::Error::from)?;
        let (stop_read, stop_write) = rustix::pipe::pipe().map_err(io::Error::from)?;
        rustix::fs::fcntl_setfl(&wake_read, rustix::fs::OFlags::NONBLOCK)
            .map_err(io::Error::from)?;
        rustix::fs::fcntl_setfl(&wake_write, rustix::fs::OFlags::NONBLOCK)
            .map_err(io::Error::from)?;
        rustix::fs::fcntl_setfl(&stop_read, rustix::fs::OFlags::NONBLOCK)
            .map_err(io::Error::from)?;
        rustix::fs::fcntl_setfl(&stop_write, rustix::fs::OFlags::NONBLOCK)
            .map_err(io::Error::from)?;

        let shared = Arc::new(PeerRpcShared {
            inbox: Mutex::new(PeerRpcInbox::default()),
            connected: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake_write,
            stop_write,
        });
        let loop_state = PeerRpcLoop {
            endpoint,
            deployment,
            secret,
            reader,
            slot,
            shared: Arc::clone(&shared),
            wake_read,
            stop_read,
            conn: None,
            next_generation: 0,
            retry_unexpose: VecDeque::new(),
            retry_expose: VecDeque::new(),
            in_flight: HashMap::new(),
        };
        let handle = std::thread::Builder::new()
            .name("hlse-peer-rpc".into())
            .spawn(move || loop_state.run())
            .map_err(::storage::Error::Io)?;
        Ok(Self {
            shared,
            thread: Some(handle),
        })
    }

    fn is_connected(&self) -> bool {
        self.shared.connected.load(Ordering::Acquire)
    }

    fn enqueue(&self, command: PeerRpcCommand, priority_unexpose: bool) {
        {
            let mut inbox = ::service::lock(&self.shared.inbox);
            if priority_unexpose {
                inbox.unexpose.push_back(command);
            } else {
                inbox.expose.push_back(command);
            }
        }
        let _ = rustix::io::write(&self.shared.wake_write, b"x");
    }

    /// Requests immediate teardown of any live TCP connection whose generation is `<= conn_gen`
    /// and returns once the socket has closed (or the channel has stopped). Closing the old
    /// socket triggers `Exposures::client_gone` on the remote server so all RDMA staging keys
    /// from a `TaskStatus::Lost` transfer are deregistered before freeing, and subsequent
    /// exposures open a fresh remote `ClientId` and staging.
    fn retire_connection_gen(&self, conn_gen: u64) -> std::sync::mpsc::Receiver<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let mut inbox = ::service::lock(&self.shared.inbox);
            if inbox.shutdown {
                let _ = tx.send(());
                return rx;
            }
            inbox.retire_through_gen = inbox.retire_through_gen.max(conn_gen);
            inbox.retire_waiters.push((conn_gen, tx));
        }
        let _ = rustix::io::write(&self.shared.wake_write, b"x");
        rx
    }
}

impl Drop for PeerRpcChannel {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut inbox = ::service::lock(&self.shared.inbox);
            inbox.shutdown = true;
        }
        let _ = rustix::io::write(&self.shared.stop_write, b"x");
        let _ = rustix::io::write(&self.shared.wake_write, b"x");
        if let Some(handle) = self.thread.take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

struct LivePeerRpcConn {
    generation: u64,
    connection: ::service::Connection,
    next_id: u64,
}

struct PendingPeerRpc {
    call_id: Option<u64>,
    request: Request,
    allow_retry: bool,
    deadline: Instant,
}

struct PeerRpcLoop {
    endpoint: String,
    deployment: String,
    secret: PeerSecret,
    reader: Option<PeerReader>,
    slot: Weak<HostSlot>,
    shared: Arc<PeerRpcShared>,
    wake_read: OwnedFd,
    stop_read: OwnedFd,
    conn: Option<LivePeerRpcConn>,
    next_generation: u64,
    retry_unexpose: VecDeque<PeerRpcCommand>,
    retry_expose: VecDeque<PeerRpcCommand>,
    in_flight: HashMap<u64, PendingPeerRpc>,
}

fn clone_storage_error(error: &::storage::Error) -> ::storage::Error {
    match error {
        ::storage::Error::Io(io_err) => {
            ::storage::Error::Io(io::Error::new(io_err.kind(), io_err.to_string()))
        }
        ::storage::Error::Server { kind, message } => ::storage::Error::Server {
            kind: *kind,
            message: message.clone(),
        },
        ::storage::Error::Protocol(message) => ::storage::Error::Protocol(message.clone()),
        ::storage::Error::Refused(refusal) => ::storage::Error::Refused(refusal.clone()),
        other => ::storage::Error::Protocol(other.to_string()),
    }
}

impl PeerRpcLoop {
    fn run(mut self) {
        loop {
            if self.shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            drain_wake_pipe(&self.wake_read);

            let (shutdown, retire_through_gen, retire_waiters) = {
                let mut inbox = ::service::lock(&self.shared.inbox);
                self.retry_unexpose.append(&mut inbox.unexpose);
                self.retry_expose.append(&mut inbox.expose);
                let retire = inbox.retire_through_gen;
                let waiters = std::mem::take(&mut inbox.retire_waiters);
                (inbox.shutdown, retire, waiters)
            };
            if shutdown || self.shared.shutdown.load(Ordering::Acquire) {
                for (_, tx) in retire_waiters {
                    let _ = tx.send(());
                }
                break;
            }

            // Retire any live TCP connection generation tainted by a `TaskStatus::Lost` transfer
            // BEFORE submitting any new exposures so subsequent tasks open a fresh remote
            // `ClientId` and staging after the remote peer deregisters the closed connection's
            // RDMA keys.
            if self
                .conn
                .as_ref()
                .is_some_and(|live| live.generation <= retire_through_gen)
            {
                let retired = ::storage::Error::Io(io::Error::new(
                    io::ErrorKind::ConnectionReset,
                    "rotating peer connection after lost RDMA transfer",
                ));
                // Re-queue innocent in-flight RPCs from the rotated socket onto a fresh connection.
                for pending in self.in_flight.values_mut() {
                    pending.allow_retry = true;
                }
                self.drop_connection(&retired, true);
            }
            for (_, tx) in retire_waiters {
                let _ = tx.send(());
            }

            self.submit_queued();
            if self.conn.is_some() {
                self.flush_and_pump();
                self.check_deadlines();
            }

            // Re-submit immediately if pumping discovered a stale idle connection closed and
            // requeued retryable commands, or if a cancelled Expose emitted a cleanup Unexpose.
            if !self.retry_unexpose.is_empty() || !self.retry_expose.is_empty() {
                continue;
            }

            let timeout = self.next_deadline().map(|deadline| {
                deadline
                    .saturating_duration_since(Instant::now())
                    .try_into()
                    .unwrap_or(rustix::event::Timespec {
                        tv_sec: 0,
                        tv_nsec: 1,
                    })
            });

            let wake_fd = self.wake_read.as_fd();
            let stop_fd = self.stop_read.as_fd();
            if let Some(live) = self.conn.as_ref() {
                let conn_fd = live.connection.as_fd();
                let mut conn_events = rustix::event::PollFlags::IN;
                if live.connection.wants_write() {
                    conn_events |= rustix::event::PollFlags::OUT;
                }
                let mut fds = [
                    rustix::event::PollFd::new(&wake_fd, rustix::event::PollFlags::IN),
                    rustix::event::PollFd::new(&stop_fd, rustix::event::PollFlags::IN),
                    rustix::event::PollFd::new(&conn_fd, conn_events),
                ];
                match rustix::event::poll(&mut fds, timeout.as_ref()) {
                    Ok(_) => {}
                    Err(rustix::io::Errno::INTR) => continue,
                    Err(_) => break,
                }
                if !fds[1].revents().is_empty() {
                    break;
                }
                if !fds[2].revents().is_empty() {
                    self.flush_and_pump();
                }
            } else {
                let mut fds = [
                    rustix::event::PollFd::new(&wake_fd, rustix::event::PollFlags::IN),
                    rustix::event::PollFd::new(&stop_fd, rustix::event::PollFlags::IN),
                ];
                match rustix::event::poll(&mut fds, timeout.as_ref()) {
                    Ok(_) => {}
                    Err(rustix::io::Errno::INTR) => continue,
                    Err(_) => break,
                }
                if !fds[1].revents().is_empty() {
                    break;
                }
            }
            self.check_deadlines();
        }

        let closing = ::storage::Error::Io(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            "peer RPC channel shut down",
        ));
        self.drop_connection(&closing, false);
        while let Some(cmd) = self
            .retry_unexpose
            .pop_front()
            .or_else(|| self.retry_expose.pop_front())
        {
            self.deliver(cmd.call_id, Err(clone_storage_error(&closing)));
        }
    }

    fn connect(&mut self, timeout: Duration) -> ::storage::Result<()> {
        let client = Client::connect_remote_interruptible(
            &self.endpoint,
            Role::Peer {
                deployment: self.deployment.clone(),
            },
            &self.secret,
            self.stop_read.as_fd(),
            timeout,
        )?;
        let (connection, _version, next_id, _events) = client.into_connection()?;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.conn = Some(LivePeerRpcConn {
            generation: self.next_generation,
            connection,
            next_id,
        });
        self.shared.connected.store(true, Ordering::Release);
        Ok(())
    }

    fn submit_queued(&mut self) {
        if self.retry_unexpose.is_empty() && self.retry_expose.is_empty() {
            return;
        }
        // Before sending on an idle cached connection, check whether the peer already closed it.
        if self.conn.is_some() && self.in_flight.is_empty() {
            self.flush_and_pump();
        }
        while let Some(cmd) = self
            .retry_unexpose
            .pop_front()
            .or_else(|| self.retry_expose.pop_front())
        {
            let is_unexpose = matches!(cmd.request, Request::Unexpose { .. });
            let timeout = cmd.request.remote_deadline();
            let reused = self.conn.is_some();
            if self.conn.is_none()
                && let Err(error) = self.connect(timeout)
            {
                self.deliver(cmd.call_id, Err(clone_storage_error(&error)));
                while let Some(queued) = self
                    .retry_unexpose
                    .pop_front()
                    .or_else(|| self.retry_expose.pop_front())
                {
                    self.deliver(queued.call_id, Err(clone_storage_error(&error)));
                }
                return;
            }
            let queued_res = if let Some(live) = self.conn.as_mut() {
                let id = live.next_id;
                live.next_id = live.next_id.wrapping_add(1);
                let frame = ClientMessage::Request {
                    id,
                    request: cmd.request.clone(),
                };
                match live.connection.send(&frame) {
                    Ok(()) => Ok(id),
                    Err(err) => Err(::storage::Error::Io(err)),
                }
            } else {
                Err(::storage::Error::Io(io::Error::new(
                    io::ErrorKind::NotConnected,
                    "peer connection unavailable",
                )))
            };
            match queued_res {
                Ok(id) => {
                    self.in_flight.insert(
                        id,
                        PendingPeerRpc {
                            call_id: cmd.call_id,
                            request: cmd.request,
                            allow_retry: reused && cmd.allow_retry,
                            deadline: Instant::now() + timeout,
                        },
                    );
                }
                Err(error) => {
                    self.drop_connection(&error, true);
                    if reused && cmd.allow_retry {
                        let retried = PeerRpcCommand {
                            allow_retry: false,
                            ..cmd
                        };
                        if is_unexpose {
                            self.retry_unexpose.push_front(retried);
                        } else {
                            self.retry_expose.push_front(retried);
                        }
                    } else {
                        self.deliver(cmd.call_id, Err(error));
                    }
                }
            }
        }
    }

    fn flush_and_pump(&mut self) {
        if let Some(live) = self.conn.as_mut()
            && live.connection.wants_write()
            && let Err(error) = live.connection.flush()
        {
            self.drop_connection(&::storage::Error::Io(error), true);
            return;
        }
        loop {
            let recv = match self.conn.as_mut() {
                Some(live) => live.connection.try_recv_with::<ServerMessage>(),
                None => return,
            };
            match recv {
                Ok(Some((ServerMessage::Response { id, response }, _))) => {
                    self.handle_response(id, response);
                }
                Ok(Some((ServerMessage::Event(_), _))) => {}
                Ok(Some((other, _))) => {
                    self.drop_connection(
                        &::storage::Error::Protocol(format!("unexpected peer message {other:?}")),
                        true,
                    );
                    return;
                }
                Ok(None) => return,
                Err(error) => {
                    self.drop_connection(&::storage::Error::Io(error), true);
                    return;
                }
            }
        }
    }

    fn handle_response(&mut self, id: u64, response: Response) {
        let Some(pending) = self.in_flight.remove(&id) else {
            return;
        };
        let conn_gen = self.conn.as_ref().map_or(0, |live| live.generation);
        let outcome = match (&pending.request, response) {
            (
                Request::Expose { .. },
                Response::Exposed {
                    exposure,
                    metadata,
                    regions,
                },
            ) => Ok(PeerRpcOutcome::Exposed {
                exposure,
                metadata,
                regions,
                conn_gen,
            }),
            (Request::Unexpose { .. }, Response::Unexposed) => Ok(PeerRpcOutcome::Unexposed),
            (_, Response::Error { kind, message }) => {
                Err(::storage::Error::Server { kind, message })
            }
            (_, other) => Err(::storage::Error::Protocol(format!(
                "unexpected peer response: {other:?}"
            ))),
        };
        if !self.deliver(pending.call_id, outcome) {
            // If `deliver` returned false, the caller had already cancelled an in-flight `Expose`
            // whose `Response::Exposed` just arrived; `deliver` already queued cleanup `Unexpose`.
        }
    }

    fn check_deadlines(&mut self) {
        let now = Instant::now();
        let timed_out = self
            .in_flight
            .values()
            .any(|pending| pending.deadline <= now);
        if timed_out {
            let error = ::storage::Error::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("peer RPC to {} timed out", self.endpoint),
            ));
            self.drop_connection(&error, false);
        }
    }

    fn drop_connection(&mut self, error: &::storage::Error, retry_stale: bool) {
        self.conn = None;
        self.shared.connected.store(false, Ordering::Release);
        let pending_list = std::mem::take(&mut self.in_flight);
        for (_, pending) in pending_list {
            if retry_stale && pending.allow_retry {
                let is_unexpose = matches!(pending.request, Request::Unexpose { .. });
                let cmd = PeerRpcCommand {
                    call_id: pending.call_id,
                    request: pending.request,
                    allow_retry: false,
                };
                if is_unexpose {
                    self.retry_unexpose.push_front(cmd);
                } else {
                    self.retry_expose.push_front(cmd);
                }
            } else {
                self.deliver(pending.call_id, Err(clone_storage_error(error)));
            }
        }
    }

    /// Delivers `outcome` to `call_id` on `self.slot`. If a caller cancelled an in-flight `Expose`
    /// before its reply arrived, enqueues an immediate internal `Unexpose` on the same connection
    /// so no remote exposure leaks.
    fn deliver(
        &mut self,
        call_id: Option<u64>,
        outcome: ::storage::Result<PeerRpcOutcome>,
    ) -> bool {
        let Some(call_id) = call_id else {
            return true;
        };
        let exposed_id = match &outcome {
            Ok(PeerRpcOutcome::Exposed { exposure, .. }) => Some(*exposure),
            _ => None,
        };
        let delivered = if let Some(slot) = self.slot.upgrade() {
            let mut state = ::service::lock(&slot.state);
            if let Some(entry) = state.pending_replies.get_mut(&call_id) {
                *entry = Some(outcome);
                drop(state);
                slot.available.notify_all();
                true
            } else {
                false
            }
        } else {
            false
        };
        if !delivered && let Some(exposure) = exposed_id {
            self.retry_unexpose.push_back(PeerRpcCommand {
                call_id: None,
                request: Request::Unexpose {
                    exposure,
                    reader: self.reader,
                },
                allow_retry: false,
            });
        }
        delivered
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.in_flight
            .values()
            .map(|pending| pending.deadline)
            .min()
    }
}

fn drain_wake_pipe(fd: &OwnedFd) {
    let mut buf = [0u8; 64];
    loop {
        match rustix::io::read(fd, &mut buf) {
            Ok(0) => break,
            Ok(_) => continue,
            Err(rustix::io::Errno::AGAIN | rustix::io::Errno::INTR) => break,
            Err(_) => break,
        }
    }
}

/// Coordinates staging reservations, cached NIXL peer metadata, and persistent multiplexed peer
/// RPC channels to one remote Storage Server without holding a mutex across network I/O or
/// `agent.load_peer`.
#[derive(Default)]
struct HostSlot {
    state: Mutex<HostState>,
    available: Condvar,
}

#[derive(Default)]
struct HostState {
    /// Count of active in-flight peer RPCs on this slot (prevents LRU eviction while non-zero).
    in_flight: usize,
    /// Persistent multiplexed TCP peer RPC channels keyed by deployment so all `Expose` and
    /// `Unexpose` RPCs for one deployment share a single remote `ClientId`.
    channels: HashMap<String, PeerRpcChannel>,
    /// The NIXL agent name of that host's Transfer Server whose metadata was loaded last.
    nixl_peer: Option<String>,
    /// Exact metadata bytes passed to `load_peer` for `nixl_peer`, so repeated exposures whose
    /// remote registrations did not change skip redundant UCX metadata loads.
    nixl_metadata: Option<Vec<u8>>,
    /// The bytes of this process's live exposures at the host, and of those it asked for:
    /// what its staging there holds for them.
    exposed: u64,
    /// Monotonic ticket counter for FIFO `reserve` fairness and multiplexed RPC reply routing.
    next_ticket: u64,
    /// Strict FIFO queue of tickets waiting for staging capacity when `peer_staging_bytes` is set,
    /// preventing condvar wakeup starvation during concurrent migration bursts.
    reserve_waiters: VecDeque<u64>,
    /// Active peer RPC callers waiting for responses on `available`, keyed by `call_id`.
    pending_replies: HashMap<u64, Option<::storage::Result<PeerRpcOutcome>>>,
}

impl HostState {
    /// Whether this peer slot holds no active RPCs, no live exposures, and no waiting callers,
    /// making it safe to evict or prune.
    fn is_evictable(&self) -> bool {
        self.in_flight == 0
            && self.exposed == 0
            && self.reserve_waiters.is_empty()
            && self.pending_replies.is_empty()
    }

    fn is_connected(&self) -> bool {
        self.channels.values().any(PeerRpcChannel::is_connected)
    }
}

/// RAII counter for one active peer RPC on a [`HostSlot`], preventing LRU eviction while in flight.
struct InFlightGuard<'a> {
    slot: &'a HostSlot,
}

impl<'a> InFlightGuard<'a> {
    fn enter(slot: &'a HostSlot) -> Self {
        ::service::lock(&slot.state).in_flight += 1;
        Self { slot }
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut state = ::service::lock(&self.slot.state);
        state.in_flight = state.in_flight.saturating_sub(1);
    }
}

/// Linear RAII reservation of `bytes` against a [`HostSlot`]'s `peer_staging_bytes` cap.
///
/// Created by [`HostSlot::reserve_guard`] and moved into [`ExposureGuard`] and then [`Lease`].
/// Whether a task completes normally, fails, cancels, ends `TaskStatus::Lost`, or unwinds/drops
/// during shutdown, releasing or dropping this guard is guaranteed to call `slot.unreserve(bytes)`
/// exactly once—making `HostState::exposed` leaks structurally impossible.
struct StagingSlotGuard {
    slot: Option<Arc<HostSlot>>,
    bytes: u64,
}

impl StagingSlotGuard {
    #[cfg(test)]
    fn unbacked(bytes: u64) -> Self {
        Self { slot: None, bytes }
    }

    fn slot(&self) -> Option<Arc<HostSlot>> {
        self.slot.as_ref().map(Arc::clone)
    }

    fn release(mut self) {
        if let Some(slot) = self.slot.take() {
            slot.unreserve(self.bytes);
        }
    }
}

impl Drop for StagingSlotGuard {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            slot.unreserve(self.bytes);
        }
    }
}

impl HostSlot {
    /// Reserves `bytes` against `cap` and returns a linear [`StagingSlotGuard`] that unreserves
    /// `bytes` automatically on drop or explicit release.
    fn reserve_guard(
        self: &Arc<Self>,
        bytes: u64,
        cap: Option<u64>,
        cancelled: &AtomicBool,
    ) -> Result<StagingSlotGuard, (TaskFailure, String)> {
        self.reserve(bytes, cap, cancelled)?;
        Ok(StagingSlotGuard {
            slot: Some(Arc::clone(self)),
            bytes,
        })
    }

    /// Reserves `bytes` of this process's staging at the host for an exposure in strict FIFO
    /// arrival order: when `cap` is `Some(limit)`, waits while live exposures plus `bytes` exceed
    /// `limit` and some are live; when `cap` is `None`, admits immediately. Returns at once with
    /// an error if `cancelled` becomes set while waiting.
    fn reserve(
        &self,
        bytes: u64,
        cap: Option<u64>,
        cancelled: &AtomicBool,
    ) -> Result<(), (TaskFailure, String)> {
        let mut state = ::service::lock(&self.state);
        if cancelled.load(Ordering::Acquire) {
            return Err(copy(
                "the task was cancelled while waiting for room in a staging".into(),
            ));
        }
        let fits = |exposed: u64| match cap {
            None => true,
            Some(limit) => exposed == 0 || exposed.saturating_add(bytes) <= limit,
        };
        if state.reserve_waiters.is_empty() && fits(state.exposed) {
            state.exposed = state.exposed.saturating_add(bytes);
            return Ok(());
        }
        let ticket = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        state.reserve_waiters.push_back(ticket);
        loop {
            if cancelled.load(Ordering::Acquire) {
                let was_front = state.reserve_waiters.front() == Some(&ticket);
                state.reserve_waiters.retain(|&queued| queued != ticket);
                drop(state);
                if was_front {
                    self.available.notify_all();
                }
                return Err(copy(
                    "the task was cancelled while waiting for room in a staging".into(),
                ));
            }
            if state.reserve_waiters.front() == Some(&ticket) && fits(state.exposed) {
                state.reserve_waiters.pop_front();
                state.exposed = state.exposed.saturating_add(bytes);
                let more_waiters = !state.reserve_waiters.is_empty();
                drop(state);
                // Wake the next waiter in case remaining staging headroom accommodates it too.
                if more_waiters {
                    self.available.notify_all();
                }
                return Ok(());
            }
            state = ::service::wait(&self.available, state);
        }
    }

    /// Returns `bytes` an exposure reserved ([`Self::reserve`]) and wakes those waiting.
    fn unreserve(&self, bytes: u64) {
        let mut state = ::service::lock(&self.state);
        state.exposed = state.exposed.saturating_sub(bytes);
        drop(state);
        self.available.notify_all();
    }

    /// Sends one multiplexed peer RPC (`Expose` or `Unexpose`) over this slot's persistent
    /// connection for `deployment`, awaiting its reply while waking immediately if `cancelled`
    /// becomes set.
    fn call_rpc(
        self: &Arc<Self>,
        endpoint: &str,
        (deployment, secret): (&str, &PeerSecret),
        reader: Option<PeerReader>,
        request: Request,
        priority_unexpose: bool,
        cancelled: Option<&AtomicBool>,
    ) -> Result<PeerRpcOutcome, (::storage::Error, bool)> {
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err((
                ::storage::Error::Protocol(
                    "the task was cancelled while waiting to expose regions".into(),
                ),
                true,
            ));
        }
        let _in_flight = InFlightGuard::enter(self);
        let call_id = {
            let mut state = ::service::lock(&self.state);
            let call_id = state.next_ticket;
            state.next_ticket = state.next_ticket.wrapping_add(1);
            if !state.channels.contains_key(deployment) {
                let channel = match PeerRpcChannel::spawn(
                    endpoint.to_owned(),
                    deployment.to_owned(),
                    *secret,
                    reader,
                    Arc::downgrade(self),
                ) {
                    Ok(channel) => channel,
                    Err(error) => return Err((error, false)),
                };
                state.channels.insert(deployment.to_owned(), channel);
            }
            state.pending_replies.insert(call_id, None);
            if let Some(channel) = state.channels.get(deployment) {
                channel.enqueue(
                    PeerRpcCommand {
                        call_id: Some(call_id),
                        request,
                        allow_retry: true,
                    },
                    priority_unexpose,
                );
            }
            call_id
        };

        let mut state = ::service::lock(&self.state);
        loop {
            if let Some(Some(reply)) = state.pending_replies.get(&call_id).map(Option::as_ref) {
                let _ = reply;
                if let Some(Some(result)) = state.pending_replies.remove(&call_id) {
                    return result.map_err(|err| (err, false));
                }
            }
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                state.pending_replies.remove(&call_id);
                return Err((
                    ::storage::Error::Protocol(
                        "the task was cancelled while waiting to expose regions".into(),
                    ),
                    true,
                ));
            }
            state = ::service::wait(&self.available, state);
        }
    }

    fn retire_connection_gen(&self, deployment: &str, conn_gen: u64) {
        let waiter = {
            let state = ::service::lock(&self.state);
            state
                .channels
                .get(deployment)
                .map(|channel| channel.retire_connection_gen(conn_gen))
        };
        if let Some(rx) = waiter {
            let _ = rx.recv();
        }
    }

    fn is_connected(&self) -> bool {
        ::service::lock(&self.state).is_connected()
    }

    fn cached_nixl_peer(&self, metadata: &[u8]) -> Option<String> {
        let state = ::service::lock(&self.state);
        match (&state.nixl_peer, &state.nixl_metadata) {
            (Some(peer), Some(cached)) if cached.as_slice() == metadata => Some(peer.clone()),
            _ => None,
        }
    }

    fn update_nixl_peer(&self, peer: String, metadata: Vec<u8>) -> Option<String> {
        let mut state = ::service::lock(&self.state);
        let previous = state.nixl_peer.replace(peer.clone());
        state.nixl_metadata = Some(metadata);
        previous.filter(|prev| prev != &peer)
    }
}

/// A byte range of a region of another host's storage that its Transfer Server registered for
/// one exposure, which READs read and WRITEs write.
pub(super) struct Source {
    /// The host's Storage Server, which names it in errors.
    pub(super) endpoint: String,
    /// The link end the region is: the host and its GPU or host storage.
    pub(super) end: LinkEnd,
    /// How this process's transfers reach the range: at its first byte.
    pub(super) reach: RemoteTarget,
    /// The offset of the range's first byte in its region, as the exposure named it.
    pub(super) offset: u64,
    /// The range's bytes, as the other host registered them.
    pub(super) len: u64,
    /// The device allocation's fabric handle, when its creator recorded
    /// one, with the offset of the range's first byte in the allocation.
    pub(super) fabric: Option<FabricExport>,
    /// Watcher snapshot captured *before* `Request::Expose` when this peer has an active
    /// `WatchFabric` invalidation stream, authorizing strong caching of imported fabric handles.
    pub(super) cache_token: Option<CacheToken>,
}

impl Source {
    /// Whether the range holds `bytes` from `offset` of its region.
    pub(super) fn holds(&self, offset: u64, bytes: u64) -> bool {
        offset >= self.offset
            && offset
                .checked_add(bytes)
                .is_some_and(|end| end - self.offset <= self.len)
    }
}

/// A task's move from another host's region into an allocation of this host's, before that host
/// exposed its region; `hold` holds the GPU of a device allocation of this host.
pub(super) struct Inbound {
    pub(super) endpoint: String,
    pub(super) deployment: String,
    /// The transport the move crosses between the hosts by.
    pub(super) transport: Transport,
    /// The other host's region and the offset of the move in it.
    pub(super) region: Region,
    pub(super) remote_offset: u64,
    /// This host's allocation and the offset of the move in it.
    pub(super) local: Arc<Mapping>,
    pub(super) hold: Option<Hold>,
    pub(super) local_offset: u64,
    /// The bytes of each row, the rows, and their pitches in the other host's region and in
    /// this host's allocation, as the span states them.
    pub(super) bytes: u64,
    pub(super) rows: u64,
    pub(super) remote_pitch: u64,
    pub(super) local_pitch: u64,
    /// The round of its task the move copies in.
    pub(super) round: u32,
}

/// An exposure of another host a task READs, which it ends when it ends: its deployment (for
/// reconnect-on-unexpose), exposure id, connection generation (for safe connection rotation on
/// `TaskStatus::Lost`), and linear RAII staging reservation guard.
pub(super) struct Lease {
    endpoint: String,
    deployment: String,
    exposure: u64,
    conn_gen: u64,
    reservation: StagingSlotGuard,
}

/// How a completed task's remote peer leases are released.
pub(super) enum EndedLeases {
    /// Normal end (`Complete`, `Cancelled`, `Failed`): explicitly `Unexpose` and unreserve bytes.
    Unexpose(Vec<Lease>),
    /// Lost end (`TaskStatus::Lost`): an unsettled RDMA READ may still target the old remote
    /// staging, so rotate/close each lease's peer TCP connection generation (triggering remote
    /// `client_gone` -> RDMA deregistration before staging release) and unreserve local staging
    /// bytes so future tasks on that peer never deadlock.
    AbandonLost(Vec<Lease>),
}

/// The exposures of other hosts that this process's tasks READ from, by task.
///
/// Every task's leases are accounted 1-to-1 on task end: normal endings send `Request::Unexpose`
/// and unreserve local staging bytes, while `TaskStatus::Lost` rotates the tainted peer TCP
/// connection generation (forcing the remote peer to deregister that connection's RDMA staging
/// before freeing it and isolating future tasks onto a new `ClientId`) and unreserves local
/// staging bytes so `HostState::exposed` can never leak into a permanent peer deadlock.
#[derive(Default)]
pub(super) struct Leases {
    running: HashMap<u64, Vec<Lease>>,
}

impl Leases {
    /// Task `task` holds `leases` until its end.
    pub(super) fn insert(&mut self, task: u64, leases: Vec<Lease>) {
        self.running.insert(task, leases);
    }

    /// Task `task` ended with `status`: returns how the caller releases its remote exposures.
    pub(super) fn ended(&mut self, task: u64, status: &TaskStatus) -> Option<EndedLeases> {
        let leases = self.running.remove(&task).unwrap_or_default();
        if leases.is_empty() {
            return None;
        }
        if matches!(status, TaskStatus::Lost { .. }) {
            tracing::warn!(
                task,
                exposures = leases.len(),
                "a lost task's peer connection generation will be rotated and its staging reservation released"
            );
            return Some(EndedLeases::AbandonLost(leases));
        }
        Some(EndedLeases::Unexpose(leases))
    }
}

/// The ranges of other hosts' regions a task's exposures registered, by `(endpoint, deployment,
/// transport, region)`, each region's in the order of their offsets.
pub(super) type ExposedSources = HashMap<(String, String, Transport, Region), Vec<Arc<Source>>>;

/// Binary-searches a sorted, non-overlapping slice of exposed ranges for the range covering
/// `[offset, offset + extent)`.
fn find_exposed_source(sources: &[Arc<Source>], offset: u64, extent: u64) -> Option<&Arc<Source>> {
    let idx = sources
        .partition_point(|source| source.offset <= offset)
        .checked_sub(1)?;
    let candidate = &sources[idx];
    candidate.holds(offset, extent).then_some(candidate)
}

/// The exposed range that holds the move `copy` of another host's region: from its first row's
/// start to its last row's end.
pub(super) fn exposed_source<'a>(
    sources: &'a ExposedSources,
    copy: &Inbound,
) -> Option<&'a Arc<Source>> {
    let extent = move_extent(copy)?;
    let key = (
        copy.endpoint.clone(),
        copy.deployment.clone(),
        copy.transport,
        copy.region.clone(),
    );
    find_exposed_source(sources.get(&key)?, copy.remote_offset, extent)
}

/// The bytes of another host's region a move reaches, from its first row's start to its last
/// row's end; `None` when empty or overflowing.
fn move_extent(copy: &Inbound) -> Option<u64> {
    super::threads::pitched_extent(copy.rows, copy.bytes, copy.remote_pitch)
}

/// The byte ranges of each region `moves` reach, each run of ranges that overlap or touch made
/// one, in the order of their offsets.
fn coalesced(moves: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = moves.collect();
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match merged.last_mut() {
            Some((_, last)) if start <= *last => *last = (*last).max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

/// What an exposure to another host holds until the server ends it: each range's place in the
/// peer's staging, the allocations the ranges lie in with each range's offset there, and the
/// holds on the GPUs of the device ones. The fields drop in their order: the places first,
/// which return to their staging, then the allocations, whose last reference unmaps them, then
/// the holds, whose last one closes a GPU's session.
pub(super) struct Exposure {
    places: Vec<Place>,
    ranges: Vec<(Arc<Mapping>, u64)>,
    holds: Vec<Option<Hold>>,
}

impl Drop for Exposure {
    fn drop(&mut self) {
        // Return all places to their staging(s) in one batched lock per staging before `ranges`
        // and `holds` drop in declaration order.
        staging::release_places(std::mem::take(&mut self.places));
    }
}

/// One byte range of an allocation of this host to place for an exposure: the allocation, the
/// hold on its GPU for device storage, the range's offset and bytes in it, and the staging of
/// the exposure's peer at the range's end.
pub(super) struct Exposing {
    pub(super) mapped: Arc<Mapping>,
    pub(super) hold: Option<Hold>,
    pub(super) offset: u64,
    pub(super) bytes: u64,
    pub(super) staging: Arc<Staging>,
}

/// A failure of this host's part of a READ: a registration, a GPU context, the
/// agent, a span that does not fit. A failure of a task's sources on other
/// hosts is why they cannot be read, with the message that tells it.
fn copy(message: String) -> (TaskFailure, String) {
    (TaskFailure::Copy, message)
}

impl Network {
    /// No agent yet; the agent takes `transports` once it starts, and the Transfer Engine is
    /// reached at `node`, the node's name in its deployment.
    #[cfg(test)]
    pub(super) fn new(
        transports: Transports,
        node: String,
        peer_staging_bytes: Option<u64>,
        reader: Option<PeerReader>,
    ) -> Self {
        Self::with_fabric_cache(
            transports,
            node,
            peer_staging_bytes,
            reader,
            Arc::new(FabricCache::new()),
        )
    }

    pub(super) fn with_fabric_cache(
        transports: Transports,
        node: String,
        peer_staging_bytes: Option<u64>,
        reader: Option<PeerReader>,
        fabric_cache: Arc<FabricCache>,
    ) -> Self {
        Self::with_max_hosts(
            transports,
            node,
            peer_staging_bytes,
            reader,
            MAX_HOSTS,
            fabric_cache,
        )
    }

    #[cfg(test)]
    pub(super) fn new_tcp(
        node: String,
        peer_staging_bytes: Option<u64>,
        reader: Option<PeerReader>,
    ) -> Self {
        let mut net = Self::with_max_hosts(
            Transports::Selected,
            node,
            peer_staging_bytes,
            reader,
            MAX_HOSTS,
            Arc::new(FabricCache::new()),
        );
        net.force_tcp = true;
        net
    }

    fn with_max_hosts(
        transports: Transports,
        node: String,
        peer_staging_bytes: Option<u64>,
        reader: Option<PeerReader>,
        max_hosts: usize,
        fabric_cache: Arc<FabricCache>,
    ) -> Self {
        Self {
            transports,
            node,
            peer_staging_bytes,
            reader,
            agent: TryOnce::new(),
            engine: TryOnce::new(),
            tcp: TryOnce::new(),
            force_tcp: false,
            hosts: Mutex::new(HostsTable::new(max_hosts)),
            fabric_unreachable: Mutex::new(HashSet::new()),
            secrets: Mutex::new(HashMap::new()),
            fabric_cache,
            watchers: Arc::new(Watchers::default()),
        }
    }

    /// Whether cross-host data-plane transfers use the built-in TCP transport instead of RDMA
    /// (true under `Transports::Selected` when this host has no active, addressed RDMA port under
    /// `/sys/class/infiniband`, or when forced in tests). Explicit `Transports::Rdma` never
    /// silently falls back to TCP.
    pub(super) fn uses_tcp_data_plane(&self) -> bool {
        self.force_tcp || (self.transports == Transports::Selected && !ports::has_usable_fabric())
    }

    /// The process's built-in TCP data-plane engine, started lazily on first use.
    pub(super) fn tcp_engine(&self) -> Result<&tcp::Engine, String> {
        self.tcp.get_or_try_init(|| {
            let engine = tcp::Engine::new(&self.node)
                .map_err(|error| format!("starting the TCP data-plane engine: {error}"))?;
            tracing::info!(
                endpoint = engine.advertised_addr(),
                "started the built-in TCP cross-host data-plane engine (no usable RDMA ports)"
            );
            Ok(engine)
        })
    }

    /// Process-wide lifecycle-bound NVLink fabric import cache.
    pub(super) fn fabric_cache(&self) -> &Arc<FabricCache> {
        &self.fabric_cache
    }

    /// Ensures a live `Request::WatchFabric` invalidation watcher is connected to
    /// `(endpoint, deployment)` and returns the [`CacheToken`] captured *before* `Request::Expose`.
    /// Returns `None` when no `PeerReader` is configured, the peer is fabric-unreachable, the peer
    /// speaks an older protocol (`< FABRIC_IMPORT_CACHE`), or connecting fails.
    fn ensure_fabric_watcher(
        &self,
        endpoint: &str,
        deployment: &str,
        cancelled: &AtomicBool,
    ) -> Option<CacheToken> {
        let reader = self.reader?;
        if !self.fabric_reachable(endpoint) {
            return None;
        }
        let scope: WatcherScope = (endpoint.to_owned(), deployment.to_owned());

        {
            let mut state = ::service::lock(&self.watchers.state);
            loop {
                if state.shutting_down || cancelled.load(Ordering::Acquire) {
                    return None;
                }
                match state.slots.get(&scope) {
                    Some(WatcherSlotState::Active { epoch, .. }) => {
                        let epoch = *epoch;
                        drop(state);
                        return self.fabric_cache.capture_token(&scope, epoch);
                    }
                    Some(WatcherSlotState::Unsupported) => return None,
                    Some(WatcherSlotState::Connecting) => {
                        state = ::service::wait(&self.watchers.changed, state);
                    }
                    None => {
                        state
                            .slots
                            .insert(scope.clone(), WatcherSlotState::Connecting);
                        break;
                    }
                }
            }
        }

        let clear_connecting = || {
            let mut state = ::service::lock(&self.watchers.state);
            if matches!(state.slots.get(&scope), Some(WatcherSlotState::Connecting)) {
                state.slots.remove(&scope);
            }
            self.watchers.changed.notify_all();
        };

        let Ok(secret) = self.secret(deployment) else {
            clear_connecting();
            return None;
        };
        let mut client = match Client::connect_peer(endpoint, deployment, &secret) {
            Ok(client) => client,
            Err(error) => {
                tracing::debug!(%error, endpoint, deployment, "connecting fabric watcher failed");
                clear_connecting();
                return None;
            }
        };
        match client.watch_fabric(deployment.to_owned(), reader) {
            Ok(false) => {
                let mut state = ::service::lock(&self.watchers.state);
                if matches!(state.slots.get(&scope), Some(WatcherSlotState::Connecting)) {
                    state
                        .slots
                        .insert(scope.clone(), WatcherSlotState::Unsupported);
                }
                self.watchers.changed.notify_all();
                return None;
            }
            Err(error) => {
                tracing::debug!(%error, endpoint, deployment, "subscribing fabric watcher failed");
                clear_connecting();
                return None;
            }
            Ok(true) => {}
        }

        let Ok((shutdown_read, shutdown_write)) = rustix::pipe::pipe() else {
            clear_connecting();
            return None;
        };
        let shutdown_write = Arc::new(shutdown_write);
        let (epoch, token) = self.fabric_cache.activate_scope(&scope);
        let cache = Arc::clone(&self.fabric_cache);
        let watchers = Arc::clone(&self.watchers);
        let thread_scope = scope.clone();
        let spawned = platform::background::spawn(
            std::thread::Builder::new().name("hlse-fabric-watch".into()),
            Admission::Immediate,
            move |background| {
                run_fabric_watcher(
                    background,
                    client,
                    shutdown_read,
                    cache,
                    watchers,
                    thread_scope,
                    epoch,
                );
            },
        );
        let Ok(handle) = spawned else {
            self.fabric_cache.deactivate_scope(&scope, epoch);
            clear_connecting();
            return None;
        };

        let mut state = ::service::lock(&self.watchers.state);
        if state.shutting_down {
            let _ = rustix::io::write(&*shutdown_write, b"x");
            if matches!(state.slots.get(&scope), Some(WatcherSlotState::Connecting)) {
                state.slots.remove(&scope);
            }
            state.handles.push(handle);
            self.watchers.changed.notify_all();
            return None;
        }
        state.slots.insert(
            scope,
            WatcherSlotState::Active {
                epoch,
                shutdown: shutdown_write,
            },
        );
        state.handles.push(handle);
        self.watchers.changed.notify_all();
        Some(token)
    }

    /// The transport policy configured for this process's NIXL agent (`Transports::Selected` vs
    /// `Transports::Rdma`).
    pub(super) fn transports(&self) -> Transports {
        self.transports
    }

    /// The peer secret of `deployment`, which this process's connections to other hosts'
    /// servers for the deployment's tasks prove from now on ([`Event::Peers`]).
    ///
    /// [`Event::Peers`]: ::storage::protocol::Event::Peers
    pub(super) fn admit(&self, deployment: String, secret: PeerSecret) {
        ::service::lock(&self.secrets).insert(deployment, secret);
    }

    /// The peer secret of `deployment`, as the server stated it.
    fn secret(&self, deployment: &str) -> Result<PeerSecret, (TaskFailure, String)> {
        ::service::lock(&self.secrets)
            .get(deployment)
            .copied()
            .ok_or_else(|| {
                copy(format!(
                    "the server stated no peer secret of {deployment}, which another host's \
                     server asks this host to prove"
                ))
            })
    }

    /// The process's Transfer Engine, started at the first call: other nodes' engines reach it
    /// at the node's name in the deployment, its entry of `hosts` (as the Mooncake connector
    /// names the node), and the port it picks; transient startup failures are retried by
    /// subsequent callers.
    pub(super) fn engine(&self) -> Result<&mooncake::Engine, String> {
        self.engine.get_or_try_init(|| {
            let engine = mooncake::Topology::of_host()
                .and_then(|topology| mooncake::Engine::new(&self.node, &topology))
                .map_err(|error| format!("starting the Transfer Engine: {error}"))?;
            tracing::info!(segment = engine.name(), "started the Transfer Engine");
            Ok(engine)
        })
    }

    /// Registers a raw mapped storage range `[address, address + len)` with the agent or engine of
    /// `transport`.
    ///
    /// # Safety
    ///
    /// `[address, address + len)` must stay mapped (and writable when `writable` is true) until
    /// after the returned [`RegisteredRange`] drops, with no Rust references aliasing its bytes.
    pub(super) unsafe fn register_memory(
        &self,
        transport: Transport,
        kind: MemoryKind,
        address: u64,
        len: usize,
        writable: bool,
    ) -> Result<RegisteredRange, String> {
        if self.uses_tcp_data_plane() {
            let engine = self.tcp_engine()?;
            // SAFETY: forwarded from caller.
            return unsafe {
                <tcp::Engine as RdmaTransport>::register(engine, kind, address, len, writable)
            }
            .map(RegisteredRange::Tcp)
            .map_err(|error| format!("registering TCP storage: {error}"));
        }
        match transport {
            Transport::Nixl => {
                let agent = self.agent()?;
                // SAFETY: forwarded from caller.
                unsafe {
                    <super::nixl::Agent as super::transport::Transport>::register(
                        agent, kind, address, len, writable,
                    )
                }
                .map(RegisteredRange::Nixl)
                .map_err(|error| format!("registering storage: {error}"))
            }
            Transport::Mooncake => {
                let engine = self.engine()?;
                // SAFETY: forwarded from caller.
                unsafe {
                    <super::mooncake::Engine as super::transport::Transport>::register(
                        engine, kind, address, len, writable,
                    )
                }
                .map(RegisteredRange::Mooncake)
                .map_err(|error| format!("registering storage: {error}"))
            }
        }
    }

    /// Registers `mapped`, an allocation of this host, with the agent or engine of `transport`,
    /// returning its [`RegionHandle`]: device storage in its GPU's session (held by `hold`), host
    /// storage with the allocation. Each registration is made once, at first use.
    pub(super) fn register_local(
        &self,
        background: &Background,
        transport: Transport,
        mapped: &Mapping,
        hold: Option<&Hold>,
    ) -> Result<RegionHandle, String> {
        match hold {
            Some(hold) => hold.session(background)?.device_region(
                background,
                transport,
                mapped,
                |address, len| {
                    // SAFETY: `Session::device_region` keeps the device mapping until after the
                    // returned RDMA registration drops (`Live`'s field order and `Session::forget`);
                    // the Transfer Server holds no Rust reference to the device bytes.
                    unsafe {
                        self.register_memory(transport, MemoryKind::Device, address, len, true)
                    }
                },
            ),
            None => mapped.host_region(transport, |address, len, writable| {
                // SAFETY: `Mapping::host_region` keeps `host` valid (and writable when `writable`)
                // until after the returned RDMA registration drops (`remote` is declared before
                // `host`); the Transfer Server holds no Rust reference to the mapped bytes.
                unsafe { self.register_memory(transport, MemoryKind::Host, address, len, writable) }
            }),
        }
    }

    /// Registers a single fixed-stride segment `seg_idx` of host allocation `mapped` for
    /// `transport`, returning `(RegionHandle, seg_start)` so sparse host-region `memfd`s only
    /// pin segments actually reached by cross-host transfers.
    pub(super) fn register_local_host_segment(
        &self,
        transport: Transport,
        mapped: &Mapping,
        seg_idx: usize,
        segment_bytes: usize,
    ) -> Result<(RegionHandle, u64), String> {
        mapped.host_region_segment(
            transport,
            seg_idx,
            segment_bytes,
            |address, len, writable| {
                // SAFETY: `Mapping::host_region_segment` keeps `host` valid (and writable when
                // `writable`) until after every segment registration in `remote_segments` drops
                // (`remote_segments` is declared before `host`); distinct segments never overlap
                // and the Transfer Server holds no Rust reference to the mapped bytes.
                unsafe { self.register_memory(transport, MemoryKind::Host, address, len, writable) }
            },
        )
    }

    /// Exports this process's peer-discovery metadata for `transport` (NIXL agent metadata blob,
    /// Mooncake Transfer Engine segment name bytes, or tagged TCP data-plane metadata).
    pub(super) fn export_metadata(&self, transport: Transport) -> Result<Vec<u8>, String> {
        if self.uses_tcp_data_plane() {
            return self
                .tcp_engine()?
                .export_metadata()
                .map_err(|error| format!("exporting the TCP data-plane metadata: {error}"));
        }
        match transport {
            Transport::Nixl => self
                .agent()?
                .export_metadata()
                .map_err(|error| format!("exporting the NIXL agent's metadata: {error}")),
            Transport::Mooncake => self
                .engine()?
                .export_metadata()
                .map_err(|error| format!("exporting the Transfer Engine's metadata: {error}")),
        }
    }

    /// Posts a batch of 2D row-strided RDMA READs sharing compatible remote targets, returning the
    /// in-flight [`ActiveTransfer`] handle.
    pub(super) fn post_reads(
        &self,
        endpoint: &str,
        items: &[Span<&RemoteTarget, RegionHandle>],
    ) -> Result<ActiveTransfer, String> {
        let Some(first) = items.first() else {
            return Err(format!(
                "posting an empty transfer batch with {endpoint} is invalid"
            ));
        };
        first.source.post_reads(self, endpoint, items)
    }

    /// The process's NIXL agent, started at the first call; transient startup failures are
    /// retried by subsequent callers.
    pub(super) fn agent(&self) -> Result<&nixl::Agent, String> {
        self.agent.get_or_try_init(|| {
            let name =
                nixl::agent_name().map_err(|error| format!("naming a NIXL agent: {error}"))?;
            let backend = nixl::Backend::of_host(self.transports)
                .map_err(|error| format!("starting a NIXL agent: {error}"))?;
            let agent = nixl::Agent::new(&name, &backend)
                .map_err(|error| format!("starting a NIXL agent: {error}"))?;
            tracing::info!(agent = name, "started the NIXL agent");
            Ok(agent)
        })
    }

    /// Asks each peer host referenced by `moves` to expose its regions (deduplicated per
    /// endpoint, deployment, and transport), returning the resolved remote sources and the
    /// exposure leases to release when the task ends. Groups listed in `fabric_only_groups` request
    /// a zero-staging NVLink fabric exposure (`Request::Expose { fabric_only: true }`). On error
    /// or unwind, every already-acquired exposure is automatically deregistered via RAII guards.
    pub(super) fn expose_sources(
        &self,
        moves: &[Inbound],
        fabric_only_groups: &HashSet<(String, String, Transport)>,
        cancelled: &AtomicBool,
    ) -> Result<(ExposedSources, Vec<Lease>), (TaskFailure, String)> {
        let mut leases = LeaseBatchGuard::new(self);
        let sources = self.expose_wanted(moves, fabric_only_groups, cancelled, &mut leases)?;
        Ok((sources, leases.into_leases()))
    }

    fn expose_wanted(
        &self,
        moves: &[Inbound],
        fabric_only_groups: &HashSet<(String, String, Transport)>,
        cancelled: &AtomicBool,
        leases: &mut LeaseBatchGuard<'_>,
    ) -> Result<ExposedSources, (TaskFailure, String)> {
        if cancelled.load(Ordering::Acquire) {
            return Err(copy("the task was cancelled while exposing regions".into()));
        }
        // The byte ranges each move reaches of each region of each host's deployment, by the
        // transport they cross by: one exposure each, of the ranges its moves reach and no others.
        type ExposureKey = (String, String, Transport);
        let mut wanted: HashMap<ExposureKey, HashMap<Region, Vec<(u64, u64)>>> = HashMap::new();
        for inbound in moves {
            let end = move_extent(inbound)
                .and_then(|extent| inbound.remote_offset.checked_add(extent))
                .ok_or_else(|| copy("a span's rows overflow".into()))?;
            wanted
                .entry((
                    inbound.endpoint.clone(),
                    inbound.deployment.clone(),
                    inbound.transport,
                ))
                .or_default()
                .entry(inbound.region.clone())
                .or_default()
                .push((inbound.remote_offset, end));
        }

        let mut sources: ExposedSources = HashMap::new();
        for ((endpoint, deployment, transport), regions) in wanted {
            if cancelled.load(Ordering::Acquire) {
                return Err(copy("the task was cancelled while exposing regions".into()));
            }
            let fabric_only =
                fabric_only_groups.contains(&(endpoint.clone(), deployment.clone(), transport));
            let extents: Vec<Extent> = regions
                .into_iter()
                .flat_map(|(region, reached)| {
                    coalesced(reached.into_iter())
                        .into_iter()
                        .map(move |(start, end)| Extent {
                            region: region.clone(),
                            offset: start,
                            bytes: end - start,
                        })
                })
                .collect();
            let bytes = extents.iter().map(|extent| extent.bytes).sum();
            // Capture the watcher token strictly *before* issuing `Request::Expose` so any
            // interleaving `Event::EvictFabric` or watcher disconnect invalidates promotion.
            let cache_token = self.ensure_fabric_watcher(&endpoint, &deployment, cancelled);
            let (lease, ranges) = self.expose(
                &endpoint,
                &deployment,
                (extents.clone(), bytes),
                transport,
                fabric_only,
                cancelled,
            )?;
            leases.push(lease);
            if ranges.len() != extents.len() {
                return Err(copy(format!(
                    "{endpoint} exposed {} of {} ranges",
                    ranges.len(),
                    extents.len()
                )));
            }
            for (extent, (range, reach)) in extents.into_iter().zip(ranges) {
                if range.bytes != extent.bytes {
                    return Err(copy(format!(
                        "{endpoint} exposed {} bytes of a range of {}",
                        range.bytes, extent.bytes
                    )));
                }
                let source = Source {
                    end: LinkEnd::Remote {
                        endpoint: endpoint.clone(),
                        gpu: match range.end {
                            LinkEnd::Device { gpu } => Some(gpu),
                            _ => None,
                        },
                    },
                    reach,
                    offset: extent.offset,
                    len: range.bytes,
                    endpoint: endpoint.clone(),
                    fabric: range.fabric,
                    cache_token: cache_token.clone(),
                };
                sources
                    .entry((
                        endpoint.clone(),
                        deployment.clone(),
                        transport,
                        extent.region,
                    ))
                    .or_default()
                    .push(Arc::new(source));
            }
        }
        Ok(sources)
    }

    /// Ends one peer exposure on `reservation`'s slot over its persistent multiplexed peer
    /// channel, reconnecting once if the cached TCP connection closed so the lender receives
    /// explicit `Request::Unexpose` stop proof even across transient disconnects, then releases
    /// `reservation` (unreserving its staging bytes) and prunes a disconnected idle slot.
    fn unexpose_lease(
        &self,
        reservation: StagingSlotGuard,
        endpoint: &str,
        deployment: &str,
        exposure: u64,
    ) {
        let disconnected = if let Some(slot) = reservation.slot() {
            match self.secret(deployment) {
                Ok(secret) => {
                    let ended = slot.call_rpc(
                        endpoint,
                        (deployment, &secret),
                        self.reader,
                        Request::Unexpose {
                            exposure,
                            reader: self.reader,
                        },
                        true,
                        None,
                    );
                    if let Err((error, _)) = ended {
                        tracing::warn!(%error, endpoint, exposure, "ending an exposure failed");
                    }
                    !slot.is_connected()
                }
                Err((_, message)) => {
                    tracing::warn!(
                        error = %message,
                        endpoint,
                        exposure,
                        "ending an exposure failed"
                    );
                    !slot.is_connected()
                }
            }
        } else {
            if let Ok(secret) = self.secret(deployment)
                && let Ok(mut client) = Client::connect_peer(endpoint, deployment, &secret)
                && let Err(error) = client.unexpose_as(exposure, self.reader)
            {
                tracing::warn!(
                    %error,
                    endpoint,
                    exposure,
                    "ending an exposure without a cached peer slot failed"
                );
            }
            false
        };
        reservation.release();
        if disconnected {
            self.prune_disconnected(endpoint);
        }
    }

    /// End `leases`, the exposures of other hosts a task READ from. Reconnects once on a closed
    /// peer connection so revoked fabric exposures on the lender receive explicit `Unexpose`
    /// proof.
    pub(super) fn unexpose(&self, leases: Vec<Lease>) {
        for lease in leases {
            self.unexpose_lease(
                lease.reservation,
                &lease.endpoint,
                &lease.deployment,
                lease.exposure,
            );
        }
    }

    /// Retires the tainted peer TCP connection generation(s) for `leases` of a `TaskStatus::Lost`
    /// task and releases their local staging byte reservations so future tasks targeting the same
    /// peer open a clean remote `ClientId`/staging and never deadlock in `HostSlot::reserve`.
    pub(super) fn abandon_lost(&self, leases: Vec<Lease>) {
        for lease in leases {
            let disconnected = if let Some(slot) = lease
                .reservation
                .slot()
                .or_else(|| self.existing_host(&lease.endpoint))
            {
                if lease.conn_gen > 0 {
                    slot.retire_connection_gen(&lease.deployment, lease.conn_gen);
                }
                !slot.is_connected()
            } else {
                false
            };
            lease.reservation.release();
            if disconnected {
                self.prune_disconnected(&lease.endpoint);
            }
        }
    }

    /// Wakes every helper queued for a peer exposure so tasks marked cancelled exit immediately.
    pub(super) fn notify_cancel(&self) {
        let slots: Vec<Arc<HostSlot>> = ::service::lock(&self.hosts)
            .entries
            .values()
            .map(|entry| Arc::clone(&entry.slot))
            .collect();
        for slot in slots {
            // Acquire and release the slot mutex briefly so a waiter checking `cancelled` just
            // before entering `wait()` cannot miss the wakeup.
            let _guard = ::service::lock(&slot.state);
            slot.available.notify_all();
        }
        {
            let _guard = ::service::lock(&self.watchers.state);
            self.watchers.changed.notify_all();
        }
    }

    /// Whether importing an NVLink fabric handle from `endpoint` has not previously failed.
    pub(super) fn fabric_reachable(&self, endpoint: &str) -> bool {
        !::service::lock(&self.fabric_unreachable).contains(endpoint)
    }

    /// Records that importing an NVLink fabric handle from `endpoint` failed so subsequent
    /// transfers skip fabric import and use NIXL READ directly until the peer is pruned.
    pub(super) fn mark_fabric_unreachable(&self, endpoint: &str) {
        ::service::lock(&self.fabric_unreachable).insert(endpoint.to_owned());
        self.fabric_cache.evict_endpoint(endpoint);
    }

    /// The host whose Storage Server listens at `endpoint`, evicting idle LRU entries when the
    /// bounded table exceeds capacity.
    fn host(&self, endpoint: &str) -> Arc<HostSlot> {
        let (slot, evicted, forgotten) = ::service::lock(&self.hosts).get_or_insert(endpoint);
        // Drop evicted slots (joining their peer RPC threads) and forget NIXL peers outside lock.
        drop(evicted);
        self.forget_peers(forgotten);
        slot
    }

    /// An existing cached slot for `endpoint`, if present.
    fn existing_host(&self, endpoint: &str) -> Option<Arc<HostSlot>> {
        ::service::lock(&self.hosts).get(endpoint)
    }

    /// Removes a disconnected idle entry for `endpoint`, clears any cached fabric-unreachable
    /// entry for that peer, and forgets any NIXL peer it cached.
    fn prune_disconnected(&self, endpoint: &str) {
        ::service::lock(&self.fabric_unreachable).remove(endpoint);
        {
            let mut state = ::service::lock(&self.watchers.state);
            state.slots.retain(|(ep, _), slot| {
                !(ep == endpoint && matches!(slot, WatcherSlotState::Unsupported))
            });
        }
        let pruned = ::service::lock(&self.hosts).prune_if_disconnected(endpoint);
        if let Some((slot, peer)) = pruned {
            // Drop the pruned slot (joining its peer RPC thread) outside `self.hosts`.
            drop(slot);
            if let Some(peer) = peer {
                self.forget_peers(vec![peer]);
            }
        }
    }

    /// Forgets evicted or pruned NIXL peers if the NIXL agent is already initialized.
    fn forget_peers(&self, peers: Vec<String>) {
        if peers.is_empty() {
            return;
        }
        let Some(agent) = self.agent.get() else {
            return;
        };
        for peer in peers {
            if let Err(error) = agent.forget_peer(&peer) {
                tracing::warn!(%error, peer, "forgetting an evicted NIXL peer failed");
            }
        }
    }

    /// Have the Storage Server at `endpoint` expose `ranges` of `deployment`'s regions over
    /// `transport`, and load what reaches the agent that registered them: returns that agent as
    /// this process reaches it, the exposure and each range's registration. A server that cannot
    /// be reached fails it as [`TaskFailure::Unreachable`], one that refuses as
    /// [`TaskFailure::Refused`] with its error's kind.
    fn expose(
        &self,
        endpoint: &str,
        deployment: &str,
        (ranges, bytes): (Vec<Extent>, u64),
        transport: Transport,
        fabric_only: bool,
        cancelled: &AtomicBool,
    ) -> Result<ExposedRanges, (TaskFailure, String)> {
        if cancelled.load(Ordering::Acquire) {
            return Err(copy(
                "the task was cancelled before exposing regions".into(),
            ));
        }
        let secret = self.secret(deployment)?;
        let slot = self.host(endpoint);
        let reserve_bytes = if fabric_only { 0 } else { bytes };
        let reservation =
            match slot.reserve_guard(reserve_bytes, self.peer_staging_bytes, cancelled) {
                Ok(reservation) => reservation,
                Err(cancelled) => {
                    drop(slot);
                    self.prune_disconnected(endpoint);
                    return Err(cancelled);
                }
            };
        drop(slot);
        // Own the linear staging reservation—and, as soon as the peer returns an exposure id, the
        // remote exposure—in an RAII guard. Any error or unwind after `call_rpc` automatically
        // sends `Unexpose(exposure)` on the multiplexed channel and releases `reservation`.
        let mut guard = ExposureGuard::reserved(self, endpoint, deployment, reservation);
        let (exposure, conn_gen, resolved) = {
            let slot_ref = guard
                .slot_clone()
                .ok_or_else(|| copy("exposure guard lost its peer slot".into()))?;
            tracing::debug!(
                endpoint,
                deployment,
                ranges = ranges.len(),
                fabric_only,
                "asking another host to expose ranges"
            );
            let outcome = slot_ref
                .call_rpc(
                    endpoint,
                    (deployment, &secret),
                    self.reader,
                    Request::Expose {
                        deployment: deployment.to_owned(),
                        ranges,
                        transport,
                        reader: self.reader,
                        fabric_only,
                    },
                    false,
                    Some(cancelled),
                )
                .map_err(|(error, was_cancelled)| {
                    if was_cancelled {
                        return copy(error.to_string());
                    }
                    let failure = match &error {
                        ::storage::Error::Server { kind, .. } => {
                            TaskFailure::Refused { kind: *kind }
                        }
                        ::storage::Error::Io(_) | ::storage::Error::Protocol(_) => {
                            TaskFailure::Unreachable
                        }
                        _ => TaskFailure::Copy,
                    };
                    let message =
                        format!("{endpoint} did not expose the regions of {deployment}: {error}");
                    (failure, message)
                })?;
            let PeerRpcOutcome::Exposed {
                exposure,
                metadata,
                regions: ranges,
                conn_gen,
            } = outcome
            else {
                return Err((
                    TaskFailure::Unreachable,
                    format!("{endpoint} returned an unexpected response to expose"),
                ));
            };
            guard.arm(exposure);

            let resolved = if fabric_only
                && metadata.is_empty()
                && !ranges.is_empty()
                && ranges.iter().all(|range| range.fabric.is_some())
            {
                // The peer served a zero-staging NVLink fabric-only exposure: no NIXL or Mooncake
                // metadata load needed.
                tracing::debug!(
                    endpoint,
                    exposure,
                    regions = ranges.len(),
                    "another host exposed fabric-only regions without RDMA staging"
                );
                ranges
                    .into_iter()
                    .map(|range| (range, RemoteTarget::FabricOnly))
                    .collect()
            } else if let Some((addr, token)) = tcp::parse_metadata(&metadata) {
                tracing::debug!(
                    endpoint,
                    exposure,
                    tcp_peer = addr,
                    regions = ranges.len(),
                    "another host exposed regions over the built-in TCP data plane"
                );
                ranges
                    .into_iter()
                    .map(|range| {
                        let target = RemoteTarget::Tcp(TcpEndpoint {
                            addr: addr.clone(),
                            token,
                            key: range.key,
                            offset: range.address,
                            len: range.bytes,
                        });
                        (range, target)
                    })
                    .collect()
            } else if transport == Transport::Mooncake {
                // The metadata is the engine's segment name, opened afresh so that its description
                // states the regions just registered.
                let name = String::from_utf8(metadata).map_err(|_| {
                    copy(format!("{endpoint} named its Transfer Engine in no UTF-8"))
                })?;
                let engine = self.engine().map_err(copy)?;
                let segment = engine.open(&name).map_err(|error| {
                    copy(format!(
                        "opening the Transfer Engine segment {name} of {endpoint}: {error}"
                    ))
                })?;
                tracing::debug!(
                    endpoint,
                    exposure,
                    segment = name,
                    regions = ranges.len(),
                    "another host exposed regions"
                );
                ranges
                    .into_iter()
                    .map(|range| {
                        let target = RemoteTarget::Mooncake(MooncakeEndpoint {
                            segment,
                            address: range.address,
                        });
                        (range, target)
                    })
                    .collect()
            } else {
                // Fast path: check cached NIXL peer metadata under a brief lock; on miss, invoke
                // `agent.load_peer` and `agent.forget_peer` completely outside any slot lock.
                let peer = match slot_ref.cached_nixl_peer(&metadata) {
                    Some(peer) => peer,
                    None => {
                        let agent = self.agent().map_err(copy)?;
                        let peer = agent.load_peer(&metadata).map_err(|error| {
                            copy(format!(
                                "loading the metadata of the NIXL agent of {endpoint}: {error}"
                            ))
                        })?;
                        if let Some(previous) = slot_ref.update_nixl_peer(peer.clone(), metadata) {
                            // The host's Transfer Server restarted, and its previous agent ended
                            // with it.
                            if let Err(error) = agent.forget_peer(&previous) {
                                tracing::warn!(
                                    %error,
                                    peer = previous,
                                    "forgetting an ended NIXL agent failed"
                                );
                            }
                        }
                        peer
                    }
                };
                tracing::debug!(
                    endpoint,
                    exposure,
                    peer,
                    regions = ranges.len(),
                    "another host exposed regions"
                );
                let mut resolved = Vec::with_capacity(ranges.len());
                for range in ranges {
                    let region = source_region(&range).map_err(copy)?;
                    let target = RemoteTarget::Nixl(NixlEndpoint {
                        peer: peer.clone(),
                        region,
                    });
                    resolved.push((range, target));
                }
                resolved
            };
            (exposure, conn_gen, resolved)
        };
        Ok((guard.into_lease(exposure, conn_gen), resolved))
    }
}

/// RAII guard for a single in-flight peer exposure acquisition.
///
/// Created immediately after [`HostSlot::reserve_guard`] and armed with the peer's `exposure` id
/// the instant `call_rpc` succeeds. Dropping without [`Self::into_lease`] releases the remote
/// exposure (`Unexpose { exposure }`) if armed, releases the linear [`StagingSlotGuard`], and
/// prunes a disconnected slot.
struct ExposureGuard<'a> {
    network: &'a Network,
    endpoint: &'a str,
    deployment: &'a str,
    reservation: Option<StagingSlotGuard>,
    exposure: Option<u64>,
}

impl<'a> ExposureGuard<'a> {
    fn reserved(
        network: &'a Network,
        endpoint: &'a str,
        deployment: &'a str,
        reservation: StagingSlotGuard,
    ) -> Self {
        Self {
            network,
            endpoint,
            deployment,
            reservation: Some(reservation),
            exposure: None,
        }
    }

    fn slot_clone(&self) -> Option<Arc<HostSlot>> {
        self.reservation.as_ref().and_then(StagingSlotGuard::slot)
    }

    fn arm(&mut self, exposure: u64) {
        self.exposure = Some(exposure);
    }

    fn into_lease(mut self, exposure: u64, conn_gen: u64) -> Lease {
        let reservation = self.reservation.take().unwrap_or(StagingSlotGuard {
            slot: None,
            bytes: 0,
        });
        let _ = self.exposure.take();
        Lease {
            endpoint: self.endpoint.to_owned(),
            deployment: self.deployment.to_owned(),
            exposure,
            conn_gen,
            reservation,
        }
    }
}

impl Drop for ExposureGuard<'_> {
    fn drop(&mut self) {
        let Some(reservation) = self.reservation.take() else {
            return;
        };
        if let Some(exposure) = self.exposure.take() {
            self.network
                .unexpose_lease(reservation, self.endpoint, self.deployment, exposure);
        } else {
            reservation.release();
            self.network.prune_disconnected(self.endpoint);
        }
    }
}

/// RAII guard for the leases accumulated across all peers during [`Network::expose_sources`].
/// Dropping without [`Self::into_leases`] releases every already-acquired exposure.
struct LeaseBatchGuard<'a> {
    network: &'a Network,
    leases: Vec<Lease>,
}

impl<'a> LeaseBatchGuard<'a> {
    fn new(network: &'a Network) -> Self {
        Self {
            network,
            leases: Vec::new(),
        }
    }

    fn push(&mut self, lease: Lease) {
        self.leases.push(lease);
    }

    fn into_leases(mut self) -> Vec<Lease> {
        std::mem::take(&mut self.leases)
    }
}

impl Drop for LeaseBatchGuard<'_> {
    fn drop(&mut self) {
        if !self.leases.is_empty() {
            self.network.unexpose(std::mem::take(&mut self.leases));
        }
    }
}

/// Place `ranges` for one exposure to another host, each in its peer's staging at the range's
/// end ([`Exposing::staging`]), registered with `network`'s agent of `transport`, copying each
/// range into its place. Returns the agent's metadata, which carries the stagings' registrations
/// (a Transfer Engine's segment name, whose description the other side fetches when it opens it),
/// each range's place, in order, and the [`Exposure`] that holds them until the server ends it.
/// On a failure nothing of it stays placed.
pub(super) fn register(
    background: &Background,
    contexts: &Contexts,
    staging_streams: &Arc<StagingStreams>,
    network: &Network,
    ranges: Vec<Exposing>,
    transport: Transport,
) -> Result<(Vec<u8>, Vec<Registration>, Exposure), String> {
    // Validate every range upfront before taking any staging slots.
    for range in &ranges {
        if range
            .offset
            .checked_add(range.bytes)
            .is_none_or(|end| end > range.mapped.bytes())
            || range.bytes == 0
        {
            return Err(format!(
                "an exposed range of {} bytes at {} lies outside its allocation of {} bytes",
                range.bytes,
                range.offset,
                range.mapped.bytes()
            ));
        }
        if range.hold.is_none() && range.mapped.link_end() != LinkEnd::Host {
            return Err("an exposed device allocation is held on no GPU".into());
        }
    }

    // Group indices by `Staging` instance (typically 1 per GPU) so all places on the same staging
    // are allocated under a single staging lock instead of one lock per range.
    let mut group_order: Vec<usize> = Vec::new();
    let mut by_staging: HashMap<usize, Vec<usize>> = HashMap::new();
    for (index, range) in ranges.iter().enumerate() {
        let key = Arc::as_ptr(&range.staging) as usize;
        let indices = by_staging.entry(key).or_insert_with(|| {
            group_order.push(key);
            Vec::new()
        });
        indices.push(index);
    }

    let mut placed_slots: Vec<Option<Place>> = (0..ranges.len()).map(|_| None).collect();
    for key in group_order {
        let Some(indices) = by_staging.remove(&key) else {
            continue;
        };
        let staging = Arc::clone(&ranges[indices[0]].staging);
        let hold = ranges[indices[0]].hold.as_ref();
        let sizes: Vec<u64> = indices.iter().map(|&idx| ranges[idx].bytes).collect();
        let group_places =
            match staging.place_many(background, hold, &sizes, |transport, mapping, hold| {
                network.register_local(background, transport, mapping, hold)
            }) {
                Ok(places) => places,
                Err(error) => {
                    // Return any places already allocated from earlier stagings in one batch.
                    let already: Vec<Place> = placed_slots.into_iter().flatten().collect();
                    staging::release_places(already);
                    return Err(error);
                }
            };
        for (idx, place) in indices.into_iter().zip(group_places) {
            placed_slots[idx] = Some(place);
        }
    }

    let mut exposure = Exposure {
        places: Vec::with_capacity(ranges.len()),
        ranges: Vec::with_capacity(ranges.len()),
        holds: Vec::with_capacity(ranges.len()),
    };
    let mut registered = Vec::with_capacity(ranges.len());
    for (range, place) in ranges.into_iter().zip(placed_slots) {
        let Some(place) = place else {
            return Err("an exposed range was assigned no staging place".into());
        };
        registered.push(
            place
                .region()?
                .protocol_registration(range.mapped.link_end(), range.bytes),
        );
        exposure.places.push(place);
        exposure.ranges.push((range.mapped, range.offset));
        exposure.holds.push(range.hold);
    }
    let staging_ranges: Vec<staging::Range<'_>> = exposure
        .ranges
        .iter()
        .zip(&exposure.holds)
        .map(|((mapped, offset), hold)| staging::Range {
            mapped,
            hold: hold.as_ref(),
            offset: *offset,
        })
        .collect();
    staging::place(
        background,
        contexts,
        staging_streams,
        &staging_ranges,
        &exposure.places,
    )?;
    let metadata = network.export_metadata(transport)?;
    Ok((metadata, registered, exposure))
}

/// A range another host's agent registered, as this agent's READs name it.
fn source_region(range: &Registration) -> Result<nixl::Region, String> {
    let segment = match range.end {
        LinkEnd::Host => nixl::Segment::Host,
        LinkEnd::Device { .. } => nixl::Segment::Device,
        LinkEnd::Remote { .. } => {
            return Err("another host exposed storage it does not hold".into());
        }
    };
    Ok(nixl::Region {
        segment,
        address: range.address,
        key: range.key,
        len: usize::try_from(range.bytes)
            .map_err(|_| "an exposed region exceeds the address space".to_owned())?,
    })
}

/// Background event loop for one remote `(endpoint, deployment)` fabric invalidation watcher.
///
/// Receives lender-pushed [`Event::EvictFabric`] frames, drops matching cached imports, waits for
/// any in-flight references to finish dropping, flushes deferred CUDA unmap/release operations,
/// and acknowledges with [`Request::FabricEvicted`]. On disconnect or shutdown, immediately
/// deactivates the scope and drops every strong-cached import for that lender so no remote GPU
/// allocation is ever pinned past its lifecycle.
fn run_fabric_watcher(
    background: &Background,
    mut client: Client,
    shutdown_read: OwnedFd,
    cache: Arc<FabricCache>,
    watchers: Arc<Watchers>,
    scope: WatcherScope,
    epoch: u64,
) {
    'watch: loop {
        // Drain any events already buffered (for example, frames received while awaiting
        // `Response::Noted` on a prior `fabric_evicted` acknowledgement).
        while let Some((event, _)) = client.next_event() {
            if let Event::EvictFabric { seq, handles } = event {
                cache.evict_handles_and_wait(&scope, epoch, &handles);
                if let Err(error) = platform::reclaim::flush(background) {
                    tracing::warn!(
                        %error,
                        endpoint = %scope.0,
                        deployment = %scope.1,
                        "flushing evicted fabric mappings failed"
                    );
                }
                if let Err(error) = client.fabric_evicted(seq) {
                    tracing::debug!(
                        %error,
                        endpoint = %scope.0,
                        deployment = %scope.1,
                        seq,
                        "acknowledging fabric eviction failed; closing watcher"
                    );
                    break 'watch;
                }
            }
        }

        let client_fd = client.as_fd();
        let shutdown_fd = shutdown_read.as_fd();
        let mut fds = [
            rustix::event::PollFd::new(&client_fd, rustix::event::PollFlags::IN),
            rustix::event::PollFd::new(&shutdown_fd, rustix::event::PollFlags::IN),
        ];
        match rustix::event::poll(&mut fds, None) {
            Ok(_) => {}
            Err(rustix::io::Errno::INTR) => continue,
            Err(_) => break,
        }
        let shutdown_ready = !fds[1].revents().is_empty();
        let client_ready = !fds[0].revents().is_empty();
        if shutdown_ready {
            break;
        }
        if client_ready && client.pump().is_err() {
            break;
        }
    }

    cache.deactivate_scope(&scope, epoch);
    let _ = platform::reclaim::flush(background);
    let mut state = ::service::lock(&watchers.state);
    if matches!(
        state.slots.get(&scope),
        Some(WatcherSlotState::Active { epoch: active, .. }) if *active == epoch
    ) {
        state.slots.remove(&scope);
        watchers.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exposure names the bytes its task's moves reach of each region and no byte between
    /// them: moves that overlap or touch make one range, and a gap stays out of every range.
    #[test]
    fn an_exposure_names_the_bytes_its_moves_reach_and_no_others() {
        let reached = [(64, 128), (0, 32), (32, 48), (100, 200), (300, 310)];
        assert_eq!(
            coalesced(reached.into_iter()),
            vec![(0, 48), (64, 200), (300, 310)]
        );
        let source = Source {
            endpoint: "peer:1".into(),
            end: LinkEnd::Host,
            reach: RemoteTarget::Mooncake(MooncakeEndpoint {
                segment: 0,
                address: 0,
            }),
            offset: 64,
            len: 136,
            fabric: None,
            cache_token: None,
        };
        assert!(source.holds(64, 136));
        assert!(source.holds(100, 50));
        assert!(!source.holds(48, 32), "a move from before the range");
        assert!(!source.holds(190, 20), "a move past the range's end");
        assert!(!source.holds(u64::MAX, 2), "a move that overflows");
    }

    /// Normal task ends (`Complete`, `Cancelled`, `Failed`) return `EndedLeases::Unexpose`, while
    /// `TaskStatus::Lost` returns `EndedLeases::AbandonLost` so its peer connection generation is
    /// rotated and its staging bytes are unreserved rather than leaked forever.
    #[test]
    fn a_lost_task_abandons_its_leases_and_any_other_end_unexposes_them() {
        let lease = |exposure| Lease {
            endpoint: "peer:1".into(),
            deployment: "model".into(),
            exposure,
            conn_gen: 1,
            reservation: StagingSlotGuard::unbacked(4096),
        };
        let mut leases = Leases::default();
        leases.insert(1, vec![lease(10), lease(11)]);
        leases.insert(2, vec![lease(20)]);
        leases.insert(3, vec![lease(30)]);
        leases.insert(4, vec![lease(40)]);

        let lost = TaskStatus::Lost {
            message: "a READ was not seen to end".into(),
        };
        match leases.ended(1, &lost) {
            Some(EndedLeases::AbandonLost(lost_leases)) => {
                let ids: Vec<u64> = lost_leases.iter().map(|l| l.exposure).collect();
                assert_eq!(ids, [10, 11]);
            }
            _ => panic!("lost task must return EndedLeases::AbandonLost"),
        }
        for (task, status, expected) in [
            (2, TaskStatus::Cancelled, 20),
            (3, TaskStatus::Complete, 30),
            (
                4,
                TaskStatus::Failed {
                    failure: TaskFailure::Copy,
                    message: "a READ failed".into(),
                },
                40,
            ),
        ] {
            match leases.ended(task, &status) {
                Some(EndedLeases::Unexpose(ended)) => {
                    let ids: Vec<u64> = ended.iter().map(|l| l.exposure).collect();
                    assert_eq!(ids, [expected]);
                }
                _ => panic!("normal task end must return EndedLeases::Unexpose"),
            }
        }

        // A task's exposures are disposed once at most.
        assert!(leases.ended(1, &TaskStatus::Cancelled).is_none());
        assert!(leases.ended(2, &TaskStatus::Cancelled).is_none());
    }

    /// Reproduces the P0 peer deadlock on `TaskStatus::Lost`: when task 1 consumes the full
    /// `peer_staging_bytes` cap and ends `Lost`, `Network::abandon_lost` closes the tainted TCP
    /// connection (triggering remote `client_gone` -> RDMA deregistration) and unreserves local
    /// staging bytes so task 2 immediately unblocks on a fresh TCP connection (`accepts == 2`).
    #[test]
    fn lost_task_retires_peer_connection_and_unreserves_staging_without_deadlock() {
        use std::sync::atomic::AtomicUsize;

        use ::storage::protocol::{
            ClientMessage, Request, Response, ServerMessage, VERSIONS, Welcome,
        };

        const BYTES: u64 = 8192;
        let metadata = b"cached-nixl-meta-lost-test".to_vec();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_peer = Arc::clone(&accepts);
        let meta_peer = metadata.clone();

        let peer = std::thread::spawn(move || {
            // Connection 1: serves task 1's Expose, then must observe EOF when task 1 ends Lost.
            let (stream1, _) = listener.accept().unwrap();
            accepts_peer.fetch_add(1, Ordering::Relaxed);
            let mut conn1 = ::service::Connection::new(stream1).unwrap();
            let Some(ClientMessage::Hello(hello)) =
                conn1.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Hello 1");
            };
            conn1
                .send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    VERSIONS.newest(),
                )))
                .unwrap();
            let Some(ClientMessage::Request {
                id,
                request: Request::Expose { .. },
            }) = conn1.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Expose 1");
            };
            conn1
                .send(&ServerMessage::Response {
                    id,
                    response: Response::Exposed {
                        exposure: 101,
                        metadata: meta_peer.clone(),
                        regions: vec![Registration {
                            end: LinkEnd::Host,
                            address: 0x1000,
                            bytes: BYTES,
                            key: 1,
                            fabric: None,
                        }],
                    },
                })
                .unwrap();
            assert!(
                matches!(
                    conn1.recv::<ClientMessage>(Duration::from_secs(5)),
                    Ok(None) | Err(_)
                ),
                "lost task must close the tainted peer TCP connection so remote staging deregisters"
            );
            drop(conn1);

            // Connection 2: fresh connection opened for task 2 after task 1's Lost cleanup.
            let (stream2, _) = listener.accept().unwrap();
            accepts_peer.fetch_add(1, Ordering::Relaxed);
            let mut conn2 = ::service::Connection::new(stream2).unwrap();
            let Some(ClientMessage::Hello(hello)) =
                conn2.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Hello 2");
            };
            conn2
                .send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    VERSIONS.newest(),
                )))
                .unwrap();
            let Some(ClientMessage::Request {
                id,
                request: Request::Expose { .. },
            }) = conn2.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Expose 2");
            };
            conn2
                .send(&ServerMessage::Response {
                    id,
                    response: Response::Exposed {
                        exposure: 202,
                        metadata: meta_peer,
                        regions: vec![Registration {
                            end: LinkEnd::Host,
                            address: 0x2000,
                            bytes: BYTES,
                            key: 2,
                            fabric: None,
                        }],
                    },
                })
                .unwrap();
            let Some(ClientMessage::Request {
                id: unexpose_id,
                request: Request::Unexpose { exposure, .. },
            }) = conn2.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Unexpose 2");
            };
            assert_eq!(exposure, 202);
            conn2
                .send(&ServerMessage::Response {
                    id: unexpose_id,
                    response: Response::Unexposed,
                })
                .unwrap();
        });

        // Cap peer staging strictly at `BYTES` so a second concurrent exposure must wait.
        let network = Arc::new(Network::new(
            Transports::Rdma,
            "node".to_owned(),
            Some(BYTES),
            None,
        ));
        network.admit("dep".into(), PeerSecret([5; 32]));
        {
            let slot = network.host(&endpoint);
            let _ = slot.update_nixl_peer("cached-peer".to_owned(), metadata);
        }

        let extent = vec![Extent {
            region: Region::Part {
                region: "kv".to_owned(),
                rank: 0,
            },
            offset: 0,
            bytes: BYTES,
        }];
        let cancelled = AtomicBool::new(false);
        let (lease1, _) = network
            .expose(
                &endpoint,
                "dep",
                (extent.clone(), BYTES),
                Transport::Nixl,
                false,
                &cancelled,
            )
            .unwrap();
        assert_eq!(lease1.conn_gen, 1);
        assert_eq!(
            ::service::lock(&network.existing_host(&endpoint).unwrap().state).exposed,
            BYTES
        );

        // Task 2 blocks in `HostSlot::reserve` while task 1 holds the entire cap.
        let (t2_tx, t2_rx) = std::sync::mpsc::channel();
        let net2 = Arc::clone(&network);
        let ep2 = endpoint.clone();
        let t2 = std::thread::spawn(move || {
            let cancelled = AtomicBool::new(false);
            let (lease2, _) = net2
                .expose(
                    &ep2,
                    "dep",
                    (extent, BYTES),
                    Transport::Nixl,
                    false,
                    &cancelled,
                )
                .unwrap();
            t2_tx.send(lease2).unwrap();
        });
        // Wait until task 2 is queued in `reserve_waiters`.
        {
            let slot = network.existing_host(&endpoint).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while ::service::lock(&slot.state).reserve_waiters.is_empty() {
                assert!(Instant::now() < deadline, "task 2 did not queue on reserve");
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        // Task 1 ends `Lost`: `abandon_lost` must close connection 1 and unreserve `BYTES`,
        // unblocking task 2 on connection 2 without deadlock.
        network.abandon_lost(vec![lease1]);
        let lease2 = t2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("task 2 must unblock after lost task cleanup");
        t2.join().unwrap();
        assert_eq!(lease2.conn_gen, 2);
        network.unexpose(vec![lease2]);
        peer.join().unwrap();

        assert_eq!(accepts.load(Ordering::Relaxed), 2);
        if let Some(slot) = network.existing_host(&endpoint) {
            assert_eq!(::service::lock(&slot.state).exposed, 0);
        }
    }

    /// Even if a `Lease` is dropped directly (for example on panic, unwind, or server shutdown)
    /// without calling `Network::unexpose` or `Network::abandon_lost`, its linear
    /// `StagingSlotGuard` guarantees `HostState::exposed` returns to 0 and wakes waiting tasks.
    #[test]
    fn dropping_lease_releases_staging_reservation_via_raii_guard() {
        const CAP: u64 = 4096;
        let network = Network::new(Transports::Rdma, "node".to_owned(), Some(CAP), None);
        let slot = network.host("peer-raii:41001");
        let running = AtomicBool::new(false);
        let reservation = slot.reserve_guard(CAP, Some(CAP), &running).unwrap();
        let lease = Lease {
            endpoint: "peer-raii:41001".into(),
            deployment: "dep".into(),
            exposure: 1,
            conn_gen: 1,
            reservation,
        };
        assert_eq!(::service::lock(&slot.state).exposed, CAP);

        let waiter_slot = Arc::clone(&slot);
        let waiter = std::thread::spawn(move || {
            let running = AtomicBool::new(false);
            let guard = waiter_slot.reserve_guard(CAP, Some(CAP), &running).unwrap();
            assert_eq!(::service::lock(&waiter_slot.state).exposed, CAP);
            drop(guard);
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while ::service::lock(&slot.state).reserve_waiters.is_empty() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        }

        drop(lease);
        waiter.join().unwrap();
        assert_eq!(::service::lock(&slot.state).exposed, 0);
    }

    /// A task cancelled while queued to expose remote regions returns immediately without
    /// dialing the remote endpoint.
    #[test]
    fn a_cancelled_exposure_bails_before_contacting_the_peer() {
        let network = Network::new(Transports::Rdma, "node".to_owned(), None, None);
        let cancelled = AtomicBool::new(true);
        let result = network.expose(
            "127.0.0.1:1",
            "test",
            (Vec::new(), 0),
            Transport::Nixl,
            false,
            &cancelled,
        );
        assert!(result.is_err());
        assert!(::service::lock(&network.hosts).entries.is_empty());
    }

    /// A task cancelled while awaiting an in-flight peer `Expose` wakes and exits immediately
    /// without waiting for the peer, and when the peer later answers `Response::Exposed` the
    /// channel automatically sends `Request::Unexpose` so no remote exposure leaks.
    #[test]
    fn a_cancelled_exposure_wakes_immediately_while_peer_is_busy() {
        use ::storage::protocol::{
            ClientMessage, Request, Response, ServerMessage, VERSIONS, Welcome,
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (seen_expose_tx, seen_expose_rx) = std::sync::mpsc::channel::<()>();
        let (release_reply_tx, release_reply_rx) = std::sync::mpsc::channel::<()>();

        let peer = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = ::service::Connection::new(stream).unwrap();
            let Some(ClientMessage::Hello(hello)) =
                conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Hello");
            };
            conn.send(&ServerMessage::Welcome(Welcome::of_version(
                &hello,
                VERSIONS.newest(),
            )))
            .unwrap();
            let Some(ClientMessage::Request {
                id,
                request: Request::Expose { .. },
            }) = conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Expose");
            };
            seen_expose_tx.send(()).unwrap();
            release_reply_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            conn.send(&ServerMessage::Response {
                id,
                response: Response::Exposed {
                    exposure: 55,
                    metadata: Vec::new(),
                    regions: Vec::new(),
                },
            })
            .unwrap();
            // Because the caller cancelled before receiving `Exposed`, the channel must emit an
            // automatic cleanup `Unexpose { exposure: 55 }` on the same connection.
            let Some(ClientMessage::Request {
                id: unexpose_id,
                request: Request::Unexpose { exposure, .. },
            }) = conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected automatic cleanup Unexpose");
            };
            conn.send(&ServerMessage::Response {
                id: unexpose_id,
                response: Response::Unexposed,
            })
            .unwrap();
            exposure
        });

        let network = Arc::new(Network::new(
            Transports::Rdma,
            "node".to_owned(),
            None,
            None,
        ));
        network.admit("test".into(), PeerSecret([1; 32]));

        let cancelled = Arc::new(AtomicBool::new(false));
        let waiter_network = Arc::clone(&network);
        let waiter_cancelled = Arc::clone(&cancelled);
        let waiter_endpoint = endpoint.clone();
        let handle = std::thread::spawn(move || {
            waiter_network.expose(
                &waiter_endpoint,
                "test",
                (Vec::new(), 0),
                Transport::Nixl,
                false,
                &waiter_cancelled,
            )
        });

        seen_expose_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("peer should receive Expose");
        cancelled.store(true, Ordering::Release);
        network.notify_cancel();

        let started = std::time::Instant::now();
        let result = handle.join().unwrap();
        assert!(result.is_err());
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "cancelled waiter must not block until the peer replies"
        );

        release_reply_tx.send(()).unwrap();
        assert_eq!(peer.join().unwrap(), 55);
    }

    /// A peer's exposures of one host wait while they would take more than the configured
    /// `peer_staging_bytes` cap of its staging there (unless none is live), go on once a live one
    /// ends, stop waiting when cancelled, and admit without a cap when `peer_staging_bytes` is
    /// `None`.
    #[test]
    fn exposures_wait_for_room_in_the_peer_staging() {
        const CAP: u64 = 128 << 20;
        let network = Arc::new(Network::new(
            Transports::Rdma,
            "node".to_owned(),
            Some(CAP),
            None,
        ));
        let slot = network.host("127.0.0.1:1");
        let running = AtomicBool::new(false);
        // Unbounded (`None`) admits concurrent exposures directly.
        slot.reserve(2 * CAP, None, &running).unwrap();
        slot.reserve(2 * CAP, None, &running).unwrap();
        slot.unreserve(4 * CAP);

        // One exposure larger than the bound goes on alone.
        slot.reserve(2 * CAP, Some(CAP), &running).unwrap();

        let (waited, waiting) = std::sync::mpsc::channel();
        let waiter = Arc::clone(&slot);
        let handle = std::thread::spawn(move || {
            let result = waiter.reserve(1, Some(CAP), &AtomicBool::new(false));
            waited.send(()).unwrap();
            result
        });
        assert!(
            waiting
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "an exposure past the bound waits while another is live"
        );
        slot.unreserve(2 * CAP);
        waiting
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the exposure goes on once the live one ended");
        handle.join().unwrap().unwrap();
        slot.unreserve(1);

        let cancelled = AtomicBool::new(true);
        slot.reserve(CAP, Some(CAP), &AtomicBool::new(false))
            .unwrap();
        assert!(slot.reserve(CAP, Some(CAP), &cancelled).is_err());
    }

    /// Dialing an unreachable peer fails and prunes its disconnected slot so ephemeral dead hosts
    /// never accumulate in `Network::hosts`.
    #[test]
    fn disconnected_unreachable_host_is_pruned_from_hosts_table() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        drop(listener);

        let network = Network::new(Transports::Rdma, "node".to_owned(), None, None);
        network.admit("test".into(), PeerSecret([1; 32]));
        let cancelled = AtomicBool::new(false);
        let result = network.expose(
            &endpoint,
            "test",
            (Vec::new(), 0),
            Transport::Nixl,
            false,
            &cancelled,
        );
        assert!(matches!(result, Err((TaskFailure::Unreachable, _))));
        assert!(
            ::service::lock(&network.hosts).entries.is_empty(),
            "unreachable host entry must be pruned after failed exposure"
        );
    }

    /// Inserting beyond `max_hosts` evicts idle LRU entries while preserving active busy slots.
    #[test]
    fn hosts_table_evicts_lru_idle_entries_beyond_capacity_while_keeping_busy_slots() {
        let network = Network::with_max_hosts(
            Transports::Rdma,
            "node".to_owned(),
            None,
            None,
            2,
            Arc::new(FabricCache::new()),
        );

        let slot_a = network.host("host-a:1");
        drop(slot_a);
        let slot_b = network.host("host-b:1");
        drop(slot_b);

        // Touch host-a so host-b becomes the LRU entry.
        let slot_a = network.host("host-a:1");
        drop(slot_a);

        // Inserting host-c evicts host-b (oldest idle) and keeps host-a + host-c.
        let slot_c = network.host("host-c:1");
        drop(slot_c);
        {
            let table = ::service::lock(&network.hosts);
            assert_eq!(table.entries.len(), 2);
            assert!(table.entries.contains_key("host-a:1"));
            assert!(!table.entries.contains_key("host-b:1"));
            assert!(table.entries.contains_key("host-c:1"));
        }

        // Pin host-a as busy; inserting host-d must evict idle host-c instead of busy host-a.
        let pinned_a = network.host("host-a:1");
        let _guard = InFlightGuard::enter(&pinned_a);
        let slot_d = network.host("host-d:1");
        drop(slot_d);
        {
            let table = ::service::lock(&network.hosts);
            assert_eq!(table.entries.len(), 2);
            assert!(table.entries.contains_key("host-a:1"));
            assert!(!table.entries.contains_key("host-c:1"));
            assert!(table.entries.contains_key("host-d:1"));
        }
    }

    /// Once importing a fabric handle from a peer fails, subsequent checks report the peer's
    /// fabric unreachable without blocking, while other peers stay reachable and pruning a
    /// disconnected slot resets the cache.
    #[test]
    fn failed_fabric_import_is_cached_per_peer_until_pruned() {
        let network = Network::new(Transports::Rdma, "node".to_owned(), None, None);
        assert!(network.fabric_reachable("peer-a:41001"));
        assert!(network.fabric_reachable("peer-b:41001"));

        network.mark_fabric_unreachable("peer-a:41001");
        assert!(!network.fabric_reachable("peer-a:41001"));
        assert!(network.fabric_reachable("peer-b:41001"));

        network.prune_disconnected("peer-a:41001");
        assert!(network.fabric_reachable("peer-a:41001"));
    }

    #[test]
    fn prune_if_disconnected_preserves_slot_with_active_exposures() {
        let mut table = HostsTable::new(4);
        let (slot, _, _) = table.get_or_insert("peer-exposed:41001");
        ::service::lock(&slot.state).exposed = 4096;
        drop(slot);

        // A disconnected slot with live exposures must NOT be pruned.
        assert!(table.prune_if_disconnected("peer-exposed:41001").is_none());
        assert!(table.entries.contains_key("peer-exposed:41001"));

        // Once exposures drop to zero, pruning removes the disconnected idle slot.
        let slot = table.get("peer-exposed:41001").unwrap();
        ::service::lock(&slot.state).exposed = 0;
        drop(slot);
        let _ = table.prune_if_disconnected("peer-exposed:41001");
        assert!(!table.entries.contains_key("peer-exposed:41001"));
    }

    /// Under concurrent burst arrivals exceeding a configured `peer_staging_bytes` cap,
    /// `HostSlot::reserve` admits waiters in strict FIFO arrival order (no condvar starvation or
    /// fast-path barging), and cancelling the head waiter immediately wakes the next waiter.
    #[test]
    fn host_slot_reserve_admits_waiters_in_strict_fifo_order_without_starvation() {
        const CAP: u64 = 128 << 20;
        let network = Arc::new(Network::new(
            Transports::Rdma,
            "node".to_owned(),
            Some(CAP),
            None,
        ));
        let slot = network.host("127.0.0.1:41007");
        let hold_bytes = CAP - 1;
        let running = AtomicBool::new(false);
        slot.reserve(hold_bytes, Some(CAP), &running).unwrap();

        let admitted = Arc::new(Mutex::new(Vec::<usize>::new()));
        let mut handles = Vec::new();
        let cancel_head = Arc::new(AtomicBool::new(false));

        // Enqueue 5 waiters (ticket 0 will be cancelled, tickets 1..=4 must admit in exact order).
        for id in 0..5usize {
            let slot_clone = Arc::clone(&slot);
            let admitted_clone = Arc::clone(&admitted);
            let cancelled = if id == 0 {
                Arc::clone(&cancel_head)
            } else {
                Arc::new(AtomicBool::new(false))
            };
            let handle = std::thread::spawn(move || {
                let res = slot_clone.reserve(hold_bytes, Some(CAP), &cancelled);
                if res.is_ok() {
                    admitted_clone.lock().unwrap().push(id);
                    slot_clone.unreserve(hold_bytes);
                }
                res
            });
            // Wait until this waiter has deterministically taken its FIFO ticket.
            loop {
                if ::service::lock(&slot.state).reserve_waiters.len() == id + 1 {
                    break;
                }
                std::thread::yield_now();
            }
            handles.push(handle);
        }

        // Cancel ticket 0 (head of queue) before releasing the initial reservation; ticket 1 must
        // become the new head and no other waiter should starve.
        cancel_head.store(true, Ordering::Release);
        slot.available.notify_all();
        assert!(handles.remove(0).join().unwrap().is_err());

        // Release initial reservation; tickets 1, 2, 3, 4 must admit in exact FIFO order.
        slot.unreserve(hold_bytes);
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(*admitted.lock().unwrap(), vec![1, 2, 3, 4]);
    }

    /// Concurrent `Expose` and `Unexpose` RPCs for the same `(endpoint, deployment)` multiplex
    /// over a single persistent TCP connection (`accepts == 1`), completing out of order without
    /// head-of-line blocking while preserving one `ClientId` for `Exposures::unexpose`.
    #[test]
    fn peer_rpc_multiplexes_concurrent_expose_and_unexpose_on_one_connection() {
        use std::sync::atomic::AtomicUsize;

        use ::storage::protocol::{
            ClientMessage, FabricHandle, Request, Response, ServerMessage, VERSIONS, Welcome,
        };

        const BYTES: u64 = 4096;
        let gpu = [0x91; 16];
        let export = FabricExport {
            handle: FabricHandle([0x92; 64]),
            bytes: BYTES,
            offset: 0,
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_peer = Arc::clone(&accepts);

        let peer = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            accepts_peer.fetch_add(1, Ordering::Relaxed);
            let mut conn = ::service::Connection::new(stream).unwrap();
            let Some(ClientMessage::Hello(hello)) =
                conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Hello");
            };
            conn.send(&ServerMessage::Welcome(Welcome::of_version(
                &hello,
                VERSIONS.newest(),
            )))
            .unwrap();

            // Receive BOTH concurrent `Expose` requests before replying to either.
            let mut exposes = Vec::new();
            while exposes.len() < 2 {
                match conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap() {
                    Some(ClientMessage::Request {
                        id,
                        request: Request::Expose { ranges, .. },
                    }) => exposes.push((id, ranges[0].offset)),
                    other => panic!("expected concurrent Expose, got {other:?}"),
                }
            }
            // Reply to the SECOND Expose first (out-of-order completion).
            let (id_first, off_first) = exposes[0];
            let (id_second, off_second) = exposes[1];
            let exp_second = 200 + off_second;
            let exp_first = 100 + off_first;
            let make_region = || {
                vec![Registration {
                    end: LinkEnd::Device { gpu },
                    address: 0,
                    bytes: BYTES,
                    key: 0,
                    fabric: Some(export),
                }]
            };
            conn.send(&ServerMessage::Response {
                id: id_second,
                response: Response::Exposed {
                    exposure: exp_second,
                    metadata: Vec::new(),
                    regions: make_region(),
                },
            })
            .unwrap();

            // Receive `Unexpose` for the second exposure WHILE the first `Expose` is still
            // awaiting its response on the exact same TCP connection!
            let Some(ClientMessage::Request {
                id: unexpose_second_id,
                request: Request::Unexpose { exposure, .. },
            }) = conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Unexpose for second exposure while first Expose is still pending");
            };
            assert_eq!(exposure, exp_second);
            conn.send(&ServerMessage::Response {
                id: unexpose_second_id,
                response: Response::Unexposed,
            })
            .unwrap();

            // Now reply to the first `Expose` and accept its `Unexpose`.
            conn.send(&ServerMessage::Response {
                id: id_first,
                response: Response::Exposed {
                    exposure: exp_first,
                    metadata: Vec::new(),
                    regions: make_region(),
                },
            })
            .unwrap();
            let Some(ClientMessage::Request {
                id: unexpose_first_id,
                request: Request::Unexpose { exposure, .. },
            }) = conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
            else {
                panic!("expected Unexpose for first exposure");
            };
            assert_eq!(exposure, exp_first);
            conn.send(&ServerMessage::Response {
                id: unexpose_first_id,
                response: Response::Unexposed,
            })
            .unwrap();
        });

        let network = Arc::new(Network::new(
            Transports::Selected,
            "node".to_owned(),
            None,
            None,
        ));
        network.admit("dep".into(), PeerSecret([9; 32]));

        let make_extent = move |offset: u64| {
            vec![Extent {
                region: Region::Tensor {
                    key: ::storage::Key([0x79; 32]),
                    at: Some(::storage::protocol::Location::Device { gpu }),
                },
                offset,
                bytes: BYTES,
            }]
        };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<(u64, Lease)>();
        let mut handles = Vec::new();
        for offset in [1u64, 2u64] {
            let net = Arc::clone(&network);
            let ep = endpoint.clone();
            let tx = done_tx.clone();
            handles.push(std::thread::spawn(move || {
                let cancelled = AtomicBool::new(false);
                let (lease, _) = net
                    .expose(
                        &ep,
                        "dep",
                        (make_extent(offset), BYTES),
                        Transport::Nixl,
                        true,
                        &cancelled,
                    )
                    .unwrap();
                tx.send((offset, lease)).unwrap();
            }));
        }

        // The second-arriving Expose returns first; immediately unexpose it while the other Expose
        // is still in flight on the same TCP connection.
        let (_, lease_a) = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        network.unexpose(vec![lease_a]);
        let (_, lease_b) = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        network.unexpose(vec![lease_b]);

        for handle in handles {
            handle.join().unwrap();
        }
        peer.join().unwrap();
        assert_eq!(
            accepts.load(Ordering::Relaxed),
            1,
            "concurrent Expose and Unexpose RPCs must reuse one TCP connection"
        );
    }

    /// Binary search over sorted exposed ranges finds exact, interior, and boundary spans and
    /// rejects gaps, out-of-range offsets, and overflows.
    #[test]
    fn find_exposed_source_binary_search_handles_boundaries_gaps_and_many_ranges() {
        let sources: Vec<Arc<Source>> = (0..256u64)
            .map(|i| {
                Arc::new(Source {
                    endpoint: "peer:1".into(),
                    end: LinkEnd::Host,
                    reach: RemoteTarget::Mooncake(MooncakeEndpoint {
                        segment: 0,
                        address: i * 16_384,
                    }),
                    offset: 1000 + i * 16_384,
                    len: 8192,
                    fabric: None,
                    cache_token: None,
                })
            })
            .collect();

        // Exact start, full span, and interior sub-span.
        assert_eq!(
            find_exposed_source(&sources, 1000, 8192).unwrap().offset,
            1000
        );
        let mid = 1000 + 127 * 16_384;
        assert_eq!(
            find_exposed_source(&sources, mid + 512, 4096)
                .unwrap()
                .offset,
            mid
        );
        let last = 1000 + 255 * 16_384;
        assert_eq!(
            find_exposed_source(&sources, last + 4096, 4096)
                .unwrap()
                .offset,
            last
        );

        // Before first, inside gap, crossing range end, past last, and overflow.
        assert!(find_exposed_source(&sources, 500, 100).is_none());
        assert!(find_exposed_source(&sources, 1000 + 8192, 1).is_none());
        assert!(find_exposed_source(&sources, mid + 4096, 4097).is_none());
        assert!(find_exposed_source(&sources, last + 8192, 64).is_none());
        assert!(find_exposed_source(&sources, u64::MAX, 2).is_none());
    }

    /// Spawns a single-connection fake peer Storage Server that answers one `Expose` request with
    /// `(exposure_id, metadata, regions)` and records every subsequent `Unexpose` request received
    /// over that connection.
    fn spawn_fake_peer(
        exposure_id: u64,
        metadata: Vec<u8>,
        regions: Vec<Registration>,
    ) -> (String, std::thread::JoinHandle<Vec<u64>>) {
        use ::storage::protocol::{
            ClientMessage, Request, Response, ServerMessage, VERSIONS, Welcome,
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = ::service::Connection::new(stream).unwrap();
            let Some(ClientMessage::Hello(hello)) = conn
                .recv::<ClientMessage>(std::time::Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected Hello");
            };
            conn.send(&ServerMessage::Welcome(Welcome::of_version(
                &hello,
                VERSIONS.newest(),
            )))
            .unwrap();

            let mut unexposed = Vec::new();
            while let Ok(Some(message)) =
                conn.recv::<ClientMessage>(std::time::Duration::from_secs(5))
            {
                match message {
                    ClientMessage::Request {
                        id,
                        request: Request::Expose { .. },
                    } => {
                        conn.send(&ServerMessage::Response {
                            id,
                            response: Response::Exposed {
                                exposure: exposure_id,
                                metadata: metadata.clone(),
                                regions: regions.clone(),
                            },
                        })
                        .unwrap();
                    }
                    ClientMessage::Request {
                        id,
                        request: Request::Unexpose { exposure, .. },
                    } => {
                        unexposed.push(exposure);
                        conn.send(&ServerMessage::Response {
                            id,
                            response: Response::Unexposed,
                        })
                        .unwrap();
                        break;
                    }
                    other => panic!("unexpected peer message: {other:?}"),
                }
            }
            unexposed
        });
        (endpoint, handle)
    }

    /// When a peer returns an exposure id and a subsequent step inside `Network::expose` fails
    /// (here invalid UTF-8 Mooncake metadata), the RAII `ExposureGuard` immediately deregisters
    /// the peer exposure (`Unexpose { exposure }`) and releases local staging bytes.
    #[test]
    fn expose_deregisters_peer_exposure_via_raii_when_metadata_fails() {
        const EXPOSURE: u64 = 77;
        const BYTES: u64 = 8192;
        let (endpoint, peer) = spawn_fake_peer(
            EXPOSURE,
            vec![0xff, 0xfe],
            vec![Registration {
                end: LinkEnd::Host,
                address: 0x1000,
                bytes: BYTES,
                key: 0,
                fabric: None,
            }],
        );

        let network = Network::new(Transports::Rdma, "node".to_owned(), Some(1 << 20), None);
        network.admit("dep".into(), PeerSecret([2; 32]));
        let cancelled = AtomicBool::new(false);
        let result = network.expose(
            &endpoint,
            "dep",
            (
                vec![Extent {
                    region: Region::Part {
                        region: "kv".to_owned(),
                        rank: 0,
                    },
                    offset: 0,
                    bytes: BYTES,
                }],
                BYTES,
            ),
            Transport::Mooncake,
            false,
            &cancelled,
        );
        assert!(result.is_err());

        // Peer must have received `Unexpose { exposure: 77 }`, and local staging accounting must
        // be back to 0.
        assert_eq!(peer.join().unwrap(), vec![EXPOSURE]);
        if let Some(slot) = network.existing_host(&endpoint) {
            assert_eq!(::service::lock(&slot.state).exposed, 0);
        }
    }

    /// When `expose_sources` fails after a peer already exposed ranges (here a range count
    /// mismatch), `LeaseBatchGuard` deregisters the peer exposure and releases staging bytes.
    #[test]
    fn expose_sources_deregisters_peer_exposure_when_range_count_mismatches() {
        const EXPOSURE: u64 = 88;
        const BYTES: u64 = 4096;
        // Use a cached peer to reach the post-expose range validation in `expose_wanted` without
        // requiring a live UCX/NIXL library.
        let metadata = b"cached-nixl-meta".to_vec();
        let (endpoint, peer) = spawn_fake_peer(EXPOSURE, metadata.clone(), Vec::new());

        let network = Network::new(Transports::Rdma, "node".to_owned(), Some(1 << 20), None);
        network.admit("dep".into(), PeerSecret([3; 32]));
        {
            let slot = network.host(&endpoint);
            let _ = slot.update_nixl_peer("cached-peer".to_owned(), metadata);
        }

        let (fd, _) = crate::memory::shared_memory("test-expose-guard", 4096, None, false).unwrap();
        let gpus = super::super::devices::Gpus::of(&[]).unwrap();
        let local = Arc::new(Mapping::new(
            LinkEnd::Host,
            BYTES,
            true,
            fd,
            &gpus,
            Arc::new(|_| {}),
            None,
        ));
        let moves = vec![Inbound {
            endpoint: endpoint.clone(),
            deployment: "dep".to_owned(),
            transport: Transport::Nixl,
            region: Region::Part {
                region: "kv".to_owned(),
                rank: 0,
            },
            remote_offset: 0,
            local,
            hold: None,
            local_offset: 0,
            bytes: BYTES,
            rows: 1,
            remote_pitch: 0,
            local_pitch: 0,
            round: 0,
        }];
        let cancelled = AtomicBool::new(false);
        let err = network
            .expose_sources(&moves, &HashSet::new(), &cancelled)
            .err()
            .unwrap();
        assert!(err.1.contains("exposed 0 of 1 ranges"), "{}", err.1);
        assert_eq!(peer.join().unwrap(), vec![EXPOSURE]);
        if let Some(slot) = network.existing_host(&endpoint) {
            assert_eq!(::service::lock(&slot.state).exposed, 0);
        }
    }

    /// A fabric-only peer response (`metadata: []`, every region carrying `FabricExport`) resolves
    /// to `RemoteTarget::FabricOnly` without loading NIXL metadata, reserves zero bytes against
    /// `peer_staging_bytes`, and sends `Unexpose` cleanly when released.
    #[test]
    fn expose_fabric_only_resolves_without_rdma_metadata_or_staging_reservation() {
        const EXPOSURE: u64 = 99;
        const BYTES: u64 = 4096;
        let gpu = [0x44; 16];
        let export = FabricExport {
            handle: ::storage::protocol::FabricHandle([0x55; 64]),
            bytes: BYTES,
            offset: 0,
        };
        let (endpoint, peer) = spawn_fake_peer(
            EXPOSURE,
            Vec::new(),
            vec![Registration {
                end: LinkEnd::Device { gpu },
                address: 0,
                bytes: BYTES,
                key: 0,
                fabric: Some(export),
            }],
        );

        // Configure a tiny `peer_staging_bytes` cap smaller than `BYTES`: a fabric-only exposure
        // reserves 0 staging bytes and still succeeds immediately.
        let network = Network::new(Transports::Selected, "node".to_owned(), Some(1024), None);
        network.admit("dep".into(), PeerSecret([4; 32]));
        let cancelled = AtomicBool::new(false);
        let (lease, ranges) = network
            .expose(
                &endpoint,
                "dep",
                (
                    vec![Extent {
                        region: Region::Tensor {
                            key: ::storage::Key([0x77; 32]),
                            at: Some(::storage::protocol::Location::Device { gpu }),
                        },
                        offset: 0,
                        bytes: BYTES,
                    }],
                    BYTES,
                ),
                Transport::Nixl,
                true,
                &cancelled,
            )
            .unwrap();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].0.fabric, Some(export));
        assert!(matches!(ranges[0].1, RemoteTarget::FabricOnly));
        if let Some(slot) = network.existing_host(&endpoint) {
            assert_eq!(::service::lock(&slot.state).exposed, 0);
        }

        network.unexpose(vec![lease]);
        assert_eq!(peer.join().unwrap(), vec![EXPOSURE]);
    }

    /// End-to-end TCP test of `Network`'s fabric invalidation watcher:
    /// 1. `expose_sources` opens a `WatchFabric` connection *before* `Request::Expose` and stamps
    ///    `Some(cache_token)` on the returned `Source`.
    /// 2. Promoting a fabric entry under that token pins it in `FabricCache::strong`.
    /// 3. When the lender pushes `Event::EvictFabric { seq, handles }`, the watcher evicts the
    ///    entry before sending `Request::FabricEvicted { seq }`.
    /// 4. When the watcher TCP connection later closes, any remaining strong entries for that
    ///    lender are immediately evicted.
    #[test]
    fn fabric_watcher_evicts_on_lender_event_and_on_disconnect() {
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        use ::storage::protocol::{
            ClientMessage, Event, FABRIC_IMPORT_CACHE, FabricHandle, Request, Response,
            ServerMessage, Welcome,
        };
        use platform::DeviceId;

        const BYTES: u64 = 4096;
        let gpu = [0x61; 16];
        let handle_a = FabricHandle([0xA1; 64]);
        let handle_b = FabricHandle([0xB2; 64]);
        let export_a = FabricExport {
            handle: handle_a,
            bytes: BYTES,
            offset: 0,
        };
        let reader = PeerReader {
            server: [0x12; 16],
            generation: 7,
        };

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (evict_tx, evict_rx) = mpsc::channel::<()>();
        let (acked_tx, acked_rx) = mpsc::channel::<u64>();
        let (close_tx, close_rx) = mpsc::channel::<()>();

        let peer = std::thread::spawn(move || {
            // Connection 1: fabric watcher (`WatchFabric` -> `WatchingFabric`).
            let (watch_stream, _) = listener.accept().unwrap();
            let mut watch_conn = ::service::Connection::new(watch_stream).unwrap();
            let Some(ClientMessage::Hello(hello)) = watch_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected watcher Hello");
            };
            watch_conn
                .send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    FABRIC_IMPORT_CACHE,
                )))
                .unwrap();
            let Some(ClientMessage::Request {
                id,
                request:
                    Request::WatchFabric {
                        deployment,
                        reader: got_reader,
                    },
            }) = watch_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected WatchFabric");
            };
            assert_eq!(deployment, "dep");
            assert_eq!(got_reader, reader);
            watch_conn
                .send(&ServerMessage::Response {
                    id,
                    response: Response::WatchingFabric,
                })
                .unwrap();

            // Connection 2: expose (`Expose` -> `Exposed`).
            let (expose_stream, _) = listener.accept().unwrap();
            let mut expose_conn = ::service::Connection::new(expose_stream).unwrap();
            let Some(ClientMessage::Hello(hello)) = expose_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected expose Hello");
            };
            expose_conn
                .send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    FABRIC_IMPORT_CACHE,
                )))
                .unwrap();
            let Some(ClientMessage::Request {
                id,
                request: Request::Expose { .. },
            }) = expose_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected Expose");
            };
            expose_conn
                .send(&ServerMessage::Response {
                    id,
                    response: Response::Exposed {
                        exposure: 42,
                        metadata: Vec::new(),
                        regions: vec![Registration {
                            end: LinkEnd::Device { gpu },
                            address: 0,
                            bytes: BYTES,
                            key: 0,
                            fabric: Some(export_a),
                        }],
                    },
                })
                .unwrap();

            // Wait until the test has populated the strong cache, then push `Event::EvictFabric`.
            evict_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            watch_conn
                .send(&ServerMessage::Event(Event::EvictFabric {
                    seq: 11,
                    handles: vec![handle_a],
                }))
                .unwrap();
            let Some(ClientMessage::Request {
                id,
                request: Request::FabricEvicted { seq },
            }) = watch_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected FabricEvicted");
            };
            watch_conn
                .send(&ServerMessage::Response {
                    id,
                    response: Response::Noted,
                })
                .unwrap();
            acked_tx.send(seq).unwrap();

            // Hold watcher open until test signals disconnect, then drop `watch_conn`.
            close_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            drop(watch_conn);
            drop(expose_conn);
        });

        let network = Network::new(Transports::Selected, "node".to_owned(), None, Some(reader));
        network.admit("dep".into(), PeerSecret([7; 32]));
        let (fd, _) = crate::memory::shared_memory("test-watch-fabric", 4096, None, false).unwrap();
        let gpus = super::super::devices::Gpus::of(&[]).unwrap();
        let local = Arc::new(Mapping::new(
            LinkEnd::Host,
            BYTES,
            true,
            fd,
            &gpus,
            Arc::new(|_| {}),
            None,
        ));
        let region = Region::Tensor {
            key: ::storage::Key([0x77; 32]),
            at: Some(::storage::protocol::Location::Device { gpu }),
        };
        let moves = vec![Inbound {
            endpoint: endpoint.clone(),
            deployment: "dep".to_owned(),
            transport: Transport::Nixl,
            region: region.clone(),
            remote_offset: 0,
            local,
            hold: None,
            local_offset: 0,
            bytes: BYTES,
            rows: 1,
            remote_pitch: 0,
            local_pitch: 0,
            round: 0,
        }];
        let mut fabric_only = HashSet::new();
        fabric_only.insert((endpoint.clone(), "dep".to_owned(), Transport::Nixl));
        let cancelled = AtomicBool::new(false);
        let (sources, _leases) = network
            .expose_sources(&moves, &fabric_only, &cancelled)
            .unwrap();
        let source = &sources[&(endpoint.clone(), "dep".to_owned(), Transport::Nixl, region)][0];
        let token = source
            .cache_token
            .clone()
            .expect("v68 peer must attach a CacheToken before Expose");

        // Promote both handle_a and handle_b into the strong cache.
        let entry_a = network
            .fabric_cache()
            .fabric(handle_a.0, BYTES, DeviceId(0));
        let entry_b = network
            .fabric_cache()
            .fabric(handle_b.0, BYTES, DeviceId(0));
        assert!(
            network
                .fabric_cache()
                .promote_strong(&token, (handle_a.0, DeviceId(0)), &entry_a)
        );
        assert!(
            network
                .fabric_cache()
                .promote_strong(&token, (handle_b.0, DeviceId(0)), &entry_b)
        );
        drop(entry_a);
        drop(entry_b);
        assert_eq!(network.fabric_cache().strong_len(), 2);

        // Lender evicts `handle_a`: watcher must drop `handle_a` before acknowledging seq 11,
        // leaving `handle_b` intact.
        evict_tx.send(()).unwrap();
        assert_eq!(acked_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 11);
        assert_eq!(network.fabric_cache().strong_len(), 1);

        // Closing the watcher socket must immediately evict remaining `handle_b`.
        close_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while network.fabric_cache().strong_len() > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(network.fabric_cache().strong_len(), 0);
        peer.join().unwrap();
    }

    /// A peer negotiating protocol version `< FABRIC_IMPORT_CACHE` receives no `WatchFabric`
    /// request and yields `cache_token == None`, keeping legacy peers 100% wire-compatible.
    #[test]
    fn legacy_peer_before_v68_skips_fabric_watcher_cleanly() {
        use std::time::Duration;

        use ::storage::protocol::{
            ClientMessage, FABRIC_IMPORT_CACHE, FabricHandle, Request, Response, ServerMessage,
            Welcome,
        };

        const BYTES: u64 = 4096;
        let gpu = [0x62; 16];
        let export = FabricExport {
            handle: FabricHandle([0xC3; 64]),
            bytes: BYTES,
            offset: 0,
        };
        let legacy_version = FABRIC_IMPORT_CACHE - 1;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();

        let peer = std::thread::spawn(move || {
            // Connection 1: watcher probe sees `legacy_version` and disconnects without sending
            // `Request::WatchFabric`.
            let (probe_stream, _) = listener.accept().unwrap();
            let mut probe_conn = ::service::Connection::new(probe_stream).unwrap();
            let Some(ClientMessage::Hello(hello)) = probe_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected probe Hello");
            };
            probe_conn
                .send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    legacy_version,
                )))
                .unwrap();
            assert!(
                matches!(
                    probe_conn.recv::<ClientMessage>(Duration::from_secs(5)),
                    Ok(None) | Err(_)
                ),
                "legacy peer must not receive WatchFabric"
            );

            // Connection 2: normal `Expose`.
            let (expose_stream, _) = listener.accept().unwrap();
            let mut expose_conn = ::service::Connection::new(expose_stream).unwrap();
            let Some(ClientMessage::Hello(hello)) = expose_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected expose Hello");
            };
            expose_conn
                .send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    legacy_version,
                )))
                .unwrap();
            let Some(ClientMessage::Request {
                id,
                request: Request::Expose { .. },
            }) = expose_conn
                .recv::<ClientMessage>(Duration::from_secs(5))
                .unwrap()
            else {
                panic!("expected Expose");
            };
            expose_conn
                .send(&ServerMessage::Response {
                    id,
                    response: Response::Exposed {
                        exposure: 43,
                        metadata: Vec::new(),
                        regions: vec![Registration {
                            end: LinkEnd::Device { gpu },
                            address: 0,
                            bytes: BYTES,
                            key: 0,
                            fabric: Some(export),
                        }],
                    },
                })
                .unwrap();
        });

        let network = Network::new(
            Transports::Selected,
            "node".to_owned(),
            None,
            Some(PeerReader {
                server: [0x13; 16],
                generation: 1,
            }),
        );
        network.admit("dep".into(), PeerSecret([8; 32]));
        let (fd, _) =
            crate::memory::shared_memory("test-legacy-fabric", 4096, None, false).unwrap();
        let gpus = super::super::devices::Gpus::of(&[]).unwrap();
        let local = Arc::new(Mapping::new(
            LinkEnd::Host,
            BYTES,
            true,
            fd,
            &gpus,
            Arc::new(|_| {}),
            None,
        ));
        let region = Region::Tensor {
            key: ::storage::Key([0x78; 32]),
            at: Some(::storage::protocol::Location::Device { gpu }),
        };
        let moves = vec![Inbound {
            endpoint: endpoint.clone(),
            deployment: "dep".to_owned(),
            transport: Transport::Nixl,
            region: region.clone(),
            remote_offset: 0,
            local,
            hold: None,
            local_offset: 0,
            bytes: BYTES,
            rows: 1,
            remote_pitch: 0,
            local_pitch: 0,
            round: 0,
        }];
        let mut fabric_only = HashSet::new();
        fabric_only.insert((endpoint.clone(), "dep".to_owned(), Transport::Nixl));
        let cancelled = AtomicBool::new(false);
        let (sources, _leases) = network
            .expose_sources(&moves, &fabric_only, &cancelled)
            .unwrap();
        let source = &sources[&(endpoint, "dep".to_owned(), Transport::Nixl, region)][0];
        assert!(
            source.cache_token.is_none(),
            "legacy peer must not produce a strong-cache token"
        );
        peer.join().unwrap();
    }

    /// Full pure-CPU end-to-end cross-host KV and weight transfer over the built-in TCP data
    /// plane without any `/sys/class/infiniband`, NIXL, or Mooncake library:
    /// 1. Source `Network` stages and registers two host ranges (simulating KV + weight slices)
    ///    via `network::register`, exporting `HLSE-TCP-V1\0...` metadata.
    /// 2. Destination `Network` calls `expose_sources` against a fake peer server serving that
    ///    TCP metadata, receives `RemoteTarget::Tcp` sources, registers its local destination
    ///    buffer via `register_local`, posts a batched `post_reads`, and awaits completion via
    ///    `ActiveTransfer::wait_cancellable`.
    /// 3. Destination bytes match the source ranges bit-for-bit, and `unexpose` cleanly releases
    ///    the remote exposure and staging reservation.
    #[test]
    fn tcp_data_plane_end_to_end_transfers_kv_and_weight_ranges_without_rdma() {
        use std::sync::mpsc;

        use ::storage::protocol::{
            ClientMessage, Request, Response, ServerMessage, VERSIONS, Welcome,
        };

        use super::super::contexts::{Contexts, Reservations};

        platform::background::run(platform::Admission::Immediate, |background| {
            const BYTES: u64 = 16_384;
            let (kv_fd, _) =
                crate::memory::shared_memory("test-tcp-src-kv", BYTES, None, false).unwrap();
            let (wt_fd, _) =
                crate::memory::shared_memory("test-tcp-src-wt", BYTES, None, false).unwrap();
            let (dst_fd, _) =
                crate::memory::shared_memory("test-tcp-dst", BYTES * 2, None, false).unwrap();
            let gpus = super::super::devices::Gpus::of(&[]).unwrap();

            let kv_src = Arc::new(Mapping::new(
                LinkEnd::Host,
                BYTES,
                true,
                kv_fd,
                &gpus,
                Arc::new(|_| {}),
                None,
            ));
            let wt_src = Arc::new(Mapping::new(
                LinkEnd::Host,
                BYTES,
                true,
                wt_fd,
                &gpus,
                Arc::new(|_| {}),
                None,
            ));
            let dst_map = Arc::new(Mapping::new(
                LinkEnd::Host,
                BYTES * 2,
                true,
                dst_fd,
                &gpus,
                Arc::new(|_| {}),
                None,
            ));

            // Fill source KV and weight buffers with distinct deterministic byte patterns.
            let expected_kv: Vec<u8> = (0..BYTES as usize)
                .map(|i| ((i * 13 + 5) & 0xff) as u8)
                .collect();
            let expected_wt: Vec<u8> = (0..BYTES as usize)
                .map(|i| ((i * 29 + 11) & 0xff) as u8)
                .collect();
            // SAFETY: exclusive test mappings with bounds checked by `host_ptr`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    expected_kv.as_ptr(),
                    kv_src.host_ptr(0, BYTES, true).unwrap(),
                    BYTES as usize,
                );
                std::ptr::copy_nonoverlapping(
                    expected_wt.as_ptr(),
                    wt_src.host_ptr(0, BYTES, true).unwrap(),
                    BYTES as usize,
                );
            }

            // Source side: stage & register over built-in TCP data plane.
            let source_net = Network::new_tcp("127.0.0.1".to_owned(), None, None);
            let (_r, w) = rustix::pipe::pipe().unwrap();
            let (res_tx, _res_rx) = mpsc::channel();
            let contexts = Contexts::new(
                Vec::new(),
                Reservations {
                    sender: res_tx,
                    wake: Arc::new(w),
                },
            )
            .unwrap();
            let staging_streams = Arc::new(StagingStreams::default());
            let staging = Arc::new(Staging::new(
                Transport::Nixl,
                staging::Origin {
                    end: LinkEnd::Host,
                    device: None,
                    on_drop: Arc::new(|_| {}),
                },
            ));
            let (metadata, regs, exposure) = register(
                background,
                &contexts,
                &staging_streams,
                &source_net,
                vec![
                    Exposing {
                        mapped: Arc::clone(&kv_src),
                        hold: None,
                        offset: 0,
                        bytes: BYTES,
                        staging: Arc::clone(&staging),
                    },
                    Exposing {
                        mapped: Arc::clone(&wt_src),
                        hold: None,
                        offset: 0,
                        bytes: BYTES,
                        staging,
                    },
                ],
                Transport::Nixl,
            )
            .unwrap();
            assert!(
                tcp::parse_metadata(&metadata).is_some(),
                "TCP-mode source must export HLSE-TCP-V1 metadata"
            );

            // Fake peer Storage Server returning the source's TCP metadata + registrations.
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = listener.local_addr().unwrap().to_string();
            let peer = std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let mut conn = ::service::Connection::new(stream).unwrap();
                let Some(ClientMessage::Hello(hello)) =
                    conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
                else {
                    panic!("expected Hello");
                };
                conn.send(&ServerMessage::Welcome(Welcome::of_version(
                    &hello,
                    VERSIONS.newest(),
                )))
                .unwrap();
                let Some(ClientMessage::Request {
                    id,
                    request: Request::Expose { ranges, .. },
                }) = conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
                else {
                    panic!("expected Expose");
                };
                // Map requested regions back to our staged `regs` (kv -> regs[0], weight -> regs[1]).
                let ordered: Vec<Registration> = ranges
                    .iter()
                    .map(|ext| match &ext.region {
                        Region::Part { .. } => regs[0].clone(),
                        Region::Tensor { .. } => regs[1].clone(),
                        other => panic!("unexpected region {other:?}"),
                    })
                    .collect();
                conn.send(&ServerMessage::Response {
                    id,
                    response: Response::Exposed {
                        exposure: 707,
                        metadata,
                        regions: ordered,
                    },
                })
                .unwrap();
                let Some(ClientMessage::Request {
                    id: unexpose_id,
                    request: Request::Unexpose { exposure, .. },
                }) = conn.recv::<ClientMessage>(Duration::from_secs(5)).unwrap()
                else {
                    panic!("expected Unexpose");
                };
                assert_eq!(exposure, 707);
                conn.send(&ServerMessage::Response {
                    id: unexpose_id,
                    response: Response::Unexposed,
                })
                .unwrap();
            });

            // Destination side: expose, register local host destination, post TCP READs, verify.
            let dest_net = Network::new_tcp("127.0.0.1".to_owned(), Some(1 << 20), None);
            dest_net.admit("dep".into(), PeerSecret([0x33; 32]));
            let kv_region = Region::Part {
                region: "kv".to_owned(),
                rank: 0,
            };
            let wt_region = Region::Tensor {
                key: ::storage::Key([0x44; 32]),
                at: None,
            };
            let moves = vec![
                Inbound {
                    endpoint: endpoint.clone(),
                    deployment: "dep".to_owned(),
                    transport: Transport::Nixl,
                    region: kv_region.clone(),
                    remote_offset: 0,
                    local: Arc::clone(&dst_map),
                    hold: None,
                    local_offset: 0,
                    bytes: BYTES,
                    rows: 1,
                    remote_pitch: 0,
                    local_pitch: 0,
                    round: 0,
                },
                Inbound {
                    endpoint: endpoint.clone(),
                    deployment: "dep".to_owned(),
                    transport: Transport::Nixl,
                    region: wt_region.clone(),
                    remote_offset: 0,
                    local: Arc::clone(&dst_map),
                    hold: None,
                    local_offset: BYTES,
                    bytes: BYTES,
                    rows: 1,
                    remote_pitch: 0,
                    local_pitch: 0,
                    round: 0,
                },
            ];
            let cancelled = AtomicBool::new(false);
            let (sources, leases) = dest_net
                .expose_sources(&moves, &HashSet::new(), &cancelled)
                .unwrap();
            let src_kv = exposed_source(&sources, &moves[0]).unwrap();
            let src_wt = exposed_source(&sources, &moves[1]).unwrap();
            assert!(src_kv.reach.is_tcp());
            assert!(src_wt.reach.is_tcp());

            let dst_handle = dest_net
                .register_local(background, Transport::Nixl, &dst_map, None)
                .unwrap();
            let mut transfer = dest_net
                .post_reads(
                    &endpoint,
                    &[
                        Span {
                            source: &src_kv.reach,
                            source_offset: 0,
                            destination: dst_handle,
                            destination_offset: 0,
                            bytes: BYTES,
                            rows: 1,
                            source_pitch: 0,
                            destination_pitch: 0,
                        },
                        Span {
                            source: &src_wt.reach,
                            source_offset: 0,
                            destination: dst_handle,
                            destination_offset: BYTES,
                            bytes: BYTES,
                            rows: 1,
                            source_pitch: 0,
                            destination_pitch: 0,
                        },
                    ],
                )
                .unwrap();
            transfer
                .wait_cancellable(Instant::now(), Duration::from_secs(5), |d| {
                    std::thread::sleep(d);
                    crate::timer::WaitAction::Continue
                })
                .unwrap();

            // Verify bit-exact KV and weight copies!
            // SAFETY: transfer completed; `dst_map` is exclusively owned by this test.
            let got = unsafe {
                std::slice::from_raw_parts(
                    dst_map.host_ptr(0, BYTES * 2, false).unwrap(),
                    (BYTES * 2) as usize,
                )
            };
            assert_eq!(&got[..BYTES as usize], expected_kv.as_slice());
            assert_eq!(&got[BYTES as usize..], expected_wt.as_slice());

            dest_net.unexpose(leases);
            peer.join().unwrap();
            drop(exposure);
            staging_streams.clear();
            drop(contexts);
        });
    }
}
