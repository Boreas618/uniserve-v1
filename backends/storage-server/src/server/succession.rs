//! The storage server's handover to a successor process: the server goes on serving while its
//! state is copied to the process that serves after it, and stops only at a boundary that hands
//! over what is left, a few milliseconds of the buffer pools' thread and one encoding of the main
//! loop's state. No client sees a connection close and no child process restarts: the listening
//! sockets, every client's connection and pidfd, every storage's descriptor, every queue pair's
//! memfd and doorbells, and the connector's and the Transfer Server's processes with their
//! channels pass to the successor as they are.
//!
//! The predecessor and its successor speak over a Unix socket pair the process's owner gives
//! both ([`crate::serve::Storage::hand_to`], [`crate::serve::Storage::take`]), in frames of the
//! storage protocol's encoding with their descriptors (`service::frame`):
//!
//! 1. **Versions.** The predecessor states the versions its connections and sessions agreed on,
//!    the format of its pools' images and the settings it serves with after the handover
//!    ([`Message::Versions`]). The successor refuses them when its windows do not hold every
//!    version, and the predecessor goes on serving.
//! 2. **Pre-copy.** While it serves, the predecessor sends every storage's descriptor in batches
//!    of [`service::frame::MAX_DESCRIPTORS`] a main-loop turn ([`Message::Storages`]), and then has the buffer pools'
//!    thread snapshot each pool and send its input log in batches as it goes idle
//!    ([`Message::Pool`], [`Message::Log`]). The successor's thread restores each snapshot and
//!    replays each batch as it arrives (`crate::buffer_pool::log`). A storage number is never
//!    taken again once its storage left (the ledger's and the host parts' numbers only grow), so
//!    a storage sent before the boundary is the one the server holds under its number then; one
//!    made later travels with the boundary.
//! 3. **Boundary.** Once nothing of the main loop is in flight (no request waits or is held, no
//!    output of the ledger is unanswered, no reply or event is unwritten, neither child runs a
//!    task or waits for a release, no exposure waits for the Transfer Server and no revocation
//!    for its readers), the main loop asks the pools' thread to stop if no task of a pool is
//!    outstanding, in one call, so no task starts between the check and the stop
//!    (`sessions::Sessions::boundary`). It then encodes its own state afresh
//!    ([`Message::Boundary`]): the clients, the ledger's image and what its numbers stand for,
//!    the storages' records, the sessions with each pool's last log records, the supervisors of
//!    its children and the Transfer Server's and the connector's state; with the listeners, the
//!    socket's lock, the pidfds, the connections, the storages made since the pre-copy and the
//!    queue pairs' descriptors. Only the main loop's clients wait for this encoding; the pools'
//!    thread stops just for the time from its stop to the successor's take-over of the pools.
//! 4. **Take-over.** The successor checks the versions again, replays each pool's last records,
//!    opens the queue pairs (after the predecessor's last ring operation) and serves them,
//!    rebuilds the main loop, and states it serves ([`Reply::Serving`]); the predecessor lets go
//!    of everything without another write. A successor that cannot take the boundary over
//!    refuses it before it serves anything, and the predecessor serves on with everything it
//!    held.
//!
//! The predecessor converges on a boundary within [`CONVERGENCE`] of the request; past it, it
//! refuses the handover and serves on. A storage client whose peer process is the predecessor
//! itself (its daemon's own connections) passes over with it; the successor's owner re-binds
//! those to the successor's process once the predecessor ends ([`Server::rebind`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ::storage::protocol::{
    Allocation, Child, PeerSecret, Role, StorageRecord, TaskTotal, VERSIONS,
};
use ::storage::runtime::{self, RequestId};
use hlse_core::device_storage::{DeviceStorage, Image as LedgerImage};
use serde::{Deserialize, Serialize};
use service::frame::MAX_DESCRIPTORS;
use service::host::{SocketLock, SocketLockSnapshot};
use service::{Checkpointable as _, Connection, ConnectionSnapshot, FdTable};

use super::connections::Connections;
use super::exposures::Exposures;
use super::kv_storage::KvStorage;
use super::ledger::{Backing, Names, Store};
use super::moves::Moves;
use super::sessions::{
    Engine, HostRegion, Part, Places, PlacesMap, PoolBoundaries, Restoring, Sessions,
};
use super::shoot::ShootDowns;
use super::trace::Trace;
use super::transfers::{HostCalibration, Transfers};
use super::{Client, Server, StorageId};
use crate::ClientId;
use crate::Secrets;
use crate::buffer_pool::{ClientId as PoolSession, FORMATS, QueueId};
use crate::child::{Backoff, ProcessSnapshot, Program};

/// How long a handover may take from its request to its boundary; past it the predecessor
/// refuses the handover and serves on.
pub(crate) const CONVERGENCE: Duration = Duration::from_secs(60);

/// The version of the ledger, interned names, placed device-region runs, and Transfer Server
/// allocations a pre-copied [`Message::Ledger`] snapshot captured.
type LedgerVersion = (u64, usize, u64, u64);

/// The ledger, interned names, storage records, GPU totals, placed device-region runs, and
/// Transfer Server allocations pre-copied before the boundary so the successor validates and
/// indexes all large tables while the predecessor's buffer pools keep serving.
#[derive(Serialize, Deserialize)]
pub(in crate::server) struct LedgerSnapshot {
    version: LedgerVersion,
    ledger: LedgerImage,
    names: Names,
    storages: Vec<(StorageId, StorageRecord)>,
    totals: Vec<([u8; 16], u64)>,
    places: Places,
    given: Vec<Allocation>,
}

/// What the predecessor sends its successor, in order.
#[derive(Serialize, Deserialize)]
pub(in crate::server) enum Message {
    /// The versions the predecessor's connections and sessions agreed on, the format of its
    /// pools' images and the settings the server serves with after the handover.
    Versions {
        protocol: Vec<u32>,
        runtime: Vec<u32>,
        format: u32,
        settings: Box<::storage::Settings>,
    },
    /// A batch of storages by their numbers, their descriptors travelling with the frame in
    /// this order.
    Storages(Vec<StorageId>),
    /// A pool's snapshot, from which its log goes on.
    Pool {
        deployment: String,
        #[serde(with = "serde_bytes")]
        image: Vec<u8>,
    },
    /// A batch of a pool's log.
    Log {
        deployment: String,
        #[serde(with = "serde_bytes")]
        records: Vec<u8>,
    },
    /// A pre-copy of the ledger, interned names, storage records, and GPU totals, restored and
    /// tallied in the successor before the buffer pools pause for the boundary.
    Ledger(Box<LedgerSnapshot>),
    /// The boundary: the remaining main loop's state, its descriptors travelling with the frame
    /// in the order [`State`] names them.
    Boundary(Box<State>),
}

/// What the successor answers.
#[derive(Debug, Serialize, Deserialize)]
enum Reply {
    /// It speaks every version the predecessor stated.
    Accepted,
    /// It restored and tallied the pre-copied [`Message::Ledger`] snapshot of this version.
    LedgerReady(LedgerVersion),
    /// It does not go on with the handover, for this reason; it serves nothing.
    Refused(String),
    /// It serves from the boundary on, under this process id.
    Serving(u32),
}

/// The main loop's state at the boundary, whose file descriptors are indexed into the frame's
/// [`FdTable`]: listener, lock, optional TCP listener, pidfds, client connections, and queue pairs.
#[derive(Serialize, Deserialize)]
pub(in crate::server) struct State {
    /// The versions in use, which the successor checks again: a connection may have agreed on
    /// one since [`Message::Versions`].
    protocol: Vec<u32>,
    runtime: Vec<u32>,
    format: u32,
    /// Slot index in [`FdTable`] for the listening Unix socket.
    listener_fd: usize,
    /// Snapshot of the listening socket lock (path + [`FdTable`] slot).
    lock: SocketLockSnapshot,
    /// What the server serves with.
    settings: ::storage::Settings,
    /// The address and [`FdTable`] slot of the TCP listener for other hosts, if carried across.
    tcp: Option<(std::net::SocketAddr, usize)>,
    /// Slot indices in [`FdTable`] for deduplicated pidfds; clients, peers, and child supervisors
    /// index into this table.
    pidfds: Vec<usize>,
    clients: Vec<ClientSnapshot>,
    next_client: ClientId,
    /// The version of the pre-copied [`Message::Ledger`] snapshot this boundary matches.
    ledger_version: LedgerVersion,
    /// The process behind each worker and head the ledger may name: its pid and its pidfd index.
    peers: Vec<(ClientId, i32, usize)>,
    /// The number the next part of a host region takes.
    next_part: StorageId,
    /// Polling thread boundaries and queue-pair [`FdTable`] descriptor slots.
    session_pools: PoolBoundaries,
    session_open: BTreeMap<Engine, (ClientId, PoolSession)>,
    session_hosts: BTreeMap<(String, String), HostRegion>,
    session_part_bytes: BTreeMap<(String, String), u64>,
    session_parts: BTreeMap<(String, String, u32), Part>,
    session_remote: BTreeMap<Engine, BTreeSet<(u32, String)>>,
    session_next: u64,
    session_rolled: BTreeSet<(String, u64)>,
    session_versions: BTreeMap<PoolSession, u32>,
    session_quarantined: Vec<(String, QueueId, u64)>,
    session_secrets: Vec<(String, PeerSecret)>,
    session_host_names: BTreeMap<Engine, Vec<String>>,
    session_unnamed: Vec<(String, String)>,
    session_retiring: BTreeSet<(String, String)>,
    /// Mooncake connector child process and quiescent registration state.
    connector_process: ProcessSnapshot,
    connector_client: Option<ClientId>,
    connector_next: u64,
    connector_offered: BTreeSet<u64>,
    connector_releasing: BTreeSet<u64>,
    /// Transfer Server child process, hardware calibration, RDMA exposures, and byte totals.
    transfers_process: ProcessSnapshot,
    transfers_client: Option<ClientId>,
    transfers_next_task: u64,
    transfers_sessions: BTreeMap<u64, ClientId>,
    transfers_next_session: u64,
    transfers_mapped: BTreeSet<StorageId>,
    transfers_calibration: HostCalibration,
    transfers_exposures: Exposures,
    transfers_totals: Vec<(String, Vec<TaskTotal>)>,
}

/// A client's connection as the boundary passes it, embedding its [`ConnectionSnapshot`].
#[derive(Serialize, Deserialize)]
struct ClientSnapshot {
    id: ClientId,
    connection: ConnectionSnapshot,
    pid: i32,
    pidfd: Option<usize>,
    role: Option<Role>,
    /// The version of the protocol the connection agreed on at its hello.
    version: u32,
    /// The server's child whose channel the connection is.
    child: Option<Child>,
}

/// Whether this build speaks every protocol version `protocol` the connections agreed on and
/// every runtime version `sessions` the sessions agreed on, and reads the buffer pools' image of
/// format `format`; the reason it does not otherwise.
fn speaks(protocol: &[u32], sessions: &[u32], format: u32) -> Result<(), String> {
    if let Some(version) = protocol.iter().find(|version| !VERSIONS.speaks(**version)) {
        return Err(format!(
            "a connection speaks protocol {version}; this build speaks protocol versions {VERSIONS}"
        ));
    }
    if let Some(version) = sessions
        .iter()
        .find(|version| !runtime::VERSIONS.speaks(**version))
    {
        return Err(format!(
            "a session speaks version {version} of the buffer pool's interface; this build \
             speaks versions {}",
            runtime::VERSIONS
        ));
    }
    if !FORMATS.speaks(format) {
        return Err(format!(
            "the buffer pools' image is of format {format}; this build reads formats {FORMATS}"
        ));
    }
    Ok(())
}

/// The pidfds a boundary names, each once.
#[derive(Default)]
struct Pidfds {
    descriptors: Vec<Arc<OwnedFd>>,
}

impl Pidfds {
    fn index(&mut self, pidfd: &Arc<OwnedFd>) -> usize {
        if let Some(index) = self
            .descriptors
            .iter()
            .position(|known| Arc::ptr_eq(known, pidfd))
        {
            return index;
        }
        self.descriptors.push(Arc::clone(pidfd));
        self.descriptors.len() - 1
    }
}

/// Writes one frame of `payload` with `descriptors` to `socket`, waiting for room as long as it
/// takes.
fn send_frame(socket: BorrowedFd<'_>, payload: &[u8], descriptors: Vec<OwnedFd>) -> io::Result<()> {
    for mut segment in service::frame::segments(payload, descriptors)? {
        while !segment.sent() {
            match segment.send(socket) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    wait(socket, rustix::event::PollFlags::OUT, None)?;
                }
                Err(error) => return Err(error),
            }
        }
    }
    Ok(())
}

/// Waits until `socket` is ready for `flags`, at most `timeout`.
fn wait(
    socket: BorrowedFd<'_>,
    flags: rustix::event::PollFlags,
    timeout: Option<Duration>,
) -> io::Result<()> {
    let timeout = timeout.map(|timeout| rustix::time::Timespec {
        tv_sec: i64::try_from(timeout.as_secs()).unwrap_or(i64::MAX),
        tv_nsec: i64::from(timeout.subsec_nanos()),
    });
    let mut fds = [rustix::event::PollFd::new(&socket, flags)];
    match rustix::event::poll(&mut fds, timeout.as_ref()) {
        Ok(_) | Err(rustix::io::Errno::INTR) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// One end of the handover's socket pair: frames received and not yet taken.
struct Link {
    stream: UnixStream,
    bytes: Vec<u8>,
    descriptors: VecDeque<OwnedFd>,
}

impl Link {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            bytes: Vec::new(),
            descriptors: VecDeque::new(),
        }
    }

    /// Sends `message` with `descriptors`.
    fn send<T: Serialize>(&self, message: &T, descriptors: Vec<OwnedFd>) -> io::Result<()> {
        let payload = ::storage::protocol::encode(message)?;
        send_frame(self.stream.as_fd(), &payload, descriptors)
    }

    /// The next frame, decoded, with its descriptors: waits for it on a blocking stream, and is
    /// `None` on a non-blocking one until it arrived whole.
    ///
    /// # Errors
    ///
    /// Fails when the peer closed its end, the stream fails or the frame does not decode.
    fn receive<T: for<'de> Deserialize<'de>>(&mut self) -> io::Result<Option<(T, Vec<OwnedFd>)>> {
        loop {
            if let Some((payload, descriptors)) =
                service::frame::take(&mut self.bytes, &mut self.descriptors)
            {
                return Ok(Some((::storage::protocol::decode(&payload)?, descriptors)));
            }
            let mut buffer = vec![0_u8; 1 << 16];
            match service::frame::receive_with_descriptors(
                self.stream.as_fd(),
                &mut buffer,
                &mut self.descriptors,
            ) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "the other end of the handover closed its link",
                    ));
                }
                Ok(received) => self.bytes.extend_from_slice(&buffer[..received]),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
    }
}

/// Where the predecessor's main loop and its pools' thread send what the successor reads: a
/// thread of its own writes each frame in the order it was sent, so neither waits for the
/// socket. A message that cannot be encoded fails the outbox, and no boundary is placed on it.
#[derive(Clone)]
pub(in crate::server) struct Outbox {
    frames: mpsc::Sender<(Vec<u8>, Vec<OwnedFd>)>,
    failed: Arc<AtomicBool>,
}

impl Outbox {
    /// The outbox of `stream`, whose writing thread ends once every outbox of it dropped or a
    /// write failed.
    fn start(stream: UnixStream) -> io::Result<(Self, JoinHandle<io::Result<()>>)> {
        let (frames, written) = mpsc::channel::<(Vec<u8>, Vec<OwnedFd>)>();
        let writer = std::thread::Builder::new()
            .name("storage-handover".into())
            .spawn(move || {
                for (payload, descriptors) in written {
                    send_frame(stream.as_fd(), &payload, descriptors)?;
                }
                Ok(())
            })?;
        let outbox = Self {
            frames,
            failed: Arc::new(AtomicBool::new(false)),
        };
        Ok((outbox, writer))
    }

    /// Sends `message` with `descriptors` after everything sent before, returning its encoded
    /// byte length (0 on encoding failure).
    pub(in crate::server) fn send(&self, message: &Message, descriptors: Vec<OwnedFd>) -> usize {
        match ::storage::protocol::encode(message) {
            Ok(payload) => {
                let len = payload.len();
                if self.frames.send((payload, descriptors)).is_err() {
                    self.failed.store(true, Ordering::Release);
                }
                len
            }
            Err(error) => {
                tracing::error!(%error, "a message of the storage server's handover cannot be encoded");
                self.failed.store(true, Ordering::Release);
                0
            }
        }
    }

    fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }
}

/// A server a successor took over ([`Server::succeed`]).
pub struct Succession {
    /// The server, which serves once it runs.
    pub server: Server,
    /// The lock of the listening socket, which the successor holds from then on.
    pub lock: SocketLock,
    /// The highest epoch the ledger names for each deployment, by the deployment's name.
    pub highest: Vec<(String, u64)>,
}

/// A switchover the process's owner asks of a running server ([`crate::Control::switch_to`]).
pub struct Switchover {
    /// The predecessor's end of the socket pair.
    pub channel: UnixStream,
    /// The settings the server serves with after the switchover; its own when unset.
    pub settings: Option<::storage::Settings>,
    /// Told how the switchover ended: `Ok` once the successor serves, and the reason the
    /// predecessor serves on otherwise.
    pub outcome: mpsc::Sender<Result<(), String>>,
}

/// Where a handover under way stands.
enum Phase {
    /// The versions were sent; the successor has not answered.
    Proposed,
    /// The storages left to send, by number.
    Copying(Vec<StorageId>),
    /// A pre-copied [`Message::Ledger`] snapshot was sent; waiting for [`Reply::LedgerReady`]
    /// while the server and its buffer pools keep serving.
    SyncingLedger(LedgerVersion),
    /// The pools' snapshots were sent; `prepared` names the ledger version the successor already
    /// restored and tallied, if any, and `pool_busy` is true only while the buffer-pool thread is
    /// draining a maintenance sweep after the main loop is already idle.
    Converging {
        prepared: Option<LedgerVersion>,
        pool_busy: bool,
    },
}

/// A ledger snapshot already validated, restored, and tallied in the successor before the
/// boundary arrives.
struct PreparedLedger {
    version: LedgerVersion,
    ledger: DeviceStorage,
    names: Names,
    storages: HashMap<StorageId, Backing>,
    totals: BTreeMap<[u8; 16], u64>,
    tally: super::quota::Tally,
    highest: Vec<(String, u64)>,
    places: PlacesMap,
    given: BTreeSet<Allocation>,
}

/// A client the boundary took its connection from: what the server keeps of it beside the
/// connection, nothing being queued or held for it then.
struct Parked {
    pid: i32,
    pidfd: Option<Arc<OwnedFd>>,
    role: Option<Role>,
    version: u32,
    child: Option<Child>,
}

impl Parked {
    fn of(client: Client) -> (Self, Connection) {
        let Client {
            connection,
            pid,
            pidfd,
            role,
            version,
            child,
            ..
        } = client;
        let parked = Self {
            pid,
            pidfd,
            role,
            version,
            child,
        };
        (parked, connection)
    }

    fn client(self, connection: Connection) -> Client {
        Client {
            connection,
            pid: self.pid,
            pidfd: self.pidfd,
            role: self.role,
            version: self.version,
            child: self.child,
            high: VecDeque::new(),
            low: VecDeque::new(),
            held: false,
            challenge: None,
        }
    }
}

/// What the predecessor gave up to send the boundary, which it takes back should the successor
/// refuse it: its clients with their connection snapshots and the owning [`FdTable`].
struct Taken {
    clients: Vec<(ClientId, Parked, ConnectionSnapshot)>,
    fds: FdTable,
}

/// Where a step left a switchover.
enum Step {
    /// It goes on.
    Going,
    /// The successor serves under this process id.
    Serving(u32),
    /// It ended without the successor serving, for this reason; what the boundary took when one
    /// left.
    Refused(String, Option<Taken>),
}

/// A switchover under way on the predecessor.
pub(super) struct Switching {
    settings: ::storage::Settings,
    link: Link,
    outbox: Outbox,
    writer: Option<JoinHandle<io::Result<()>>>,
    phase: Phase,
    /// The storages whose descriptors left, by number.
    sent: HashSet<StorageId>,
    /// How many [`Message::Ledger`] pre-copy rounds have been sent; from the second round on,
    /// new non-child client requests pause while the buffer pools keep serving so continuous
    /// ledger mutations cannot livelock convergence.
    ledger_rounds: u8,
    began: Instant,
    outcome: mpsc::Sender<Result<(), String>>,
}

impl Switching {
    /// The switchover link's descriptor, polled so the successor's replies wake the main loop
    /// immediately.
    pub(super) fn link_fd(&self) -> BorrowedFd<'_> {
        self.link.stream.as_fd()
    }

    /// Whether the main loop pauses reading new non-child client requests so a follow-up ledger
    /// pre-copy round is guaranteed to converge without livelock while the buffer pools serve on.
    pub(super) fn pause_client_intake(&self) -> bool {
        self.ledger_rounds >= 2
            && matches!(
                self.phase,
                Phase::SyncingLedger(_) | Phase::Converging { .. }
            )
    }

    /// How long the main loop may wait while the switchover converges:
    /// - `Some(Duration::ZERO)` while storage descriptor batches remain to send or the buffer-pool
    ///   thread is finishing an in-progress maintenance sweep after the main loop is idle;
    /// - `None` while awaiting the successor's initial `Reply::Accepted` on `link_fd()`;
    /// - `Some(remaining_until_convergence)` otherwise so every real event wakes `poll(2)`
    ///   directly with zero fixed polling timer.
    pub(super) fn wait(&self) -> Option<Duration> {
        match self.phase {
            Phase::Copying(_)
            | Phase::Converging {
                pool_busy: true, ..
            } => Some(Duration::ZERO),
            Phase::Proposed => None,
            Phase::SyncingLedger(_)
            | Phase::Converging {
                pool_busy: false, ..
            } => Some(CONVERGENCE.saturating_sub(self.began.elapsed())),
        }
    }
}

impl Server {
    /// The versions the clients' connections agreed on, the children's among them, which go on
    /// with the switchover, and the runtime versions the sessions agreed on.
    fn versions_in_use(&self) -> (Vec<u32>, Vec<u32>) {
        let protocol: BTreeSet<u32> = self
            .connections
            .clients
            .values()
            .filter(|client| client.role.is_some())
            .map(|client| client.version)
            .collect();
        (
            protocol.into_iter().collect(),
            self.sessions.versions().into_iter().collect(),
        )
    }

    /// Starts the switchover `switchover` asks for; one asked while another is under way is refused.
    pub(super) fn begin_switchover(&mut self, switchover: Switchover) {
        let Switchover {
            channel,
            settings,
            outcome,
        } = switchover;
        if self.switching.is_some() {
            let _ = outcome.send(Err("a switchover of the storage server is under way".into()));
            return;
        }
        let started = (|| -> io::Result<Switching> {
            let (outbox, writer) = Outbox::start(channel.try_clone()?)?;
            channel.set_nonblocking(true)?;
            let settings = settings.unwrap_or_else(|| self.settings.clone());
            let (protocol, runtime) = self.versions_in_use();
            outbox.send(
                &Message::Versions {
                    protocol,
                    runtime,
                    format: FORMATS.newest(),
                    settings: Box::new(settings.clone()),
                },
                Vec::new(),
            );
            Ok(Switching {
                settings,
                link: Link::new(channel),
                outbox,
                writer: Some(writer),
                phase: Phase::Proposed,
                sent: HashSet::new(),
                ledger_rounds: 0,
                began: Instant::now(),
                outcome: outcome.clone(),
            })
        })();
        match started {
            Ok(switching) => {
                self.traced(|_| serde_json::json!({ "kind": "handover_begun" }));
                tracing::info!("the storage server switches over to its successor");
                self.switching = Some(switching);
            }
            Err(error) => {
                let _ = outcome.send(Err(format!("the switchover cannot start: {error}")));
            }
        }
    }

    /// Advances the switchover under way by one step: reads the successor's answer, sends the next
    /// batch of storages, or places the boundary once nothing is in flight. Returns, once the
    /// successor serves, where its success is told: this server then holds nothing it may act
    /// on, and the caller lets it go ([`Server::retire`]) before it tells the success. A switchover
    /// that fails or is refused ends here, its outcome told, and the server serves on with
    /// everything it held.
    ///
    /// # Errors
    ///
    /// Fails when the successor's link ends after the boundary left without its answer: the
    /// successor may serve the pools then, so this server serves nothing any more.
    pub(super) fn step_switchover(
        &mut self,
        lock: &SocketLock,
    ) -> io::Result<Option<mpsc::Sender<Result<(), String>>>> {
        let Some(mut switching) = self.switching.take() else {
            return Ok(None);
        };
        match self.advance(&mut switching, lock) {
            Ok(Step::Going) => {
                self.switching = Some(switching);
                Ok(None)
            }
            Ok(Step::Serving(successor)) => {
                self.traced(
                    |_| serde_json::json!({ "kind": "handed_over", "successor": successor }),
                );
                Ok(Some(switching.outcome))
            }
            Ok(Step::Refused(refusal, taken)) => {
                self.refused(switching, &refusal, taken);
                Ok(None)
            }
            Err(error) => {
                let _ = switching.outcome.send(Err(error.to_string()));
                Err(error)
            }
        }
    }

    /// One step of `switching`: whether it goes on, the successor serves, or the switchover ends
    /// with a refusal and what the boundary took, if one left.
    ///
    /// # Errors
    ///
    /// Fails when the successor's answer to the boundary does not come.
    fn advance(&mut self, switching: &mut Switching, lock: &SocketLock) -> io::Result<Step> {
        match self.converge(switching, lock) {
            Ok(Some(taken)) => self.answer(switching, taken),
            Ok(None) => Ok(Step::Going),
            Err(refusal) => Ok(Step::Refused(refusal, None)),
        }
    }

    /// Waits for the successor's answer to the boundary that left, with what it took: the
    /// main loop serves nothing meanwhile, since its clients and its pools are the successor's
    /// once it serves.
    fn answer(&mut self, switching: &mut Switching, taken: Taken) -> io::Result<Step> {
        switching.link.stream.set_nonblocking(false)?;
        match switching.link.receive::<Reply>() {
            Ok(Some((Reply::Serving(successor), _))) => Ok(Step::Serving(successor)),
            Ok(Some((Reply::Refused(reason), _))) => Ok(Step::Refused(
                format!("the successor refuses the boundary: {reason}"),
                Some(taken),
            )),
            Ok(Some((reply, _))) => Err(io::Error::other(format!(
                "the successor answered the boundary with {reply:?}"
            ))),
            Ok(None) => Err(io::Error::other("the successor's link does not block")),
            Err(error) => Err(io::Error::other(format!(
                "the successor did not answer the boundary, and may serve its pools: {error}"
            ))),
        }
    }

    /// Converges `switching` on its boundary: the taken state once the boundary left, `None`
    /// while the switchover goes on, and the reason it ends otherwise.
    fn converge(
        &mut self,
        switching: &mut Switching,
        lock: &SocketLock,
    ) -> Result<Option<Taken>, String> {
        let failed = |what: &str, error: io::Error| format!("{what}: {error}");
        if switching.outbox.failed()
            || switching
                .writer
                .as_ref()
                .is_some_and(JoinHandle::is_finished)
        {
            let ended = switching
                .writer
                .take()
                .map(|writer| match writer.join() {
                    Ok(Err(error)) => error.to_string(),
                    _ => "the switchover's writer ended".to_owned(),
                })
                .unwrap_or_default();
            return Err(format!("the switchover's link failed: {ended}"));
        }
        let reply = switching
            .link
            .receive::<Reply>()
            .map_err(|error| failed("the successor's link", error))?
            .map(|(reply, _)| reply);
        match (&mut switching.phase, reply) {
            (_, Some(Reply::Refused(reason))) => Err(format!("the successor refuses: {reason}")),
            (Phase::Proposed, Some(Reply::Accepted)) => {
                // The storages the pre-copy sends: every one but those whose allocation is under
                // way, which the boundary carries once it settled.
                let pending: Vec<StorageId> = self
                    .store
                    .storages
                    .keys()
                    .filter(|storage| !self.transfers.allocating.contains_key(storage))
                    .copied()
                    .collect();
                switching.phase = Phase::Copying(pending);
                Ok(None)
            }
            (Phase::SyncingLedger(expected), Some(Reply::LedgerReady(ready))) => {
                if ready != *expected {
                    return Err(format!(
                        "the successor prepared ledger {ready:?} instead of {expected:?}"
                    ));
                }
                switching.phase = Phase::Converging {
                    prepared: Some(ready),
                    pool_busy: false,
                };
                self.try_converge(switching, lock)
            }
            (_, Some(reply)) => Err(format!("the successor answered {reply:?} out of turn")),
            (Phase::Copying(pending), None) => {
                let batch: Vec<StorageId> = pending
                    .drain(pending.len().saturating_sub(MAX_DESCRIPTORS)..)
                    .filter(|storage| self.store.storages.contains_key(storage))
                    .collect();
                let mut descriptors = Vec::with_capacity(batch.len());
                for storage in &batch {
                    let backing = &self.store.storages[storage];
                    descriptors.push(
                        backing
                            .descriptor
                            .try_clone()
                            .map_err(|error| failed("duplicating a storage's descriptor", error))?,
                    );
                }
                switching.sent.extend(batch.iter().copied());
                switching
                    .outbox
                    .send(&Message::Storages(batch), descriptors);
                if pending.is_empty() {
                    self.sessions
                        .precopy(switching.outbox.clone())
                        .map_err(|error| failed("snapshotting the buffer pools", error))?;
                    switching.phase = Phase::Converging {
                        prepared: None,
                        pool_busy: false,
                    };
                }
                Ok(None)
            }
            (Phase::SyncingLedger(_), None) => {
                if switching.began.elapsed() > CONVERGENCE {
                    return Err(format!(
                        "no boundary within {CONVERGENCE:?}: the successor did not finish \
                         preparing the ledger"
                    ));
                }
                Ok(None)
            }
            (Phase::Converging { .. }, None) => self.try_converge(switching, lock),
            (Phase::Proposed, None) => Ok(None),
        }
    }

    /// The current version of the ledger, storage table, GPU totals, interned names, placed
    /// device-region runs, and Transfer Server allocations.
    fn ledger_state_version(&self) -> LedgerVersion {
        (
            self.store.ledger_version,
            self.store.names.count(),
            self.sessions.places_version(),
            self.transfers.given_version(),
        )
    }

    /// Advances `Phase::Converging`: pre-copies the ledger once the main loop is quiet (while
    /// the buffer pools keep serving), and places the boundary once the successor has prepared
    /// the current ledger version.
    fn try_converge(
        &mut self,
        switching: &mut Switching,
        lock: &SocketLock,
    ) -> Result<Option<Taken>, String> {
        let failed = |what: &str, error: io::Error| format!("{what}: {error}");
        if switching.began.elapsed() > CONVERGENCE {
            return Err(format!(
                "no boundary within {CONVERGENCE:?}: something of the server stayed in flight"
            ));
        }
        if !self.main_loop_quiet() {
            if let Phase::Converging { pool_busy, .. } = &mut switching.phase {
                *pool_busy = false;
            }
            return Ok(None);
        }
        let prepared = match switching.phase {
            Phase::Converging { prepared, .. } => prepared,
            _ => return Ok(None),
        };
        let current = self.ledger_state_version();
        if prepared != Some(current) {
            // Send any storage descriptors created since the previous pre-copy round so the
            // successor has every descriptor referenced by `LedgerSnapshot`.
            let unsent: Vec<StorageId> = self
                .store
                .storages
                .keys()
                .filter(|id| !switching.sent.contains(id))
                .copied()
                .collect();
            for chunk in unsent.chunks(MAX_DESCRIPTORS) {
                let mut descriptors = Vec::with_capacity(chunk.len());
                for id in chunk {
                    descriptors.push(
                        self.store.storages[id]
                            .descriptor
                            .try_clone()
                            .map_err(|error| failed("duplicating a storage's descriptor", error))?,
                    );
                }
                switching.sent.extend(chunk.iter().copied());
                switching
                    .outbox
                    .send(&Message::Storages(chunk.to_vec()), descriptors);
            }
            let snapshot = LedgerSnapshot {
                version: current,
                ledger: self.store.ledger.image(),
                names: self.store.names.clone(),
                storages: self
                    .store
                    .storages
                    .iter()
                    .map(|(id, backing)| (*id, backing.record))
                    .collect(),
                totals: self
                    .store
                    .totals
                    .iter()
                    .map(|(gpu, bytes)| (*gpu, *bytes))
                    .collect(),
                places: self.sessions.places_snapshot(),
                given: self.transfers.given_snapshot(),
            };
            switching
                .outbox
                .send(&Message::Ledger(Box::new(snapshot)), Vec::new());
            switching.ledger_rounds = switching.ledger_rounds.saturating_add(1);
            switching.phase = Phase::SyncingLedger(current);
            return Ok(None);
        }
        let mut fds = FdTable::new();
        let Some(session_pools) = self
            .sessions
            .boundary(&mut fds)
            .map_err(|error| failed("placing the buffer pools' boundary", error))?
        else {
            if let Phase::Converging { pool_busy, .. } = &mut switching.phase {
                *pool_busy = !self.sessions.has_active_tasks();
            }
            return Ok(None);
        };
        let stopped = Instant::now();
        let (taken, boundary_bytes) =
            match self.send_boundary(switching, lock, session_pools, fds, current) {
                Ok(sent) => sent,
                Err(error) => {
                    // The pools' thread stopped for a boundary that did not leave.
                    self.sessions.resume_serving();
                    return Err(failed("sending the boundary", error));
                }
            };
        // How long the main loop stops for the boundary's encoding; the successor's
        // restore follows.
        let encoded_ms = stopped.elapsed().as_secs_f64() * 1e3;
        self.traced(|_| serde_json::json!({ "kind": "boundary", "encoded_ms": encoded_ms }));
        tracing::info!(
            encoded_ms,
            boundary_bytes,
            since_request_ms = switching.began.elapsed().as_secs_f64() * 1e3,
            "the storage server's boundary left for its successor"
        );
        Ok(Some(taken))
    }

    /// Whether nothing of the main loop is in flight: no request waits or is held, the ledger
    /// has no output out (no fence, no follow of a session's engine, no allocation, no move and
    /// no derivation runs), neither child runs a task nor waits for a release, no exposure waits
    /// for the Transfer Server, no revocation waits for its readers, and every reply and event
    /// was written. The ledger's image crosses the boundary, and an output it gave cannot.
    fn main_loop_quiet(&self) -> bool {
        self.shootdowns.is_empty()
            && self.reclaim.is_quiescent()
            && self.moves.is_empty()
            && self.derives.is_empty()
            && self.sessions.peer_weights_idle()
            && self.kv_storage.is_quiescent()
            && self.transfers.quiescent()
            && self.connections.is_quiescent()
    }

    /// Encodes the main loop's state with `sessions` and sends it with its [`FdTable`]. The
    /// clients' connections are checkpointed into `fds` and kept in [`Taken`] so they can be
    /// restored should the successor refuse.
    fn send_boundary(
        &mut self,
        switching: &Switching,
        lock: &SocketLock,
        session_pools: PoolBoundaries,
        mut fds: FdTable,
        ledger_version: LedgerVersion,
    ) -> io::Result<(Taken, usize)> {
        let (protocol, runtime) = self.versions_in_use();
        let socket = self.socket()?;
        let mut pidfds = Pidfds::default();
        let mut parked = Vec::with_capacity(self.connections.clients.len());
        let mut clients = Vec::with_capacity(self.connections.clients.len());
        let mut failure = None;
        for (id, client) in std::mem::take(&mut self.connections.clients) {
            let (client, connection) = Parked::of(client);
            // The connection is checkpointable: nothing waits to be written to it, and no
            // descriptor waits to be taken from it (`main_loop_quiet`).
            let snap = match connection.checkpoint(&mut fds) {
                Ok(snap) => snap,
                Err(error) => {
                    tracing::error!(%error, client = id, "a storage client's connection cannot checkpoint");
                    failure.get_or_insert(error);
                    continue;
                }
            };
            clients.push(ClientSnapshot {
                id,
                connection: snap.clone(),
                pid: client.pid,
                pidfd: client.pidfd.as_ref().map(|pidfd| pidfds.index(pidfd)),
                role: client.role.clone(),
                version: client.version,
                child: client.child,
            });
            parked.push((id, client, snap));
        }
        if let Some(error) = failure {
            self.take_back(Taken {
                clients: parked,
                fds,
            });
            return Err(error);
        }
        let encoded = (|| -> io::Result<(State, Vec<OwnedFd>)> {
            let peers = self
                .connections
                .peers
                .iter()
                .map(|(id, (pid, pidfd))| (*id, *pid, pidfds.index(pidfd)))
                .collect();
            let connector_process = self
                .kv_storage
                .process
                .checkpoint_ref(|pidfd| pidfds.index(pidfd));
            let transfers_process = self
                .transfers
                .process
                .checkpoint_ref(|pidfd| pidfds.index(pidfd));
            // A listener for other hosts the next settings state otherwise is bound by the
            // successor; this one closes with this server.
            let tcp = self
                .connections
                .tcp
                .as_ref()
                .filter(|_| switching.settings.server.tcp == self.settings.server.tcp);
            let listener_fd = fds.push(OwnedFd::from(self.connections.listener.try_clone()?));
            let lock_fd = fds.push(lock.duplicate()?);
            let tcp = match tcp {
                Some((listener, address)) => {
                    let slot = fds.push(OwnedFd::from(listener.try_clone()?));
                    Some((*address, slot))
                }
                None => None,
            };
            let mut pidfd_slots = Vec::with_capacity(pidfds.descriptors.len());
            for pidfd in &pidfds.descriptors {
                pidfd_slots.push(fds.push(pidfd.as_fd().try_clone_to_owned()?));
            }
            let wire_fds = fds.clone_all()?;
            let state = State {
                protocol,
                runtime,
                format: FORMATS.newest(),
                listener_fd,
                lock: SocketLockSnapshot {
                    fd: lock_fd,
                    socket,
                },
                settings: switching.settings.clone(),
                tcp,
                pidfds: pidfd_slots,
                clients,
                next_client: self.connections.next_client,
                ledger_version,
                peers,
                next_part: self.store.next_part,
                session_pools,
                session_open: self.sessions.open.clone(),
                session_hosts: self.sessions.hosts.clone(),
                session_part_bytes: self.sessions.part_bytes.clone(),
                session_parts: self.sessions.parts.clone(),
                session_remote: self.sessions.remote.clone(),
                session_next: self.sessions.next,
                session_rolled: self.sessions.rolled.clone(),
                session_versions: self.sessions.versions.clone(),
                session_quarantined: self
                    .sessions
                    .quarantined
                    .keys()
                    .map(|(deployment, (queue, request))| (deployment.clone(), *queue, request.0))
                    .collect(),
                session_secrets: self.sessions.secrets.all(),
                session_host_names: self.sessions.host_names.clone(),
                session_unnamed: self.sessions.unnamed.clone(),
                session_retiring: self.sessions.retiring.clone(),
                connector_process,
                connector_client: self.kv_storage.client,
                connector_next: self.kv_storage.next,
                connector_offered: self.kv_storage.offered.clone(),
                connector_releasing: self.kv_storage.releasing.clone(),
                transfers_process,
                transfers_client: self.transfers.client,
                transfers_next_task: self.transfers.next_task,
                transfers_sessions: self.transfers.sessions.clone(),
                transfers_next_session: self.transfers.next_session,
                transfers_mapped: self.transfers.mapped.clone(),
                transfers_calibration: self.transfers.calibration.clone(),
                transfers_exposures: self.transfers.exposures.clone_quiescent(),
                transfers_totals: self.transfers.all_totals(),
            };
            Ok((state, wire_fds))
        })();
        let taken = Taken {
            clients: parked,
            fds,
        };
        match encoded {
            Ok((state, descriptors)) => {
                let message = Message::Boundary(Box::new(state));
                let boundary_bytes = switching.outbox.send(&message, descriptors);
                Ok((taken, boundary_bytes))
            }
            Err(error) => {
                self.take_back(taken);
                Err(error)
            }
        }
    }

    /// Takes back what a boundary the successor did not take took: each client with its
    /// connection restored from its [`ConnectionSnapshot`].
    fn take_back(&mut self, mut taken: Taken) {
        for (id, client, snap) in taken.clients {
            match Connection::restore(snap, &mut taken.fds, &()) {
                Ok(connection) => {
                    self.connections
                        .clients
                        .insert(id, client.client(connection));
                }
                Err(error) => {
                    tracing::error!(%error, client = id, "a storage client's connection cannot be restored");
                }
            }
        }
    }

    /// A switchover that ended without the successor serving: its outcome is told with
    /// `refusal`, and the server serves on with everything it held, its pools' thread too.
    fn refused(&mut self, switching: Switching, refusal: &str, taken: Option<Taken>) {
        tracing::warn!(%refusal, "the storage server serves on: its switchover ended");
        self.traced(|_| serde_json::json!({ "kind": "handover_refused" }));
        let Switching {
            outbox,
            writer,
            outcome,
            link,
            ..
        } = switching;
        if let Some(taken) = taken {
            self.take_back(taken);
            self.sessions.resume_serving();
        }
        // The pools' thread may still hold an outbox while its snapshots left: it sends no more.
        self.sessions.end_precopy();
        drop((outbox, link));
        if let Some(writer) = writer {
            let _ = writer.join();
        }
        let _ = outcome.send(Err(refusal.to_owned()));
    }

    /// Lets go of everything after the successor took it over, without another write to a
    /// client, a ring or a child: the pools' thread lets go of its pools and the supervisors of
    /// their processes, which go on under the successor. What is left of this server closes
    /// only its own copies of the descriptors.
    ///
    /// # Errors
    ///
    /// Fails when the pools' thread ended.
    pub(super) fn retire(&mut self) -> io::Result<()> {
        self.sessions.retire()?;
        self.kv_storage.let_go();
        self.transfers.process.let_go();
        tracing::info!("the storage server's successor serves");
        Ok(())
    }

    /// Re-binds every client and peer whose process is `predecessor` to this process: the
    /// connections the predecessor's process held as a client of its own server passed to this
    /// process with the rest of it.
    ///
    /// # Errors
    ///
    /// Fails when this process's pidfd cannot be opened.
    pub(super) fn rebind(&mut self, predecessor: i32) -> io::Result<()> {
        let own = rustix::process::getpid();
        let pidfd = Arc::new(rustix::process::pidfd_open(
            own,
            rustix::process::PidfdFlags::empty(),
        )?);
        let pid = own.as_raw_nonzero().get();
        for client in self
            .connections
            .clients
            .values_mut()
            .filter(|client| client.pid == predecessor)
        {
            client.pid = pid;
            client.pidfd = Some(Arc::clone(&pidfd));
        }
        for (peer, peer_pidfd) in self
            .connections
            .peers
            .values_mut()
            .filter(|(peer, _)| *peer == predecessor)
        {
            *peer = pid;
            *peer_pidfd = Arc::clone(&pidfd);
        }
        Ok(())
    }

    /// Takes the server over from the predecessor at the other end of `channel` as a successor:
    /// reads the versions, the pre-copy and the boundary, and serves from then on, running its
    /// children from `program` once one of them ends.
    ///
    /// # Errors
    ///
    /// Fails, having told the predecessor why, when this build does not speak the versions in
    /// use or the state cannot be taken over; fails also when the predecessor closed the link.
    pub fn succeed(
        channel: UnixStream,
        node: String,
        program: Option<Program>,
    ) -> io::Result<Succession> {
        let mut link = Link::new(channel);
        let mut restoring: Option<Restoring> = None;
        let mut image_format = FORMATS.newest();
        let mut stored: HashMap<StorageId, OwnedFd> = HashMap::new();
        let mut prepared: Option<PreparedLedger> = None;
        // The first restore or replay that failed: the boundary is refused then.
        let mut failure: Option<String> = None;
        loop {
            let (message, descriptors) = link
                .receive::<Message>()?
                .ok_or_else(|| io::Error::other("the handover's link does not block"))?;
            match message {
                Message::Versions {
                    protocol,
                    runtime,
                    format,
                    settings,
                } => {
                    if let Err(reason) = speaks(&protocol, &runtime, format) {
                        link.send(&Reply::Refused(reason.clone()), Vec::new())?;
                        return Err(io::Error::other(reason));
                    }
                    image_format = format;
                    restoring = Some(Restoring::start(&settings.server)?);
                    link.send(&Reply::Accepted, Vec::new())?;
                }
                Message::Storages(numbers) => {
                    if numbers.len() != descriptors.len() {
                        failure.get_or_insert_with(|| {
                            "a batch of storages lacks descriptors".to_owned()
                        });
                    }
                    stored.extend(numbers.into_iter().zip(descriptors));
                }
                Message::Pool { deployment, image } => {
                    if let (Some(restoring), None) = (&restoring, &failure)
                        && let Err(error) = restoring.restore(deployment, image_format, image)
                    {
                        failure = Some(error.to_string());
                    }
                }
                Message::Log {
                    deployment,
                    records,
                } => {
                    if let (Some(restoring), None) = (&restoring, &failure)
                        && let Err(error) = restoring.replay(deployment, records)
                    {
                        failure = Some(error.to_string());
                    }
                }
                Message::Ledger(snapshot) => {
                    if let Some(reason) = failure.take() {
                        link.send(&Reply::Refused(reason.clone()), Vec::new())?;
                        return Err(io::Error::other(reason));
                    }
                    // Return descriptors from any earlier pre-copy round so still-live storages
                    // remain available to the fresh snapshot.
                    if let Some(previous) = prepared.take() {
                        for (id, backing) in previous.storages {
                            stored.insert(id, backing.descriptor);
                        }
                    }
                    match Self::prepare_ledger(*snapshot, &mut stored) {
                        Ok(ready) => {
                            let version = ready.version;
                            prepared = Some(ready);
                            link.send(&Reply::LedgerReady(version), Vec::new())?;
                        }
                        Err(error) => {
                            link.send(&Reply::Refused(error.to_string()), Vec::new())?;
                            return Err(error);
                        }
                    }
                }
                Message::Boundary(state) => {
                    // What the predecessor sent and let go of before the boundary closes here.
                    drop(stored);
                    let taken = match (restoring.take(), prepared.take(), failure) {
                        (Some(restoring), Some(prepared), None) => Self::take_boundary(
                            *state,
                            descriptors,
                            prepared,
                            restoring,
                            node,
                            program,
                        ),
                        (None, _, _) => {
                            Err(io::Error::other("the boundary came before the versions"))
                        }
                        (_, None, _) => {
                            Err(io::Error::other("the boundary came before the ledger"))
                        }
                        (_, _, Some(failure)) => Err(io::Error::other(failure)),
                    };
                    return match taken {
                        Ok(taken) => {
                            link.send(&Reply::Serving(std::process::id()), Vec::new())?;
                            Ok(taken)
                        }
                        Err(error) => {
                            link.send(&Reply::Refused(error.to_string()), Vec::new())?;
                            Err(error)
                        }
                    };
                }
            }
        }
    }

    /// Validates, restores, and tallies a pre-copied [`LedgerSnapshot`] against the descriptors
    /// in `stored` while the predecessor keeps serving.
    fn prepare_ledger(
        snapshot: LedgerSnapshot,
        stored: &mut HashMap<StorageId, OwnedFd>,
    ) -> io::Result<PreparedLedger> {
        let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
        let mut storages = HashMap::with_capacity(snapshot.storages.len());
        for (id, record) in snapshot.storages {
            let descriptor = stored
                .remove(&id)
                .ok_or_else(|| invalid("a storage's descriptor did not come"))?;
            storages.insert(id, Backing { record, descriptor });
        }
        let highest = highest_epochs(&snapshot.ledger, &snapshot.names);
        // The image is checked against the ledger's invariant before the ledger is rebuilt
        // from it: a state that does not hold it is not gone on with.
        let mut ledger = DeviceStorage::restore(snapshot.ledger)
            .ok_or_else(|| invalid("the boundary's ledger does not hold the ledger's invariant"))?;
        let tally = super::quota::Tally::from_ledger(&ledger, &snapshot.names, &storages);
        ledger.track_changes();
        Ok(PreparedLedger {
            version: snapshot.version,
            ledger,
            names: snapshot.names,
            storages,
            totals: snapshot.totals.into_iter().collect(),
            tally,
            highest,
            places: snapshot.places.into_iter().collect(),
            given: snapshot.given.into_iter().collect(),
        })
    }

    /// Restores the server from the boundary `state` and its descriptor table `descriptors`,
    /// combining it with the already-restored ledger `prepared` and `restoring`.
    fn take_boundary(
        state: State,
        descriptors: Vec<OwnedFd>,
        prepared: PreparedLedger,
        restoring: Restoring,
        node: String,
        program: Option<Program>,
    ) -> io::Result<Succession> {
        let started = Instant::now();
        let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
        speaks(&state.protocol, &state.runtime, state.format).map_err(io::Error::other)?;
        if prepared.version != state.ledger_version {
            return Err(invalid(
                "the boundary's ledger version does not match the prepared ledger",
            ));
        }
        let mut fds = FdTable::from_fds(descriptors);
        let listener = UnixListener::from(fds.take(state.listener_fd)?);
        listener.set_nonblocking(true)?;
        let lock = SocketLock::restore(state.lock, &mut fds, &())?;
        let tcp = match (state.tcp, &state.settings.server.tcp) {
            (Some((address, slot)), _) => {
                let listener = std::net::TcpListener::from(fds.take(slot)?);
                listener.set_nonblocking(true)?;
                Some((listener, address))
            }
            // The predecessor accepted other hosts elsewhere or not at all: the successor binds
            // the endpoint its settings state now.
            (None, Some(endpoint)) => {
                let listener = super::bind_tcp(endpoint)?;
                listener.set_nonblocking(true)?;
                let address = listener.local_addr()?;
                tracing::info!(%address, "accepting other hosts' connections");
                Some((listener, address))
            }
            (None, None) => None,
        };
        let pidfds: Vec<Arc<OwnedFd>> = state
            .pidfds
            .into_iter()
            .map(|slot| fds.take(slot).map(Arc::new))
            .collect::<io::Result<_>>()?;
        let pidfd = |index: usize| {
            pidfds
                .get(index)
                .cloned()
                .ok_or_else(|| invalid("a pidfd index is out of range"))
        };
        let mut clients = BTreeMap::new();
        for client in state.clients {
            let connection = Connection::restore(client.connection, &mut fds, &())?;
            clients.insert(
                client.id,
                Client {
                    connection,
                    pid: client.pid,
                    pidfd: client.pidfd.map(pidfd).transpose()?,
                    role: client.role,
                    version: client.version,
                    child: client.child,
                    high: VecDeque::new(),
                    low: VecDeque::new(),
                    held: false,
                    challenge: None,
                },
            );
        }
        let mut peers = HashMap::with_capacity(state.peers.len());
        for (id, pid, index) in state.peers {
            peers.insert(id, (pid, pidfd(index)?));
        }
        let PreparedLedger {
            ledger,
            names,
            storages,
            totals,
            tally,
            highest,
            places,
            given,
            ..
        } = prepared;
        let backoff = Backoff::of(&state.settings.server);
        let kv_storage = KvStorage::restore(
            state.connector_process,
            (
                state.connector_client,
                state.connector_next,
                state.connector_offered,
                state.connector_releasing,
            ),
            backoff,
            pidfd,
        )?;
        let transfers = Transfers::restore(
            state.transfers_process,
            (
                state.transfers_client,
                state.transfers_next_task,
                state.transfers_sessions,
                state.transfers_next_session,
                state.transfers_mapped,
            ),
            (
                state.transfers_calibration,
                state.transfers_exposures,
                state.transfers_totals,
            ),
            given,
            backoff,
            pidfd,
        )?;
        let shootdowns = ShootDowns::new(state.settings.server.shoot_down())?;
        let directory = crate::directory::Directory::new(node.clone(), &state.settings)?;
        // The pools are served from here on: nothing above may refuse the boundary after the
        // successor's first ring operation.
        let mut sessions = Sessions::take_over_thread(
            state.session_pools,
            &mut fds,
            places,
            restoring,
            &state.settings.server,
        )?;
        sessions.open = state.session_open;
        sessions.hosts = state.session_hosts;
        sessions.part_bytes = state.session_part_bytes;
        sessions.parts = state.session_parts;
        sessions.refresh_next_pool();
        sessions.remote = state.session_remote;
        sessions.next = state.session_next;
        sessions.rolled = state.session_rolled;
        sessions.versions = state.session_versions;
        sessions.quarantined = state
            .session_quarantined
            .into_iter()
            .map(|(deployment, queue, request)| ((deployment, (queue, RequestId(request))), None))
            .collect();
        sessions.secrets = Secrets::of(state.session_secrets);
        sessions.host_names = state.session_host_names;
        sessions.unnamed = state.session_unnamed;
        sessions.retiring = state.session_retiring;
        let mut server = Self {
            connections: Connections::from_parts(listener, tcp, clients, state.next_client, peers),
            store: Store::from_parts(storages, state.next_part, ledger, names, tally, totals),
            reclaim: super::reclaim::Coordinator::new()?,
            shootdowns,
            kv_storage,
            transfers,
            program,
            moves: Moves::default(),
            derives: super::derives::Derives::default(),
            switching: None,
            trace: Trace::default(),
            sessions,
            readiness: None,
            // The directory is not passed on: every node, this one among them, states its
            // pages again with its next report, on the connections the server goes on with.
            directory,
            settings: state.settings.clone(),
            node,
            pending_plan_notices: std::collections::VecDeque::new(),
            host_fd_closer: None,
        };
        // Re-register connected local workers and engine heads with the reclaim coordinator.
        let connected: Vec<(ClientId, String, u64, bool)> = server
            .connections
            .clients
            .iter()
            .filter_map(|(&cid, client)| {
                client.pidfd.as_ref()?;
                match &client.role {
                    Some(Role::Worker { scope, epoch, .. }) => {
                        Some((cid, scope.deployment.clone(), *epoch, false))
                    }
                    Some(Role::Head {
                        deployment, epoch, ..
                    }) => Some((cid, deployment.clone(), *epoch, *epoch > 0)),
                    _ => None,
                }
            })
            .collect();
        for (cid, deployment, epoch, is_engine_head) in connected {
            let dep_id = server.store.names.deployment_id(&deployment);
            server
                .reclaim
                .note_connected_proc(cid, dep_id, epoch, is_engine_head);
        }
        server.watch_pools(state.settings.server.buffer_pool_trace.clone());
        // The trace goes on in a new file, whose first record is the state the server took over.
        server.trace = Trace::open(state.settings.server.server_trace.as_deref());
        server.traced(|_| serde_json::json!({ "kind": "taken_over" }));
        tracing::info!(
            clients = server.connections.clients.len(),
            tensors = server.store.ledger.list_tensors().count(),
            take_over_ms = started.elapsed().as_secs_f64() * 1e3,
            "the storage server serves after its predecessor"
        );
        Ok(Succession {
            server,
            lock,
            highest,
        })
    }
}

/// The highest epoch the ledger image `ledger` names for each deployment across its claimed,
/// published, discarded and tensor-publisher epochs, by the deployment's name.
fn highest_epochs(ledger: &LedgerImage, names: &Names) -> Vec<(String, u64)> {
    let mut highest: BTreeMap<String, u64> = BTreeMap::new();
    let mut note = |deployment: u32, epoch: u64| {
        let name = names.deployment(deployment).to_owned();
        let entry = highest.entry(name).or_default();
        *entry = (*entry).max(epoch);
    };
    for (deployment, epochs) in &ledger.deployments {
        for epoch in epochs
            .epochs
            .iter()
            .chain(epochs.published.iter())
            .chain(epochs.discarded.iter())
        {
            note(*deployment, *epoch);
        }
    }
    for (_, tensor) in &ledger.tensors {
        note(tensor.publisher.0, tensor.publisher.1);
    }
    highest.into_iter().collect()
}

#[cfg(test)]
mod tests;
