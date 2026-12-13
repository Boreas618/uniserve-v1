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
//!    version, and the predecessor goes on serving. The images are of the format the
//!    predecessor's own predecessor wrote until the update that started the predecessor's process
//!    committed, and of its build's newest format from then on (`Server::image_format`); until
//!    then its new connections agree on no newer storage protocol version than its predecessor's
//!    did (`super::Previous`): an update that rolls back hands the pools to the build before it in
//!    a format that build reads, with connections in versions it speaks. A pool whose state that
//!    format cannot state sends its image once it is in one it can.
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
//!    holds each replayed pool to the questions and moves the predecessor's pool waits for its
//!    allocators and workers to answer, as the boundary states them (a question one process
//!    holds open and the other does not know would never be answered),
//!    opens the queue pairs (after the predecessor's last ring operation) and serves them,
//!    rebuilds the main loop, and states it serves ([`HandoverReply::Serving`]); the predecessor lets go
//!    of everything without another write. A successor that cannot take the boundary over
//!    refuses it before it serves anything, and the predecessor serves on with everything it
//!    held.
//!
//! The predecessor converges on a boundary within [`CONVERGENCE`] of the request; past it, it
//! refuses the handover and serves on. A storage client whose peer process is the predecessor
//! itself (its daemon's own connections) passes over with it; the successor's owner re-binds
//! those to the successor's process once the predecessor ends ([`Server::rebind`]).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io;
use std::marker::PhantomData;
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ::storage::protocol::{Allocation, Child, Role, StorageRecord, VERSIONS};
use ::storage::runtime;
use hlse_core::Machine as _;
use hlse_core::device_storage::Image as LedgerImage;
use hlse_core::succession::{
    AbortReason, Input as SuccessionInput, LedgerVersion as CoreLedgerVersion,
    Output as SuccessionOutput, Succession as SuccessionMachine,
};
use serde::{Deserialize, Serialize};
use service::frame::MAX_DESCRIPTORS;
use service::host::{SocketLock, SocketLockSnapshot};
use service::{
    Checkpointable as _, Connection, ConnectionSnapshot, FdTable, HandoverReply, Inheritance,
    Message as _,
};

use super::connections::Connections;
use super::exposures::ExposuresInFlight;
use super::kv_storage::{KvStorage, KvStorageBoundary, KvStorageInFlight};
use super::ledger::{Backing, Names, PreparedStore, Store};
use super::moves::Moves;
use super::reclaim::ReclaimBoundary;
use super::sessions::{Places, PlacesMap, Restoring, Sessions, SessionsBoundary, SessionsInFlight};
use super::shoot::ShootDowns;
use super::trace::Trace;
use super::transfers::{Transfers, TransfersBoundary, TransfersInFlight};
use super::{Client, Previous, Server, StorageId};
use crate::ClientId;
use crate::buffer_pool::FORMATS;
use crate::child::{Backoff, Program};

/// Zero-sized compile-time witness proving that transient in-flight state `T` was observed
/// completely empty before placing a live switchover boundary.
///
/// Can only be minted by [`MustBeEmpty::prove_empty`], preventing callers from checkpointing a
/// subsystem without first checking every in-flight field.
pub(in crate::server) struct EmptyWitness<T: ?Sized>(PhantomData<fn() -> T>);

/// Transient in-flight state that must be completely empty before a live switchover boundary.
///
/// Implementations must exhaustively destructure `self` (no `..`) so adding any new in-flight
/// field forces a compile-time decision on how quiescence is checked.
pub(in crate::server) trait MustBeEmpty {
    /// Returns `true` iff no transient work remains in flight.
    fn is_empty(&self) -> bool;

    /// Proves that `self` is empty, returning an [`EmptyWitness`] if quiescent.
    fn prove_empty(&self) -> Option<EmptyWitness<Self>> {
        self.is_empty().then_some(EmptyWitness(PhantomData))
    }
}

/// Aggregate compile-time quiescence proof across every transient subsystem of [`Server`].
struct BoundaryProof {
    _shootdowns: EmptyWitness<ShootDowns>,
    reclaim: EmptyWitness<super::reclaim::Coordinator>,
    _moves: EmptyWitness<Moves>,
    _derives: EmptyWitness<super::derives::Derives>,
    sessions: EmptyWitness<SessionsInFlight>,
    kv_storage: EmptyWitness<KvStorageInFlight>,
    transfers: (
        EmptyWitness<TransfersInFlight>,
        EmptyWitness<ExposuresInFlight>,
    ),
    _connections: EmptyWitness<Connections>,
}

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

impl service::Message for Message {
    fn encode(&self) -> io::Result<Vec<u8>> {
        service::msgpack::encode(self)
    }

    fn decode(payload: &[u8]) -> io::Result<Self> {
        service::msgpack::decode_lenient(payload)
    }
}

/// Answer sent by the Storage Server's successor over the shared handover [`Connection`].
type SuccessionReply = HandoverReply<LedgerVersion>;

/// The main loop's state at the boundary, whose file descriptors are indexed into the frame's
/// [`FdTable`]: listener, lock, optional TCP listener, pidfds, client connections, and queue pairs.
#[derive(Serialize, Deserialize)]
pub(in crate::server) struct State {
    /// The versions in use, which the successor checks again: a connection may have agreed on
    /// one since [`Message::Versions`].
    protocol: Vec<u32>,
    runtime: Vec<u32>,
    format: u32,
    /// Stable 128-bit Storage Server lineage identity carried across live switchover.
    server_id: [u8; 16],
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
    /// Whole-struct buffer-pool sessions boundary (pool images, queue-pair fd slots, unified
    /// engine/host-region/quarantine records, and peer secrets).
    sessions: SessionsBoundary,
    /// Whole-struct Mooncake connector child process and quiescent state boundary.
    kv_storage: KvStorageBoundary,
    /// Whole-struct Transfer Server child process, sessions, calibration, and RDMA exposures.
    transfers: TransfersBoundary,
    /// Whole-struct Verus-verified reclaim coordinator boundary.
    reclaim: ReclaimBoundary,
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
    /// Whether this local engine head explicitly opted into same-PID `Event::LocalCopy` delegation.
    #[serde(default)]
    local_copy_enabled: bool,
    cancelled_tokens: BTreeSet<[u8; 16]>,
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

/// Pre-encoded [`Message`] frame queued on [`Outbox`] so the writer thread transmits the bytes
/// through [`Connection::send_owned`] without re-encoding or copying multi-megabyte snapshots.
struct PreEncoded(Cell<Vec<u8>>);

impl service::Message for PreEncoded {
    fn encode(&self) -> io::Result<Vec<u8>> {
        Ok(self.0.take())
    }

    fn decode(_payload: &[u8]) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "PreEncoded is write-only",
        ))
    }
}

/// Where the predecessor's main loop and its pools' thread send what the successor reads: a
/// thread of its own writes each frame in the order it was sent over a dedicated [`Connection`]
/// writer end, so neither waits for the socket. A message that cannot be encoded fails the outbox,
/// and no boundary is placed on it.
#[derive(Clone)]
pub(in crate::server) struct Outbox {
    frames: mpsc::Sender<(Vec<u8>, Vec<OwnedFd>)>,
    failed: Arc<AtomicBool>,
}

impl Outbox {
    /// The outbox of `connection`, whose writing thread ends once every outbox of it dropped or a
    /// write failed.
    fn start(mut connection: Connection) -> io::Result<(Self, JoinHandle<io::Result<()>>)> {
        let (frames, written) = mpsc::channel::<(Vec<u8>, Vec<OwnedFd>)>();
        let writer = std::thread::Builder::new()
            .name("storage-handover".into())
            .spawn(move || {
                for (payload, descriptors) in written {
                    connection.send_owned(&PreEncoded(Cell::new(payload)), descriptors)?;
                    connection.flush()?;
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
        match message.encode() {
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

/// A ledger snapshot already validated, restored, and tallied in the successor before the
/// boundary arrives.
struct PreparedLedger {
    version: LedgerVersion,
    store: PreparedStore,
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
    local_copy_enabled: bool,
    cancelled_tokens: BTreeSet<[u8; 16]>,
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
            high: _,
            low: _,
            held: _,
            challenge: _,
            local_copy_enabled,
            cancelled_tokens,
            // A boundary is taken only once no connection retires (`MustBeEmpty`).
            retiring: _,
        } = client;
        let parked = Self {
            pid,
            pidfd,
            role,
            version,
            child,
            local_copy_enabled,
            cancelled_tokens,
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
            local_copy_enabled: self.local_copy_enabled,
            cancelled_tokens: self.cancelled_tokens,
            retiring: false,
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
    /// Formally verified predecessor live-switchover protocol machine.
    core: SuccessionMachine,
    settings: ::storage::Settings,
    /// The format of the pools' images this switchover writes, as [`Message::Versions`] states
    /// it to the successor ([`Server::image_format`] when it began).
    format: u32,
    link: Connection,
    outbox: Outbox,
    writer: Option<JoinHandle<io::Result<()>>>,
    began: Instant,
    outcome: mpsc::Sender<Result<(), String>>,
}

impl Switching {
    fn elapsed_ns(&self) -> u64 {
        u64::try_from(self.began.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// The switchover link's descriptor, polled so the successor's replies wake the main loop
    /// immediately.
    pub(super) fn link_fd(&self) -> BorrowedFd<'_> {
        self.link.as_fd()
    }

    /// Whether the main loop pauses reading new non-child client requests so a follow-up ledger
    /// pre-copy round is guaranteed to converge without livelock while the buffer pools serve on.
    pub(super) fn pause_client_intake(&self) -> bool {
        self.core.pause_client_intake()
    }

    /// How long the main loop may wait while the switchover converges:
    /// - `Some(Duration::ZERO)` while storage descriptor batches remain to send;
    /// - `None` while awaiting the successor's initial `HandoverReply::Accepted` on `link_fd()`;
    /// - `Some(remaining_until_convergence)` otherwise so every real event (including the
    ///   buffer-pool thread's one-shot quiet wake) wakes `poll(2)` directly with zero spin.
    pub(super) fn wait(&self) -> Option<Duration> {
        self.core
            .wait_ns(self.elapsed_ns())
            .map(Duration::from_nanos)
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
            let link = Connection::new(channel)?;
            let (outbox, writer) = Outbox::start(link.writer()?)?;
            let settings = settings.unwrap_or_else(|| self.settings.clone());
            let (protocol, runtime) = self.versions_in_use();
            outbox.send(
                &Message::Versions {
                    protocol,
                    runtime,
                    format: self.image_format(),
                    settings: Box::new(settings.clone()),
                },
                Vec::new(),
            );
            let convergence_ns = u64::try_from(CONVERGENCE.as_nanos()).unwrap_or(u64::MAX);
            Ok(Switching {
                core: SuccessionMachine::new(MAX_DESCRIPTORS, convergence_ns),
                settings,
                format: self.image_format(),
                link,
                outbox,
                writer: Some(writer),
                began: Instant::now(),
                outcome: outcome.clone(),
            })
        })();
        match started {
            Ok(switching) => {
                self.traced(|_| serde_json::json!({ "kind": "handover_begun" }));
                tracing::info!(
                    image_format = switching.format,
                    "the storage server switches over to its successor"
                );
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
        match switching.link.recv_next::<SuccessionReply>() {
            Ok(HandoverReply::Serving { pid }) => {
                switching.core.take(SuccessionInput::ReplyServing { pid });
                while let Some(output) = switching.core.next() {
                    if let SuccessionOutput::Complete { pid } = output {
                        return Ok(Step::Serving(pid));
                    }
                }
                Ok(Step::Serving(pid))
            }
            Ok(HandoverReply::Refused { reason }) => {
                switching.core.take(SuccessionInput::ReplyRefused);
                while switching.core.next().is_some() {}
                Ok(Step::Refused(
                    format!("the successor refuses the boundary: {reason}"),
                    Some(taken),
                ))
            }
            Ok(reply) => {
                switching.core.take(SuccessionInput::UnexpectedReply);
                while switching.core.next().is_some() {}
                Err(io::Error::other(format!(
                    "the successor answered the boundary with {reply:?}"
                )))
            }
            Err(error) => {
                switching.core.take(SuccessionInput::LinkFailed);
                while switching.core.next().is_some() {}
                Err(io::Error::other(format!(
                    "the successor did not answer the boundary, and may serve its pools: {error}"
                )))
            }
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
            switching.core.take(SuccessionInput::LinkFailed);
            while switching.core.next().is_some() {}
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
        let reply = match switching.link.try_recv::<SuccessionReply>() {
            Ok(reply) => reply,
            Err(error) => {
                switching.core.take(SuccessionInput::LinkFailed);
                while switching.core.next().is_some() {}
                return Err(failed("the successor's link", error));
            }
        };
        let mut refusal_detail: Option<String> = None;
        let mut unexpected_detail: Option<String> = None;
        match reply {
            Some(HandoverReply::Refused { reason }) => {
                refusal_detail = Some(reason);
                switching.core.take(SuccessionInput::ReplyRefused);
            }
            Some(HandoverReply::Accepted) => {
                // The storages the pre-copy sends: every one but those whose allocation is under
                // way, which the boundary carries once it settled.
                let storages: Vec<StorageId> = self
                    .store
                    .storages()
                    .keys()
                    .filter(|storage| !self.transfers.in_flight.allocating.contains_key(storage))
                    .copied()
                    .collect();
                unexpected_detail = Some("Accepted".to_owned());
                switching
                    .core
                    .take(SuccessionInput::ReplyAccepted { storages });
            }
            Some(HandoverReply::Prepared(ready)) => {
                unexpected_detail = Some(format!("Prepared({ready:?})"));
                switching.core.take(SuccessionInput::ReplyPrepared {
                    version: CoreLedgerVersion::new(ready.0, ready.1, ready.2, ready.3),
                });
            }
            Some(reply @ HandoverReply::Serving { .. }) => {
                unexpected_detail = Some(format!("{reply:?}"));
                switching.core.take(SuccessionInput::UnexpectedReply);
            }
            None => {
                switching.core.take(SuccessionInput::Step {
                    elapsed_ns: switching.elapsed_ns(),
                });
            }
        }
        self.quarantine_live_shared_follows();
        self.drive_succession(switching, lock, refusal_detail, unexpected_detail)
    }

    /// Executes every output queued by `switching.core` until either a boundary leaves, the
    /// switchover aborts, or the machine waits for the next turn/reply.
    fn drive_succession(
        &mut self,
        switching: &mut Switching,
        lock: &SocketLock,
        refusal_detail: Option<String>,
        unexpected_detail: Option<String>,
    ) -> Result<Option<Taken>, String> {
        let failed = |what: &str, error: io::Error| format!("{what}: {error}");
        let mut proof: Option<BoundaryProof> = None;
        while let Some(output) = switching.core.next() {
            match output {
                SuccessionOutput::SendStorages(candidates) => {
                    let batch: Vec<StorageId> = candidates
                        .into_iter()
                        .filter(|storage| self.store.storages().contains_key(storage))
                        .collect();
                    let mut descriptors = Vec::with_capacity(batch.len());
                    for storage in &batch {
                        let backing = &self.store.storages()[storage];
                        match backing.descriptor.try_clone() {
                            Ok(fd) => descriptors.push(fd),
                            Err(error) => {
                                switching.core.take(SuccessionInput::LocalFailure);
                                while switching.core.next().is_some() {}
                                return Err(failed("duplicating a storage's descriptor", error));
                            }
                        }
                    }
                    switching
                        .outbox
                        .send(&Message::Storages(batch), descriptors);
                }
                SuccessionOutput::BeginPoolPrecopy => {
                    if let Err(error) = self
                        .sessions
                        .precopy(switching.outbox.clone(), switching.format)
                    {
                        switching.core.take(SuccessionInput::LocalFailure);
                        while switching.core.next().is_some() {}
                        return Err(failed("snapshotting the buffer pools", error));
                    }
                }
                SuccessionOutput::CheckConvergence => {
                    // Gracefully end receiver-side cross-host follow helpers and quarantine probes
                    // before placing the boundary so no helper thread crosses the boundary orphaned.
                    self.sessions.drain_remote_follows();
                    if let Some(quiescent) = self.prove_quiescent() {
                        proof = Some(quiescent);
                        let (l, n, p, g) = self.ledger_state_version();
                        let storages = self.store.storages().keys().copied().collect();
                        switching.core.take(SuccessionInput::Quiescent {
                            current: CoreLedgerVersion::new(l, n, p, g),
                            storages,
                            elapsed_ns: switching.elapsed_ns(),
                        });
                    }
                }
                SuccessionOutput::SendLedger { version } => {
                    let (ledger, names, storages, totals, _) = self.store.checkpoint_snapshot();
                    let snapshot = LedgerSnapshot {
                        version: version.to_tuple(),
                        ledger,
                        names,
                        storages,
                        totals,
                        places: self.sessions.places_snapshot(),
                        given: self.transfers.given_snapshot(),
                    };
                    switching
                        .outbox
                        .send(&Message::Ledger(Box::new(snapshot)), Vec::new());
                }
                SuccessionOutput::TryCheckpointBoundary { version } => {
                    let Some(quiescent) = proof.take() else {
                        return Ok(None);
                    };
                    let mut fds = FdTable::new();
                    let sessions_boundary = match self
                        .sessions
                        .checkpoint_boundary(&quiescent.sessions, &mut fds)
                    {
                        Ok(Some(boundary)) => boundary,
                        Ok(None) => return Ok(None),
                        Err(error) => {
                            switching.core.take(SuccessionInput::LocalFailure);
                            while switching.core.next().is_some() {}
                            return Err(failed("placing the buffer pools' boundary", error));
                        }
                    };
                    let stopped = Instant::now();
                    let (taken, boundary_bytes) = match self.send_boundary(
                        switching,
                        lock,
                        quiescent,
                        sessions_boundary,
                        fds,
                        version.to_tuple(),
                    ) {
                        Ok(sent) => sent,
                        Err(error) => {
                            // The pools' thread stopped for a boundary that did not leave.
                            self.sessions.resume_serving();
                            switching.core.take(SuccessionInput::LocalFailure);
                            while switching.core.next().is_some() {}
                            return Err(failed("sending the boundary", error));
                        }
                    };
                    switching.core.take(SuccessionInput::BoundarySent);
                    // How long the main loop stops for the boundary's encoding; the successor's
                    // restore follows.
                    let encoded_ms = stopped.elapsed().as_secs_f64() * 1e3;
                    self.traced(
                        |_| serde_json::json!({ "kind": "boundary", "encoded_ms": encoded_ms }),
                    );
                    tracing::info!(
                        encoded_ms,
                        boundary_bytes,
                        since_request_ms = switching.began.elapsed().as_secs_f64() * 1e3,
                        "the storage server's boundary left for its successor"
                    );
                    return Ok(Some(taken));
                }
                SuccessionOutput::Aborted(reason) => {
                    return Err(match reason {
                        AbortReason::SuccessorRefused => format!(
                            "the successor refuses: {}",
                            refusal_detail.as_deref().unwrap_or("refused")
                        ),
                        AbortReason::UnexpectedReply => format!(
                            "the successor answered {} out of turn",
                            unexpected_detail.as_deref().unwrap_or("unexpected reply")
                        ),
                        AbortReason::LedgerVersionMismatch { expected, found } => format!(
                            "the successor prepared ledger {:?} instead of {:?}",
                            found.to_tuple(),
                            expected.to_tuple()
                        ),
                        AbortReason::LedgerTimeout => format!(
                            "no boundary within {CONVERGENCE:?}: the successor did not finish \
                             preparing the ledger"
                        ),
                        AbortReason::ConvergenceTimeout => {
                            let blockers = self.in_flight_summary();
                            if blockers.is_empty() {
                                format!(
                                    "no boundary within {CONVERGENCE:?}: something of the server \
                                     stayed in flight"
                                )
                            } else {
                                format!(
                                    "no boundary within {CONVERGENCE:?}: something of the server \
                                     stayed in flight ({blockers})"
                                )
                            }
                        }
                        AbortReason::LinkFailed => "the switchover's link failed".to_owned(),
                        AbortReason::LocalError => "the switchover failed locally".to_owned(),
                    });
                }
                SuccessionOutput::Complete { .. }
                | SuccessionOutput::RefusedBoundary
                | SuccessionOutput::BoundaryFailed(_) => {}
            }
        }
        Ok(None)
    }

    /// The current version of the ledger, storage table, GPU totals, interned names, placed
    /// device-region runs, and Transfer Server allocations.
    fn ledger_state_version(&self) -> LedgerVersion {
        (
            self.store.ledger_version(),
            self.store.names.count(),
            self.sessions.places_version(),
            self.transfers.given_version(),
        )
    }

    /// Proves that every transient in-flight subsystem of [`Server`] is completely empty before
    /// placing a live switchover boundary.
    ///
    /// Destructures every field of [`Server`] exhaustively (no `..`) so adding any new subsystem
    /// forces an explicit compile-time classification into quiescence proof, boundary
    /// serialization, pre-copy, or deliberately process-local state.
    fn prove_quiescent(&self) -> Option<BoundaryProof> {
        let Self {
            connections,
            store: _,
            reclaim,
            shootdowns,
            settings: _,
            kv_storage,
            transfers,
            moves,
            derives,
            program: _,
            switching: _,
            sessions,
            readiness: _,
            trace: _,
            node: _,
            server_id: _,
            host_fd_closer: _,
            previous: _,
        } = self;
        Some(BoundaryProof {
            _shootdowns: shootdowns.prove_empty()?,
            reclaim: reclaim.prove_empty()?,
            _moves: moves.prove_empty()?,
            _derives: derives.prove_empty()?,
            sessions: sessions.prove_empty()?,
            kv_storage: kv_storage.prove_empty()?,
            transfers: transfers.prove_empty()?,
            _connections: connections.prove_empty()?,
        })
    }

    /// Read-only summary of every subsystem or buffer pool currently blocking switchover
    /// quiescence, formatted for diagnostics on [`AbortReason::ConvergenceTimeout`].
    fn in_flight_summary(&self) -> String {
        let mut blockers = Vec::new();
        if self.shootdowns.prove_empty().is_none() {
            blockers.push("shootdowns".to_owned());
        }
        if self.reclaim.prove_empty().is_none() {
            blockers.push("reclaim".to_owned());
        }
        if self.moves.prove_empty().is_none() {
            blockers.push("moves".to_owned());
        }
        if self.derives.prove_empty().is_none() {
            blockers.push("derives".to_owned());
        }
        if self.sessions.prove_empty().is_none() {
            blockers.push("sessions".to_owned());
        }
        if self.kv_storage.prove_empty().is_none() {
            blockers.push("kv_storage".to_owned());
        }
        if self.transfers.prove_empty().is_none() {
            blockers.push("transfers".to_owned());
        }
        if self.connections.prove_empty().is_none() {
            blockers.push("connections".to_owned());
        }
        for pool in self.sessions.busy_pools_summary() {
            blockers.push(format!("pool:{pool}"));
        }
        blockers.join(", ")
    }

    /// Encodes the main loop's state with `sessions` and sends it with its [`FdTable`]. The
    /// clients' connections are checkpointed into `fds` and kept in [`Taken`] so they can be
    /// restored should the successor refuse.
    fn send_boundary(
        &mut self,
        switching: &Switching,
        lock: &SocketLock,
        proof: BoundaryProof,
        sessions: SessionsBoundary,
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
            // descriptor waits to be taken from it (`prove_quiescent`).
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
                local_copy_enabled: client.local_copy_enabled,
                cancelled_tokens: client.cancelled_tokens.clone(),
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
            let kv_storage = self
                .kv_storage
                .checkpoint_boundary(&proof.kv_storage, |pidfd| pidfds.index(pidfd));
            let transfers = self
                .transfers
                .checkpoint_boundary(&proof.transfers, |pidfd| pidfds.index(pidfd));
            let reclaim = self.reclaim.checkpoint_boundary(&proof.reclaim);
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
                format: switching.format,
                server_id: self.server_id,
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
                next_part: self.store.next_part(),
                sessions,
                kv_storage,
                transfers,
                reclaim,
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
        self.sessions.resume_remote_follows();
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
        let mut link = Connection::new(channel)?;
        let mut restoring: Option<Restoring> = None;
        let mut image_format = FORMATS.newest();
        let mut stored: HashMap<StorageId, OwnedFd> = HashMap::new();
        let mut prepared: Option<PreparedLedger> = None;
        // The first restore or replay that failed: the boundary is refused then.
        let mut failure: Option<String> = None;
        loop {
            let (message, descriptors) = link.recv_next_with::<Message>()?;
            match message {
                Message::Versions {
                    protocol,
                    runtime,
                    format,
                    settings,
                } => {
                    if let Err(reason) = speaks(&protocol, &runtime, format) {
                        link.deliver(&SuccessionReply::Refused {
                            reason: reason.clone(),
                        })?;
                        return Err(io::Error::other(reason));
                    }
                    image_format = format;
                    restoring = Some(Restoring::start(&settings.server)?);
                    link.deliver(&SuccessionReply::Accepted)?;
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
                        link.deliver(&SuccessionReply::Refused {
                            reason: reason.clone(),
                        })?;
                        return Err(io::Error::other(reason));
                    }
                    // Return descriptors from any earlier pre-copy round so still-live storages
                    // remain available to the fresh snapshot.
                    if let Some(previous) = prepared.take() {
                        for (id, backing) in previous.store.into_storages() {
                            stored.insert(id, backing.descriptor);
                        }
                    }
                    match Self::prepare_ledger(*snapshot, &mut stored) {
                        Ok(ready) => {
                            let version = ready.version;
                            prepared = Some(ready);
                            link.deliver(&SuccessionReply::Prepared(version))?;
                        }
                        Err(error) => {
                            link.deliver(&SuccessionReply::Refused {
                                reason: error.to_string(),
                            })?;
                            return Err(error);
                        }
                    }
                }
                Message::Boundary(state) => {
                    // What the predecessor sent and let go of before the boundary closes here.
                    drop(stored);
                    // The socket and its record stay the predecessor's until it read that this
                    // process serves: a failure until then leaves them to the predecessor, which
                    // serves on.
                    let inheritance = Inheritance::new();
                    let taken = match (restoring.take(), prepared.take(), failure) {
                        (Some(restoring), Some(prepared), None) => Self::take_boundary(
                            *state,
                            descriptors,
                            prepared,
                            restoring,
                            node,
                            program,
                            &inheritance,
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
                            link.deliver(&SuccessionReply::Serving {
                                pid: std::process::id(),
                            })?;
                            inheritance.serve();
                            Ok(taken)
                        }
                        Err(error) => {
                            link.deliver(&SuccessionReply::Refused {
                                reason: error.to_string(),
                            })?;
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
        // The image is checked against the ledger's invariant and tallied inside `Store` before
        // the boundary arrives: a state that does not hold the invariant is refused.
        let store = Store::prepare_restore(
            snapshot.ledger,
            snapshot.names,
            storages,
            snapshot.totals.into_iter().collect(),
        )
        .ok_or_else(|| invalid("the boundary's ledger does not hold the ledger's invariant"))?;
        Ok(PreparedLedger {
            version: snapshot.version,
            store,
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
        inheritance: &Inheritance,
    ) -> io::Result<Succession> {
        let started = Instant::now();
        let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
        speaks(&state.protocol, &state.runtime, state.format).map_err(io::Error::other)?;
        // The build an update that started this process may roll back to reads the image format
        // the predecessor wrote and speaks the storage protocol versions its connections agreed on
        // (each in this build's windows, `speaks`); a predecessor with none states the oldest.
        // Buffer-pool runtime sessions are not held back (see `Previous`).
        let previous = Previous {
            format: state.format,
            protocol: state
                .protocol
                .iter()
                .copied()
                .max()
                .unwrap_or(VERSIONS.oldest()),
        };
        if prepared.version != state.ledger_version {
            return Err(invalid(
                "the boundary's ledger version does not match the prepared ledger",
            ));
        }
        let mut fds = FdTable::from_fds(descriptors);
        let listener = UnixListener::from(fds.take(state.listener_fd)?);
        listener.set_nonblocking(true)?;
        let lock = SocketLock::restore(state.lock, &mut fds, inheritance)?;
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
                    local_copy_enabled: client.local_copy_enabled,
                    cancelled_tokens: client.cancelled_tokens,
                    retiring: false,
                },
            );
        }
        let mut peers = HashMap::with_capacity(state.peers.len());
        for (id, pid, index) in state.peers {
            peers.insert(id, (pid, pidfd(index)?));
        }
        let PreparedLedger {
            version: _,
            store,
            highest,
            places,
            given,
        } = prepared;
        let store = Store::from_prepared(store, state.next_part);
        let backoff = Backoff::of(&state.settings.server);
        let kv_storage = KvStorage::restore(state.kv_storage, backoff, pidfd)?;
        let transfers = Transfers::restore(state.transfers, given, backoff, pidfd, &store)?;
        let shootdowns = ShootDowns::new(state.settings.server.shoot_down())?;
        let reclaim = super::reclaim::Coordinator::restore(state.reclaim)?;

        // The pools are served from here on: nothing above may refuse the boundary after the
        // successor's first ring operation.
        let sessions = Sessions::restore(
            state.sessions,
            &mut fds,
            places,
            restoring,
            &state.settings.server,
        )?;
        let mut server = Self {
            connections: Connections::from_parts(listener, tcp, clients, state.next_client, peers),
            store,
            reclaim,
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
            settings: state.settings.clone(),
            node,
            server_id: state.server_id,
            host_fd_closer: None,
            previous: None,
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
        server.hold_to(previous);
        // The trace goes on in a new file, whose first record is the state the server took over.
        server.trace = Trace::open(state.settings.server.server_trace.as_deref());
        server.traced(|_| serde_json::json!({ "kind": "taken_over" }));
        tracing::info!(
            clients = server.connections.clients.len(),
            tensors = server.store.ledger().list_tensors().count(),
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
