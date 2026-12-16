//! OS connection backend over [`hlse_core::connections::Connections`].
//!
//! The daemon owns TCP/Unix listening sockets and accepted connection file descriptors, and
//! carries out the outputs of the verified [`Connections`] machine, which holds every
//! connection's state: its unconsumed received bytes, its unwritten response bytes and their
//! committed offsets. Each effect on a connection flows from a permit only the machine makes: a
//! take from a backlog from a `AcceptPermit`, serving a socket from an `Accepted`, handing bytes to the
//! handler from a `Call`, starting a stream from a `Delivered` commit, writing bytes from a
//! `SocketWrite` (whose progress the writer reports by consuming it), closing from a `Close`, and an
//! exec's handover from a `Checkpoint`. A response the machine refuses therefore has no effect.
//! Protocol parsing (HTTP/1.1, OpenAI, SQL, Dynamo, OTLP, Prometheus) lives outside the daemon in
//! wasm packages (`packages/*`); the daemon never parses HTTP or runs package code.
//!
//! Across an in-place `exec` ([`ConnectionManager::checkpoint_in_place`]) every connection's reader and
//! writer stop first, between two system calls and with every byte they read or wrote reported
//! to the machine, so the handover states exactly what the next image goes on from: it reads
//! what the sockets received meanwhile and writes every unwritten byte once. An exec that does
//! not replace the image gives the machine back to this one ([`FrozenConnections`]).

pub mod command;
pub(crate) mod egress;
pub(crate) mod inbound;
pub(crate) mod listener;
pub(crate) mod ready;
pub(crate) mod shm;

use std::collections::BTreeMap;
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::BoxFuture;
use hlse_core::Machine as _;
use hlse_core::connections::{
    AcceptPermit, Call, Checkpoint, ConnId, ConnectionError, Connections, ConnectionsCheckpoint,
    Delivered, Input, Launch, ListenerId, Output, SocketWrite,
};
use serde::{Deserialize, Serialize};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio_util::either::Either;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use self::listener::Listener;

/// Listener slot registered in [`Connections`] for the daemon's client socket.
pub(crate) const CLIENT_LISTENER: ListenerId = 0;

/// Listener slot registered in [`Connections`] for the daemon's admin Unix socket.
pub(crate) const ADMIN_LISTENER: ListenerId = 1;

/// How long an exec waits for the handler calls in flight to settle before it abandons the rest,
/// whose bytes stay unread for the image that goes on.
const ACCEPT_GRACE: Duration = Duration::from_secs(2);

/// Bounded per-connection outbound queue depth derived from [`crate::engine::client::EVENT_WINDOW`]
/// so a stalled client socket applies async backpressure instead of growing memory unboundedly.
const OUTBOUND_QUEUE_CAPACITY: usize = crate::engine::client::EVENT_WINDOW as usize;

/// Log targets of the daemon's OS connection layer (`--log-level-connections`).
pub const LOG_TARGETS: &[&str] = &["daemon::connections"];

/// Synchronous callback supplied by a byte-stream consumer (for example a test harness) to react
/// to the bytes a handler call hands over: the connection, the call's engine generation, and the
/// connection's unread bytes.
pub(crate) type ByteConsumer =
    Arc<dyn Fn(ConnId, Launch, &[u8]) -> ByteDecision + Send + Sync + 'static>;

/// Asynchronous callback supplied by a byte-stream consumer (such as the daemon's engine
/// `HandleBytes` bridge) so socket readers await engine RPCs directly without `block_in_place`.
pub(crate) type AsyncByteConsumer = Arc<
    dyn Fn(ConnId, Launch, Vec<u8>) -> BoxFuture<'static, ByteDecision> + Send + Sync + 'static,
>;

/// What starts the response a [`ByteDecision::Stream`] decided, once the machine committed its
/// request bytes: it receives the commit's [`Delivered`] permit, so no response starts for a
/// commit the machine refused.
pub(crate) type StreamStart = Box<dyn FnOnce(Delivered) + Send + 'static>;

/// What handles the connections' bytes under one engine generation of the machine: the handler
/// calls of the generation each hand it the unread bytes of a connection
/// ([`ConnectionManager::set_consumer`]).
#[derive(Clone)]
pub(crate) enum Consumer {
    Sync(ByteConsumer),
    Async(AsyncByteConsumer),
}

/// What a byte consumer decides after inspecting unread bytes in a connection's buffer.
pub(crate) enum ByteDecision {
    /// Need more bytes before a complete frame/request is present.
    NeedMore,
    /// Need more bytes, and the frame cannot be complete (nor refused) before `total` unread
    /// bytes are buffered, as a request head's declared body length states: no call is made on
    /// the connection until they arrived, so a body that arrives in many reads is handed to a
    /// handler once rather than once a read.
    NeedBytes { total: usize },
    /// Consumed `consumed` bytes and produced `response` bytes to write back on the socket.
    Commit {
        consumed: usize,
        response: Vec<u8>,
        close_after: bool,
    },
    /// Consumed `consumed` bytes, wrote `initial` bytes (a response head), and left the
    /// connection open for the response `start` starts once the machine committed the bytes; it
    /// streams subsequent chunks ([`ConnectionManager::respond`]) and ends the response.
    Stream {
        consumed: usize,
        initial: Vec<u8>,
        start: StreamStart,
    },
    /// Protocol framing error: write optional bytes and close the connection.
    Close { response: Vec<u8> },
}

impl std::fmt::Debug for ByteDecision {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NeedMore => formatter.write_str("NeedMore"),
            Self::NeedBytes { total } => formatter
                .debug_struct("NeedBytes")
                .field("total", total)
                .finish(),
            Self::Commit {
                consumed,
                response,
                close_after,
            } => formatter
                .debug_struct("Commit")
                .field("consumed", consumed)
                .field("response", &response.len())
                .field("close_after", close_after)
                .finish(),
            Self::Stream {
                consumed, initial, ..
            } => formatter
                .debug_struct("Stream")
                .field("consumed", consumed)
                .field("initial", &initial.len())
                .finish(),
            Self::Close { response } => formatter
                .debug_struct("Close")
                .field("response", &response.len())
                .finish(),
        }
    }
}

/// One preserved connection crossing an in-place daemon `exec`: its socket's kind, listener,
/// [`service::FdTable`] slot indices for `(socket, rx_memfd, tx_memfd)`, and where its unconsumed
/// received bytes (`rx`) and unwritten response bytes (`tx`) lie in those two memfds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ConnectionRecord {
    pub(crate) id: ConnId,
    #[serde(default)]
    pub(crate) listener: ListenerId,
    /// The address a package dialed, for an outbound connection, whose bytes the next image
    /// keeps for the package's reads as this one did.
    #[serde(default)]
    pub(crate) dialed: Option<String>,
    pub(crate) unix: bool,
    pub(crate) socket_fd: usize,
    pub(crate) rx_fd: usize,
    pub(crate) tx_fd: usize,
    pub(crate) rx_read_pos: usize,
    pub(crate) rx_write_pos: usize,
    pub(crate) tx_read_pos: usize,
    pub(crate) tx_write_pos: usize,
}

/// Complete connection-layer snapshot crossing an in-place daemon checkpoint/restore boundary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ConnectionsSnapshot {
    pub(crate) machine: ConnectionsCheckpoint,
    pub(crate) connections: Vec<ConnectionRecord>,
    /// Next fresh [`ConnId`] to allocate after `exec`, preventing reuse of IDs already closed in
    /// `machine` when zero live connections cross `exec`.
    #[serde(default)]
    pub(crate) next_id: u64,
}

/// A connection's socket, TCP or Unix, shared by its reader and writer.
///
/// Each half holds the socket behind `Arc` rather than `into_split()` (`OwnedWriteHalf`), because
/// Tokio's `OwnedWriteHalf::drop` calls `shutdown(SHUT_WR)` on the kernel socket, which would
/// close the client's connection when an exec stops the writer.
#[derive(Clone)]
enum Socket {
    Tcp(Arc<TcpStream>),
    Unix(Arc<UnixStream>),
}

impl Socket {
    fn of(stream: Either<TcpStream, UnixStream>) -> Self {
        match stream {
            Either::Left(tcp) => Self::Tcp(Arc::new(tcp)),
            Either::Right(unix) => Self::Unix(Arc::new(unix)),
        }
    }

    async fn readable(&self) -> io::Result<()> {
        match self {
            Self::Tcp(tcp) => tcp.readable().await,
            Self::Unix(unix) => unix.readable().await,
        }
    }

    async fn writable(&self) -> io::Result<()> {
        match self {
            Self::Tcp(tcp) => tcp.writable().await,
            Self::Unix(unix) => unix.writable().await,
        }
    }

    fn try_read(&self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(tcp) => tcp.try_read(buf),
            Self::Unix(unix) => unix.try_read(buf),
        }
    }

    fn try_write(&self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(tcp) => tcp.try_write(bytes),
            Self::Unix(unix) => unix.try_write(bytes),
        }
    }

    fn as_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Tcp(tcp) => tcp.as_fd(),
            Self::Unix(unix) => unix.as_fd(),
        }
    }
}

/// Per-connection OS state paired with its entry in [`Connections`].
struct LiveConnection {
    /// The listener that accepted it; [`CLIENT_LISTENER`] for a dialed connection, which
    /// `dialed` names.
    listener: ListenerId,
    /// The peer's address, for a connection a package owns: one it dialed, or one a package's
    /// listener accepted ([`inbound`]). Its received bytes are read by the package
    /// ([`ConnectionManager::receive`]), never handed to a handler.
    dialed: Option<String>,
    /// The peer of a dialed connection closed its side: the connection stays open until the
    /// package read every byte received before the close.
    eof: bool,
    unix: bool,
    /// A duplicate of the socket's descriptor: what the handover passes on, and what this
    /// image's reader and writer start again from when an exec does not happen.
    fd: OwnedFd,
    /// The writer's bounded queue: each [`SocketWrite`] the machine handed, in order.
    outbound: mpsc::Sender<Outbound>,
    /// Cancelled when [`Connections`] emits `Output::Close`, instructing the writer to flush
    /// queued writes and shut down `SHUT_WR` and cancelling any in-flight `drive_accept` call.
    closed: CancellationToken,
    /// Stops the connection's reader and writer between two system calls for a handover.
    halt: CancellationToken,
    /// The task that runs the reader and, once it ends, waits for the writer.
    io: Option<JoinHandle<Vec<SocketWrite>>>,
    /// The daemon's shutdown, which ends the reader without closing the connection.
    shutdown: CancellationToken,
    /// Engine generation currently being driven by a `drive_accept` task for this connection,
    /// preventing duplicate task spawns while keeping `serve_socket` decoupled from async handler
    /// calls and allowing `restart_engine` to drive the new generation immediately.
    driving: Option<Launch>,
    /// The unread bytes the last handler call said its frame needs at least
    /// ([`ByteDecision::NeedBytes`]); 0 when any new byte may complete it.
    awaited: usize,
    /// The frame the connection's byte consumer was handed and answered `NeedMore` for: the
    /// machine hands each call only the segment past what the handler peeked
    /// ([`hlse_core::connections::Call::peek_off`]), so the call's frame is the first
    /// `peek_off` of these bytes followed by the segment. A request that arrives in many small
    /// reads is copied out of the machine once in all rather than once a read.
    peeked: Vec<u8>,
    /// Writes emitted by [`ManagerState::step`] while this connection's writer is halted for a
    /// handover (before `DaemonExecStart` snapshots the machine): replayed in FIFO order after
    /// `unwritten` if the handover rolls back before `DaemonExecStart` so no `SocketWrite` is lost.
    halted_writes: Vec<SocketWrite>,
    /// Whether the peer of a dialed connection sent bytes or closed its side since it was
    /// dialed: what ends a response delivered there. Its close with the entry ends a response
    /// on any connection ([`ConnectionManager::abandoned`]).
    heard: watch::Sender<bool>,
}

enum Outbound {
    Write(SocketWrite),
    Flush(tokio::sync::oneshot::Sender<()>),
}

/// Daemon-side connection manager backing [`Connections`] with OS sockets.
pub(crate) struct ConnectionManager {
    state: Mutex<ManagerState>,
    max_buffer_bytes: AtomicUsize,
    /// SocketWrite-locked by [`ConnectionManager::stop_accepting`] during daemon `exec` while every
    /// `drive_accept` cycle holds a read lock (`try_read_owned`), ensuring no handler call runs
    /// across the handover and every accepted compute request registers before stream pause.
    accept_gate: Arc<tokio::sync::RwLock<()>>,
    /// Protocol-owned wire framing and templates exported by registered `Handler::declare()`
    /// packages (defaults to [`hlse::handler::HostResponses::default`] until a serving engine
    /// reports its compiled declarations).
    host_responses: arc_swap::ArcSwap<hlse::handler::HostResponses>,
}

/// A take of one connection from a listener's backlog that the machine granted (its [`AcceptPermit`]):
/// the accept loop takes a connection only while it holds one, and settles it with the
/// connection's registration ([`ConnectionManager::register`]) or, dropped unused, with the
/// grant's `untaken`.
pub(crate) struct Take {
    manager: Arc<ConnectionManager>,
    grant: Option<AcceptPermit>,
}

impl Drop for Take {
    fn drop(&mut self) {
        if let Some(grant) = self.grant.take() {
            self.manager.step_intake(grant.untaken());
        }
    }
}

/// The intake and accept-driving of a [`ConnectionManager`] stopped for a daemon `exec` or
/// leader switchover ([`ConnectionManager::stop_accepting`]); dropped without [`Self::disarm`],
/// as when the transition does not happen, it resumes listener intake and wakes buffered
/// connections.
pub(crate) struct AcceptStop {
    manager: Arc<ConnectionManager>,
    accept_write: Option<tokio::sync::OwnedRwLockWriteGuard<()>>,
    disarmed: bool,
}

impl AcceptStop {
    /// Consumes this guard without resuming listener intake or driving buffered connections (used
    /// when a planned leader switchover succeeded or entered an ambiguous/shutting-down state).
    pub(crate) fn disarm(mut self) {
        self.disarmed = true;
        drop(self.accept_write.take());
    }
}

impl Drop for AcceptStop {
    fn drop(&mut self) {
        if self.disarmed {
            drop(self.accept_write.take());
            return;
        }
        {
            let mut state = service::lock(&self.manager.state);
            if state.abandon.is_cancelled() {
                state.abandon = CancellationToken::new();
            }
        }
        drop(self.accept_write.take());
        self.manager.step_intake(Input::ResumeIntake);
        self.manager.drive_pending();
    }
}

/// The connections held for an exec's handover ([`ConnectionManager::checkpoint_in_place`]): every
/// connection's reader and writer stopped, and the machine's [`Checkpoint`]. A successful exec
/// replaces the process and drops nothing; dropping it means the exec did not happen, and gives
/// the machine and the connections back to this image: the handover's `failed` report, readers
/// and writers started again, and every unwritten byte handed to them again.
pub(crate) struct FrozenConnections {
    manager: Arc<ConnectionManager>,
    handover: Option<Checkpoint>,
    /// The writes the stopped writers had not written, per connection, while the machine holds no
    /// handover: given back to the restarted writers in order.
    unwritten: BTreeMap<ConnId, Vec<SocketWrite>>,
}

impl Drop for FrozenConnections {
    fn drop(&mut self) {
        self.manager
            .give_back(self.handover.take(), std::mem::take(&mut self.unwritten));
    }
}

struct ManagerState {
    machine: Connections,
    /// The intake as the machine states it after its last step, `(open, outstanding)`
    /// (`Connections::intake_open`, and `Connections::taking` plus `Connections::dialing`): what
    /// wakes the accept loops when an exec stops or resumes the intake, and an exec's stop once
    /// every granted take and dial settled. Only [`Self::step`] sends it, under this state's
    /// lock, so its last value is always the machine's ([`ConnectionManager::intake`]).
    intake: watch::Sender<(bool, u64)>,
    /// The engine generation the machine states alive after its last step, `None` while it states
    /// no engine alive: what a response formatted by an engine waits on before it is written under
    /// it. Only [`Self::step`] sends it, under this state's lock, so concurrent engine restarts
    /// can never publish a stale generation after a newer one.
    engine: watch::Sender<Option<Launch>>,
    live: BTreeMap<ConnId, LiveConnection>,
    next_id: u64,
    /// Cancelled once an exec's grace for the handler calls in flight ran out: each call still
    /// waiting is abandoned, its bytes left unread.
    abandon: CancellationToken,
    /// What handles the bytes under the machine's live generation, `None` until one is set
    /// ([`ConnectionManager::set_consumer`]): read with each call's `AcceptStart` under this
    /// state's lock, so a call is handled by the consumer of its own generation.
    consumer: Option<Consumer>,
}

impl ManagerState {
    /// Takes `input` and carries out the writes and closes it gives under the same lock, so they
    /// reach each connection's writer in the machine's order, and publishes the intake the
    /// machine then states; returns the other outputs: the permits the caller acts on and the
    /// records.
    fn step(&mut self, input: Input) -> Vec<Output> {
        self.machine.take(input);
        let mut kept = Vec::new();
        let mut overflowed = Vec::new();
        self.drain_machine_outputs(&mut kept, &mut overflowed);
        while !overflowed.is_empty() {
            for fail in std::mem::take(&mut overflowed) {
                self.machine.take(fail);
                self.drain_machine_outputs(&mut kept, &mut overflowed);
            }
        }

        // Published under the lock the step holds, so the values follow the machine's steps in
        // their order. A value read after one step and sent after the lock was released could
        // arrive after the value of a later step and stay the last one: an exec's stop would
        // then wait for takes that settled, or `serving_generation` would observe a stale engine
        // generation, with no further step to correct it.
        let intake = intake_of(&self.machine);
        self.intake.send_if_modified(|published| {
            let changed = *published != intake;
            *published = intake;
            changed
        });
        let engine = self.engine();
        self.engine.send_if_modified(|published| {
            let changed = *published != engine;
            *published = engine;
            changed
        });
        kept
    }

    fn drain_machine_outputs(&mut self, kept: &mut Vec<Output>, overflowed: &mut Vec<Input>) {
        while let Some(output) = self.machine.next() {
            match output {
                Output::Write(write) => {
                    // A write for a connection whose writer is halted for a handover (before
                    // `DaemonExecStart` snapshots the machine) is retained under `state` so a
                    // rollback before `DaemonExecStart` replays it in order without loss.
                    if let Some(conn) = self.live.get_mut(&write.connection()) {
                        if conn.halt.is_cancelled() {
                            conn.halted_writes.push(write);
                        } else {
                            match conn.outbound.try_send(Outbound::Write(write)) {
                                Ok(()) => {}
                                Err(mpsc::error::TrySendError::Full(Outbound::Write(write))) => {
                                    warn!(
                                        conn = write.connection(),
                                        capacity = OUTBOUND_QUEUE_CAPACITY,
                                        "outbound write queue full; closing slow connection"
                                    );
                                    overflowed.push(write.failed());
                                }
                                Err(mpsc::error::TrySendError::Closed(Outbound::Write(unsent))) => {
                                    if conn.halt.is_cancelled() {
                                        conn.halted_writes.push(unsent);
                                    } else {
                                        overflowed.push(unsent.failed());
                                    }
                                }
                                Err(
                                    mpsc::error::TrySendError::Full(Outbound::Flush(_))
                                    | mpsc::error::TrySendError::Closed(Outbound::Flush(_)),
                                ) => unreachable!("only Outbound::Write is sent here"),
                            }
                        }
                    }
                }
                Output::Close(close) => {
                    if let Some(conn) = self.live.remove(&close.connection()) {
                        conn.closed.cancel();
                    }
                }
                Output::Fault(fault) => {
                    debug!(%fault, "the connections machine refused an input");
                    kept.push(Output::Fault(fault));
                }
                other => kept.push(other),
            }
        }
    }

    /// The engine generation the machine states alive.
    fn engine(&self) -> Option<Launch> {
        self.machine
            .engine_alive()
            .then(|| self.machine.engine_gen())
    }

    /// Ends the machine's live engine generation (`LoseEngine`), refusing from then on every
    /// handler call in flight under it and every response formatted under it, and starts the next
    /// (`RestartEngine`). Every connection keeps its unread bytes, which the next generation's
    /// calls are handed.
    fn restart_engine(&mut self) {
        if self.machine.engine_alive() {
            let _ = self.step(Input::LoseEngine);
        }
        let _ = self.step(Input::RestartEngine);
        // What a call of the generation that ended said its frames await is that engine's: the
        // next generation's calls see every unread byte.
        for conn in self.live.values_mut() {
            conn.awaited = 0;
            conn.driving = None;
            // The next generation's handler peeked nothing: its first call hands the whole frame.
            conn.peeked = Vec::new();
        }
    }
}

/// The intake as an exec waits on it: whether the machine grants takes and dials, and how many
/// takes and dials it granted that are not settled yet (C4: the handover starts at none).
fn intake_of(machine: &Connections) -> (bool, u64) {
    (
        machine.intake_open(),
        machine.taking().saturating_add(machine.dialing()),
    )
}

/// The refusal among `outputs`, if the machine refused the input that gave them.
fn refusal(outputs: &[Output]) -> Option<&ConnectionError> {
    outputs.iter().find_map(|output| match output {
        Output::Fault(fault) => Some(fault),
        _ => None,
    })
}

impl ConnectionManager {
    /// Creates a new connection manager with an empty [`Connections`] state machine, whose
    /// connections keep their bytes unread until a consumer is set ([`Self::set_consumer`]).
    pub(crate) fn new(max_buffer_bytes: usize) -> Arc<Self> {
        let machine = Connections::new([CLIENT_LISTENER, ADMIN_LISTENER]);
        let engine = machine.engine_alive().then(|| machine.engine_gen());
        let intake = intake_of(&machine);
        Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine,
                intake: watch::Sender::new(intake),
                engine: watch::Sender::new(engine),
                live: BTreeMap::new(),
                next_id: 1,
                abandon: CancellationToken::new(),
                consumer: None,
            }),
            max_buffer_bytes: AtomicUsize::new(max_buffer_bytes),
            accept_gate: Arc::new(tokio::sync::RwLock::new(())),
            host_responses: arc_swap::ArcSwap::from_pointee(hlse::handler::HostResponses::default()),
        })
    }

    /// Restores a connection manager across `exec` from `snap` and `fds`: reads each connection's
    /// buffered bytes back from its memfds into the machine it restores (so the checkpoint carries
    /// none of them), starts each connection's reader and writer under `shutdown`, and reports the
    /// adoption (`DaemonExecFinish`), whose writes hand every unwritten byte to the writers once.
    /// The connections keep their bytes unread until a consumer is set ([`Self::set_consumer`]).
    pub(crate) fn restore(
        mut snap: ConnectionsSnapshot,
        fds: &mut service::FdTable,
        shutdown: CancellationToken,
    ) -> anyhow::Result<Arc<Self>> {
        let max_live_id = snap.connections.iter().map(|c| c.id).max().unwrap_or(0);
        let max_machine_id = snap
            .machine
            .connections
            .keys()
            .copied()
            .chain(snap.machine.closed.iter().map(|&(_, hi)| hi))
            .max()
            .unwrap_or(0);
        let next_id = snap
            .next_id
            .max(max_live_id.saturating_add(1))
            .max(max_machine_id.saturating_add(1))
            .max(1);

        let mut sockets = Vec::with_capacity(snap.connections.len());
        for record in snap.connections {
            let socket_fd = fds.take(record.socket_fd)?;
            let rx_fd = fds.take(record.rx_fd)?;
            let tx_fd = fds.take(record.tx_fd)?;
            if let Some(entry) = snap.machine.connections.get_mut(&record.id) {
                entry.rx_buf = shm::take(rx_fd, record.rx_read_pos, record.rx_write_pos)?;
                entry.tx_buf = shm::take(tx_fd, record.tx_read_pos, record.tx_write_pos)?;
            }
            sockets.push((record, socket_fd));
        }

        let (machine, adopted) = Connections::restore(snap.machine)
            .map_err(|fault| anyhow::anyhow!("the connections machine refused restore: {fault}"))?;
        let intake = intake_of(&machine);
        let engine = machine.engine_alive().then(|| machine.engine_gen());
        let default_limit =
            proto::config::REQUEST_BODY_BYTES.saturating_add(proto::config::REQUEST_HEAD_BYTES);
        let manager = Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine,
                intake: watch::Sender::new(intake),
                engine: watch::Sender::new(engine),
                live: BTreeMap::new(),
                next_id,
                abandon: CancellationToken::new(),
                consumer: None,
            }),
            max_buffer_bytes: AtomicUsize::new(default_limit),
            accept_gate: Arc::new(tokio::sync::RwLock::new(())),
            host_responses: arc_swap::ArcSwap::from_pointee(hlse::handler::HostResponses::default()),
        });

        {
            let mut state = service::lock(&manager.state);
            for (record, socket_fd) in sockets {
                let stream = stream_from_fd(socket_fd.try_clone()?, record.unix)?;
                manager.attach(
                    &mut state,
                    record.id,
                    record.listener,
                    record.dialed,
                    record.unix,
                    socket_fd,
                    stream,
                    shutdown.clone(),
                );
            }
            let finished = state.step(adopted.finished());
            if let Some(fault) = refusal(&finished) {
                anyhow::bail!("the restored connections refused their adoption: {fault}");
            }
        }
        Ok(manager)
    }

    /// Updates the maximum unread receive buffer size enforced per connection.
    pub(crate) fn set_max_buffer_bytes(&self, max_buffer_bytes: usize) {
        self.max_buffer_bytes
            .store(max_buffer_bytes, Ordering::Relaxed);
    }

    /// Current protocol-owned host-response wire templates.
    pub(crate) fn host_responses(&self) -> Arc<hlse::handler::HostResponses> {
        self.host_responses.load_full()
    }

    /// Updates protocol-owned host-response wire templates reported by a serving engine's
    /// registered `Handler::declare()` packages.
    pub(crate) fn set_host_responses(&self, responses: Arc<hlse::handler::HostResponses>) {
        let current = self.host_responses.load();
        if !Arc::ptr_eq(&current, &responses) && **current != *responses {
            self.host_responses.store(responses);
        }
    }

    /// Sets `consumer` to handle every connection's bytes from the machine's next engine
    /// generation on ([`Self::restart_engine`]). A call the previous consumer has in flight is
    /// refused whatever it decides, its bytes left unread for a call of `consumer`, so no request
    /// is answered by a consumer that no longer handles the connections.
    pub(crate) fn set_consumer(self: &Arc<Self>, consumer: Consumer) {
        {
            let mut state = service::lock(&self.state);
            state.consumer = Some(consumer);
            state.restart_engine();
        }
        self.drive_pending();
    }

    /// Starts the machine's next engine generation, handled by the same consumer, once the engine
    /// processes the consumer hands the connections' bytes to changed (the connections survive
    /// engine loss, `hlse_core::connections`): every handler call in
    /// flight and every response formatted under the generation that ends are refused, their
    /// request bytes left unread, and every connection's unread bytes are handed to the next
    /// generation's calls. Sockets stay open and no byte is dropped.
    pub(crate) fn restart_engine(self: &Arc<Self>) {
        service::lock(&self.state).restart_engine();
        self.drive_pending();
    }

    /// Returns which listener accepted `id`, if `id` is currently live and was accepted.
    pub(crate) fn listener_of(&self, id: ConnId) -> Option<ListenerId> {
        service::lock(&self.state)
            .live
            .get(&id)
            .filter(|c| c.dialed.is_none())
            .map(|c| c.listener)
    }

    /// Runs the accept loop on `listener`, registering accepted sockets under `listener_id`, until
    /// `accepting` is cancelled. The loop drives the machine's intake (no connection is taken
    /// outside the exec's handover, `hlse_core::connections`): it takes a connection
    /// from the listener's backlog only under a take the machine granted (a [`AcceptPermit`]), and
    /// while an exec stops the intake it takes none, so a client that connects meanwhile waits in
    /// the backlog for the next image, which inherits the listener and accepts it.
    pub(crate) async fn serve_on(
        self: Arc<Self>,
        listener_id: ListenerId,
        listener: Listener,
        accepting: CancellationToken,
    ) -> io::Result<()> {
        let mut intake = self.intake();
        let mut exhaust_backoff = Duration::from_millis(10);
        loop {
            let Some(take) = self.take(listener_id) else {
                tokio::select! {
                    () = accepting.cancelled() => return Ok(()),
                    opened = intake.wait_for(|(open, _)| *open) => if opened.is_err() {
                        return Ok(());
                    },
                }
                continue;
            };
            // `accept` is cancellation-safe: a stop that ends the wait leaves the connection it
            // would have taken in the backlog, and the take, dropped, is settled as unused.
            let stream = tokio::select! {
                () = accepting.cancelled() => return Ok(()),
                _ = intake.wait_for(|(open, _)| !*open) => continue,
                accepted = listener.accept() => accepted,
            };
            match stream {
                Ok(stream) => {
                    exhaust_backoff = Duration::from_millis(10);
                    if let Err(error) = self.register(take, stream, accepting.clone()) {
                        warn!(listener = listener_id, %error, "registering accepted connection failed");
                    }
                }
                Err(error) => {
                    drop(take);
                    match error.kind() {
                        // Peer aborted before accept completed or syscall was interrupted: retry immediately.
                        io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::Interrupted
                        | io::ErrorKind::WouldBlock => continue,
                        _ if matches!(
                            error.raw_os_error(),
                            Some(libc::EMFILE | libc::ENFILE | libc::ENOMEM | libc::ENOBUFS)
                        ) =>
                        {
                            warn!(
                                listener = listener_id,
                                %error,
                                backoff_ms = exhaust_backoff.as_millis() as u64,
                                "accepting on listener hit fd/memory exhaustion; backing off"
                            );
                            tokio::select! {
                                () = accepting.cancelled() => return Ok(()),
                                () = tokio::time::sleep(exhaust_backoff) => {}
                            }
                            exhaust_backoff = exhaust_backoff
                                .saturating_mul(2)
                                .min(Duration::from_secs(1));
                        }
                        _ => {
                            warn!(listener = listener_id, %error, "accepting on listener failed fatally");
                            return Err(error);
                        }
                    }
                }
            }
        }
    }

    /// A take of one connection from `listener`'s backlog, when the machine grants it (its
    /// [`AcceptPermit`]); `None` while an exec stops the intake.
    pub(crate) fn take(self: &Arc<Self>, listener: ListenerId) -> Option<Take> {
        let outputs = service::lock(&self.state).step(Input::Take { listener });
        let grant = outputs.into_iter().find_map(|output| match output {
            Output::Grant(grant) => Some(grant),
            _ => None,
        })?;
        Some(Take {
            manager: Arc::clone(self),
            grant: Some(grant),
        })
    }

    /// Steps the machine's intake with `input`, which publishes the intake it then states.
    fn step_intake(&self, input: Input) {
        let _ = service::lock(&self.state).step(input);
    }

    /// The intake as the machine states it after each of its steps, `(open, outstanding)`: what
    /// the accept loops and an exec's stop of the intake wait on. Takes the state's lock, so the
    /// caller must not hold it.
    fn intake(&self) -> watch::Receiver<(bool, u64)> {
        service::lock(&self.state).intake.subscribe()
    }

    /// Registers one already-connected TCP or Unix stream under `listener_id` in [`Connections`]
    /// and spawns its reader/writer tasks, under a take the machine grants it first; refused
    /// while an exec stops the intake.
    #[cfg(test)]
    pub(crate) fn accept_stream_on(
        self: &Arc<Self>,
        listener_id: ListenerId,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
        let take = self.take(listener_id).ok_or_else(|| {
            io::Error::other("the listeners' intake is stopped for a daemon exec")
        })?;
        self.register(take, stream, shutdown)
    }

    /// Registers `stream`, the connection taken under `take`, in [`Connections`] and serves its
    /// socket once the machine accepted it ([`Output::Accepted`]): its `Accept` settles the take.
    pub(crate) fn register(
        self: &Arc<Self>,
        take: Take,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
        self.register_owned(take, stream, None, shutdown)
    }

    /// [`Self::register`] for a connection whose bytes `package`, the peer's address when a
    /// package's listener took it, states the package reads; `None` hands them to the handlers.
    fn register_owned(
        self: &Arc<Self>,
        mut take: Take,
        stream: Either<TcpStream, UnixStream>,
        package: Option<String>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
        let Some(grant) = take.grant.take() else {
            return Err(io::Error::other("the take was settled already"));
        };
        let listener_id = grant.listener();
        let (unix, fd) = match &stream {
            Either::Left(tcp) => (false, tcp.as_fd().try_clone_to_owned()?),
            Either::Right(uds) => (true, uds.as_fd().try_clone_to_owned()?),
        };
        let mut state = service::lock(&self.state);
        let id: ConnId = state.next_id;
        state.next_id = state.next_id.saturating_add(1);
        let outputs = state.step(grant.accepted(id));
        let accepted = outputs.iter().any(
            |output| matches!(output, Output::Accepted(accepted) if accepted.connection() == id),
        );
        if !accepted {
            // The machine did not accept it: the stream drops, closing the connection.
            let fault = refusal(&outputs)
                .map(ToString::to_string)
                .unwrap_or_default();
            return Err(io::Error::other(format!(
                "the connections machine refused connection {id}: {fault}"
            )));
        }
        self.attach(
            &mut state,
            id,
            listener_id,
            package,
            unix,
            fd,
            stream,
            shutdown,
        );
        Ok(id)
    }

    /// Returns whether connection `id` is still live.
    pub(crate) fn is_live(&self, id: ConnId) -> bool {
        service::lock(&self.state).live.contains_key(&id)
    }

    /// Waits until connection `id` can be written no more: its peer closed it, the daemon closed
    /// it, or a handover stopped its writer. At once when `id` is not live.
    pub(crate) async fn closed(&self, id: ConnId) {
        let outbound = service::lock(&self.state)
            .live
            .get(&id)
            .map(|conn| conn.outbound.clone());
        // The writer holds the queue's receiver for as long as it writes the connection.
        if let Some(outbound) = outbound {
            outbound.closed().await;
        }
    }

    /// Snapshots the currently unread bytes buffered on `id` (used when retrying `HandleBytes`
    /// after a mid-call engine switch without cloning the input on the happy path).
    pub(crate) fn unread_bytes(&self, id: ConnId) -> Vec<u8> {
        service::lock(&self.state).machine.unread(id).to_vec()
    }

    /// Appends response `bytes` an engine formatted under `generation` to `id`'s send buffer:
    /// the machine refuses them, and nothing is written, when the generation is no longer the
    /// live engine's (the bytes are then formatted again under the current one) or `id` closed.
    pub(crate) fn respond(
        &self,
        id: ConnId,
        generation: Launch,
        bytes: Vec<u8>,
    ) -> Result<(), ConnectionError> {
        let mut state = service::lock(&self.state);
        let outputs = state.step(Input::Respond {
            connection: id,
            generation,
            bytes,
        });
        match refusal(&outputs) {
            Some(fault) => Err(fault.clone()),
            None => Ok(()),
        }
    }

    /// Appends response bytes the daemon itself produced (an error response of its own) to
    /// `id`'s send buffer under the live engine's generation; whether they were queued (not when
    /// no engine is alive or `id` closed).
    pub(crate) fn respond_current(&self, id: ConnId, bytes: Vec<u8>) -> bool {
        let mut state = service::lock(&self.state);
        let Some(generation) = state.engine() else {
            return false;
        };
        let outputs = state.step(Input::Respond {
            connection: id,
            generation,
            bytes,
        });
        refusal(&outputs).is_none()
    }

    /// The generation of the engine the machine states alive, once it states one: what an
    /// engine's formatted response is written under ([`Self::respond`]). While no engine process
    /// serves, the live generation's consumer answers by itself; a response formatted then is
    /// refused once the engines' generation starts ([`Self::restart_engine`]), and is formatted
    /// again under it.
    pub(crate) async fn serving_generation(&self) -> Launch {
        let mut engine = service::lock(&self.state).engine.subscribe();
        loop {
            if let Some(generation) = *engine.borrow_and_update() {
                return generation;
            }
            if engine.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }

    /// Suspends asynchronously until connection `id`'s bounded outbound write queue has capacity
    /// for another frame, returning `false` if the connection is closed.
    pub(crate) async fn wait_writable(&self, id: ConnId) -> bool {
        let outbound = service::lock(&self.state)
            .live
            .get(&id)
            .map(|conn| conn.outbound.clone());
        let Some(outbound) = outbound else {
            return false;
        };
        outbound.reserve().await.is_ok()
    }

    /// Closes connection `id` through [`Connections`] and shuts down its write half after any
    /// already-queued writes flush.
    pub(crate) fn close_connection(&self, id: ConnId) {
        self.on_close(id);
    }

    /// Waits for already-queued outbound bytes on every live socket to flush before `exec` or
    /// shutdown.
    pub(crate) async fn flush_outbound(&self) {
        let senders: Vec<mpsc::Sender<Outbound>> = {
            let state = service::lock(&self.state);
            state
                .live
                .values()
                .map(|conn| conn.outbound.clone())
                .collect()
        };
        let waiters = senders.into_iter().map(|outbound| async move {
            let (tx, rx) = tokio::sync::oneshot::channel();
            if outbound.send(Outbound::Flush(tx)).await.is_ok() {
                let _ = rx.await;
            }
        });
        let _ = tokio::time::timeout(
            Duration::from_millis(50),
            futures::future::join_all(waiters),
        )
        .await;
    }

    /// Stops the listeners' intake and `drive_accept` cycles for an in-place daemon `exec`, waiting
    /// until every granted take settles and every in-flight handler call finishes (abandoning any
    /// still running past [`ACCEPT_GRACE`], leaving their bytes unread). Dropping the returned
    /// [`AcceptStop`] resumes both if the exec does not replace the process.
    pub(crate) async fn stop_accepting(self: &Arc<Self>) -> AcceptStop {
        let mut intake = self.intake();
        self.step_intake(Input::StopIntake);
        let mut stop = AcceptStop {
            manager: Arc::clone(self),
            accept_write: None,
            disarmed: false,
        };
        let _ = intake.wait_for(|(_, outstanding)| *outstanding == 0).await;
        let write_fut = Arc::clone(&self.accept_gate).write_owned();
        tokio::pin!(write_fut);
        let guard = match tokio::time::timeout(ACCEPT_GRACE, &mut write_fut).await {
            Ok(guard) => guard,
            Err(_) => {
                service::lock(&self.state).abandon.cancel();
                write_fut.await
            }
        };
        stop.accept_write = Some(guard);
        stop
    }

    /// Checkpoints every live connection for an in-place daemon `exec`: stops each connection's
    /// reader and writer between two system calls (each having reported every byte it read or
    /// wrote to the machine), transitions the machine (`DaemonExecStart`), pushes each socket and
    /// its `(rx_memfd, tx_memfd)` pair into `fds`, and returns the serializable
    /// [`ConnectionsSnapshot`] together with the [`FrozenConnections`] rollback guard.
    ///
    /// Every connection's unconsumed received bytes and unwritten response bytes travel in its
    /// memfds so the checkpoint payload carries none of them.
    ///
    /// # Errors
    ///
    /// Fails when `stopped` belongs to another manager, when the machine refuses the checkpoint, or
    /// when a memfd or a descriptor cannot be made; the connections are given back then.
    pub(crate) async fn checkpoint(
        self: &Arc<Self>,
        stopped: &AcceptStop,
        fds: &mut service::FdTable,
    ) -> io::Result<(ConnectionsSnapshot, FrozenConnections)> {
        if !Arc::ptr_eq(self, &stopped.manager) || stopped.accept_write.is_none() {
            return Err(io::Error::other(
                "the connections cannot be checkpointed without an active AcceptStop for this manager",
            ));
        }
        let stopped: Vec<(ConnId, JoinHandle<Vec<SocketWrite>>)> = {
            let mut state = service::lock(&self.state);
            state
                .live
                .iter_mut()
                .filter_map(|(&id, conn)| {
                    conn.halt.cancel();
                    conn.io.take().map(|io| (id, io))
                })
                .collect()
        };
        let mut held = FrozenConnections {
            manager: Arc::clone(self),
            handover: None,
            unwritten: BTreeMap::new(),
        };
        for (id, io) in stopped {
            match io.await {
                Ok(unwritten) => {
                    held.unwritten.insert(id, unwritten);
                }
                Err(error) => warn!(conn = id, %error, "a connection's reader or writer failed"),
            }
        }

        let mut state = service::lock(&self.state);
        let started = state.step(Input::DaemonExecStart);
        let handover = started.into_iter().find_map(|output| match output {
            Output::Handover(handover) => Some(handover),
            Output::Fault(fault) => {
                warn!(%fault, "the connections machine refused the checkpoint");
                None
            }
            _ => None,
        });
        let Some(handover) = handover else {
            drop(state);
            return Err(io::Error::other(
                "the connections machine refused the checkpoint",
            ));
        };
        // The machine states every unwritten byte now, and its checkpoint rollback or the next
        // image's adoption hands them to writers again: the stopped writers' writes go.
        held.unwritten.clear();
        for conn in state.live.values_mut() {
            conn.halted_writes.clear();
        }
        let mut snapshot = state.machine.snapshot(&handover).map_err(|fault| {
            io::Error::other(format!("the connections machine refused snapshot: {fault}"))
        })?;
        held.handover = Some(handover);
        let next_id = state.next_id;
        let mut records = Vec::with_capacity(state.live.len());
        for (&id, conn) in &state.live {
            let unread = state.machine.unread(id);
            let pending = state.machine.pending_write(id);
            let socket_fd = fds.push(conn.fd.try_clone()?);
            let rx_fd = fds.push(shm::hold(unread)?);
            let tx_fd = fds.push(shm::hold(pending)?);
            records.push(ConnectionRecord {
                id,
                listener: conn.listener,
                dialed: conn.dialed.clone(),
                unix: conn.unix,
                socket_fd,
                rx_fd,
                tx_fd,
                rx_read_pos: 0,
                rx_write_pos: unread.len(),
                tx_read_pos: 0,
                tx_write_pos: pending.len(),
            });
            if let Some(entry) = snapshot.connections.get_mut(&id) {
                entry.rx_buf.clear();
                entry.tx_buf.clear();
            }
        }
        drop(state);
        Ok((
            ConnectionsSnapshot {
                machine: snapshot,
                connections: records,
                next_id,
            },
            held,
        ))
    }

    /// Gives the connections held for an exec back to this image ([`FrozenConnections`]): starts every
    /// stopped connection's reader and writer again, then reports the handover's failure, whose
    /// writes hand every unwritten byte to the new writers, or, when the machine held no
    /// handover, hands them the writes the stopped writers had not written.
    fn give_back(
        self: &Arc<Self>,
        handover: Option<Checkpoint>,
        unwritten: BTreeMap<ConnId, Vec<SocketWrite>>,
    ) {
        let mut state = service::lock(&self.state);
        let stopped: Vec<ConnId> = state
            .live
            .iter()
            .filter(|(_, conn)| conn.halt.is_cancelled())
            .map(|(&id, _)| id)
            .collect();
        for id in stopped {
            if let Err(error) = self.restart(&mut state, id) {
                warn!(conn = id, %error, "a connection could not be served again; it closes");
                let _ = state.step(Input::Close { connection: id });
            }
        }
        match handover {
            Some(handover) => {
                // `DaemonExecStart` cleared `peek_off = 0` in the machine, so clear any cached
                // frame prefix / awaited threshold before `AcceptStop::drop` re-drives pending
                // connections.
                for conn in state.live.values_mut() {
                    conn.awaited = 0;
                    conn.peeked.clear();
                    conn.halted_writes.clear();
                }
                let cancelled = state.step(handover.failed());
                if let Some(fault) = refusal(&cancelled) {
                    warn!(%fault, "the connections machine refused the handover's failure");
                }
            }
            None => {
                let mut overflowed = Vec::new();
                for (id, writes) in unwritten {
                    if let Some(conn) = state.live.get(&id) {
                        for write in writes {
                            if let Err(
                                mpsc::error::TrySendError::Full(Outbound::Write(unsent))
                                | mpsc::error::TrySendError::Closed(Outbound::Write(unsent)),
                            ) = conn.outbound.try_send(Outbound::Write(write))
                            {
                                overflowed.push(unsent.failed());
                            }
                        }
                    }
                }
                // Replay writes emitted by `ManagerState::step` after writers halted and before
                // `restart` bound fresh outbound queues, strictly after each writer's pre-halt
                // unwritten queue.
                for conn in state.live.values_mut() {
                    for write in std::mem::take(&mut conn.halted_writes) {
                        if let Err(
                            mpsc::error::TrySendError::Full(Outbound::Write(unsent))
                            | mpsc::error::TrySendError::Closed(Outbound::Write(unsent)),
                        ) = conn.outbound.try_send(Outbound::Write(write))
                        {
                            overflowed.push(unsent.failed());
                        }
                    }
                }
                for fail in overflowed {
                    let _ = state.step(fail);
                }
            }
        }
    }

    /// Drives buffered unread bytes on every live connection to the live generation's consumer,
    /// without starting another generation (used when another engine joins those that handle the
    /// live one).
    pub(crate) fn drive_pending(self: &Arc<Self>) {
        let pending_ids: Vec<(ConnId, Launch)> = {
            let mut state = service::lock(&self.state);
            let Some(generation) = state.engine() else {
                return;
            };
            let ids: Vec<ConnId> = state
                .live
                .iter()
                .filter(|(_, conn)| conn.dialed.is_none() && conn.driving != Some(generation))
                .map(|(&id, _)| id)
                .filter(|&id| !state.machine.unread(id).is_empty())
                .collect();
            for &id in &ids {
                if let Some(conn) = state.live.get_mut(&id) {
                    conn.driving = Some(generation);
                }
            }
            ids.into_iter().map(|id| (id, generation)).collect()
        };
        for (id, generation) in pending_ids {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id, generation).await;
            });
        }
    }

    /// Resumes accepting pipelined bytes already buffered on `id` after an async streamed
    /// response completes on a keep-alive connection.
    pub(crate) fn drive_if_pending(self: &Arc<Self>, id: ConnId) {
        let spawn_gen = {
            let mut state = service::lock(&self.state);
            let Some(generation) = state.engine() else {
                return;
            };
            let ready = !state.machine.unread(id).is_empty()
                && state
                    .live
                    .get(&id)
                    .is_some_and(|conn| conn.dialed.is_none() && conn.driving != Some(generation));
            if ready && let Some(conn) = state.live.get_mut(&id) {
                conn.driving = Some(generation);
                Some(generation)
            } else {
                None
            }
        };
        if let Some(generation) = spawn_gen {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id, generation).await;
            });
        }
    }

    /// Ends the compute response written to `id`. A dialed connection carried a response the
    /// handler delivered elsewhere (`Request::reply_to`): it is closed once the bytes queued
    /// before are written. An accepted connection takes the bytes of its next request, as
    /// [`Self::drive_if_pending`].
    pub(crate) fn response_ended(self: &Arc<Self>, id: ConnId) {
        let dialed = service::lock(&self.state)
            .live
            .get(&id)
            .is_some_and(|conn| conn.dialed.is_some());
        if dialed {
            self.close_connection(id);
        } else {
            self.drive_if_pending(id);
        }
    }

    /// Waits until no response on connection `id` can reach its peer any more, or that peer
    /// asks to end it: `id` closed (its peer closed it, or the daemon did), or, for a dialed
    /// connection, its peer sent bytes or closed its side. At once when `id` is not live.
    ///
    /// A response delivered on a dialed connection (`Request::reply_to`) goes one way, so
    /// whatever its peer sends back asks to end it (Dynamo's response plane sends only its
    /// `stop` and `kill` control messages). The bytes the peer of an accepted connection sends
    /// are its next requests, so only the connection's close ends the wait there. A handover
    /// for an exec halts the connection's reader and writer but keeps the connection, so it
    /// does not end the wait.
    pub(crate) async fn abandoned(&self, id: ConnId) {
        let heard = {
            let state = service::lock(&self.state);
            state.live.get(&id).map(|conn| conn.heard.subscribe())
        };
        let Some(mut heard) = heard else {
            return;
        };
        // The sender lives in the connection's entry, which its close removes: a closed
        // connection ends the wait with the channel's close. Only a dialed connection's peer
        // ever sets the flag ([`Self::peer_closed`], `on_socket_read`).
        let _ = heard.wait_for(|heard| *heard).await;
    }

    /// Number of currently tracked live connections.
    #[cfg(test)]
    pub(crate) fn open_count(&self) -> usize {
        service::lock(&self.state).live.len()
    }

    /// Serves connection `id`'s socket, which the machine accepted or established: records it
    /// and spawns its reader and writer. `dialed` is the address of an outbound connection.
    #[expect(
        clippy::too_many_arguments,
        reason = "binds the manager's state, connection id, listener id, dialed address, socket kind, fd, stream, and shutdown token"
    )]
    fn attach(
        self: &Arc<Self>,
        state: &mut ManagerState,
        id: ConnId,
        listener: ListenerId,
        dialed: Option<String>,
        unix: bool,
        fd: OwnedFd,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) {
        let halt = CancellationToken::new();
        let closed = CancellationToken::new();
        let (outbound, queue) = mpsc::channel::<Outbound>(OUTBOUND_QUEUE_CAPACITY);
        let io = tokio::spawn(Arc::clone(self).serve_socket(
            id,
            Socket::of(stream),
            queue,
            halt.clone(),
            closed.clone(),
            shutdown.clone(),
        ));
        state.live.insert(
            id,
            LiveConnection {
                listener,
                dialed,
                eof: false,
                unix,
                fd,
                outbound,
                closed,
                halt,
                io: Some(io),
                shutdown,
                driving: None,
                awaited: 0,
                peeked: Vec::new(),
                halted_writes: Vec::new(),
                heard: watch::Sender::new(false),
            },
        );
    }

    /// Starts connection `id`'s reader and writer again after a handover stopped them.
    fn restart(self: &Arc<Self>, state: &mut ManagerState, id: ConnId) -> io::Result<()> {
        let Some(conn) = state.live.get_mut(&id) else {
            return Ok(());
        };
        let stream = stream_from_fd(conn.fd.try_clone()?, conn.unix)?;
        let halt = CancellationToken::new();
        let closed = conn.closed.clone();
        let (outbound, queue) = mpsc::channel::<Outbound>(OUTBOUND_QUEUE_CAPACITY);
        let io = tokio::spawn(Arc::clone(self).serve_socket(
            id,
            Socket::of(stream),
            queue,
            halt.clone(),
            closed,
            conn.shutdown.clone(),
        ));
        conn.outbound = outbound;
        conn.halt = halt;
        conn.io = Some(io);
        conn.driving = None;
        Ok(())
    }

    /// Reads connection `id`'s socket into the machine and schedules its handler calls off the
    /// read loop, beside a writer that writes what the machine hands it, until the peer closes
    /// (the connection closes immediately even if an async handler call is in flight), the daemon
    /// shuts down, or a handover halts both. Returns the writes a halted writer had not written.
    async fn serve_socket(
        self: Arc<Self>,
        id: ConnId,
        socket: Socket,
        queue: mpsc::Receiver<Outbound>,
        halt: CancellationToken,
        closed: CancellationToken,
        shutdown: CancellationToken,
    ) -> Vec<SocketWrite> {
        let writer = tokio::spawn(Arc::clone(&self).write_socket(
            id,
            socket.clone(),
            queue,
            halt.clone(),
            closed,
        ));
        let mut buf = [0_u8; 8192];
        let ended = loop {
            let readable = tokio::select! {
                biased;
                () = halt.cancelled() => break Ended::Halted,
                () = shutdown.cancelled() => break Ended::Shutdown,
                readable = socket.readable() => readable,
            };
            if readable.is_err() {
                break Ended::Closed;
            }
            match socket.try_read(&mut buf) {
                Ok(0) => break Ended::Closed,
                // The bytes reach the machine before the reader waits again, so a halt never
                // finds bytes read and not reported, and async handler calls run on their own
                // task so peer FIN/RST is observed immediately instead of being masked.
                Ok(n) => self.on_socket_read(id, &buf[..n]),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(_) => break Ended::Closed,
            }
        };
        match ended {
            Ended::Halted => writer.await.unwrap_or_default(),
            Ended::Shutdown => {
                writer.abort();
                Vec::new()
            }
            Ended::Closed => {
                // The peer of a dialed connection is gone: the connection stays open with its
                // unread bytes until the package read them ([`Self::receive`]), which closes it.
                if self.peer_closed(id) {
                    return writer.await.unwrap_or_default();
                }
                // The peer is gone: the machine closes the connection, whose writer ends once
                // it wrote what it was handed before the close.
                self.on_close(id);
                writer.await.unwrap_or_default()
            }
        }
    }

    /// Writes `write` completely to `socket`, reporting progress after each syscall.
    /// Returns `Ok(())` once all bytes are written, `Err(Some(rem))` when `halt` cancels
    /// mid-write, or `Err(None)` on socket write failure/close.
    async fn write_one(
        &self,
        id: ConnId,
        socket: &Socket,
        mut write: SocketWrite,
        halt: &CancellationToken,
    ) -> Result<(), Option<SocketWrite>> {
        loop {
            let ready = tokio::select! {
                biased;
                () = halt.cancelled() => return Err(Some(write)),
                ready = socket.writable() => ready,
            };
            let wrote = match ready {
                Ok(()) => socket.try_write(write.bytes()),
                Err(error) => Err(error),
            };
            match wrote {
                Ok(0) => {
                    self.report(id, write.failed());
                    return Err(None);
                }
                Ok(count) => {
                    let (written, rest) = write.wrote(count);
                    self.report(id, written);
                    match rest {
                        Some(rest) => write = rest,
                        None => return Ok(()),
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(_) => {
                    self.report(id, write.failed());
                    return Err(None);
                }
            }
        }
    }

    /// Writes each [`SocketWrite`] the machine hands connection `id`, reporting every system call's
    /// progress by consuming the write, until the connection closes or a handover halts it
    /// between two system calls. Returns the writes it had not written when halted: the one in
    /// progress with its remaining bytes, then those still queued.
    async fn write_socket(
        self: Arc<Self>,
        id: ConnId,
        socket: Socket,
        mut queue: mpsc::Receiver<Outbound>,
        halt: CancellationToken,
        closed: CancellationToken,
    ) -> Vec<SocketWrite> {
        loop {
            let next = tokio::select! {
                biased;
                () = halt.cancelled() => return unwritten(None, queue),
                next = queue.recv() => match next {
                    Some(item) => item,
                    None => {
                        let _ = rustix::net::shutdown(socket.as_fd(), rustix::net::Shutdown::Write);
                        return Vec::new();
                    }
                },
                () = closed.cancelled() => {
                    while let Ok(item) = queue.try_recv() {
                        match item {
                            Outbound::Flush(done) => {
                                let _ = done.send(());
                            }
                            Outbound::Write(write) => {
                                match self.write_one(id, &socket, write, &halt).await {
                                    Ok(()) => {}
                                    Err(Some(rem)) => return unwritten(Some(rem), queue),
                                    Err(None) => return Vec::new(),
                                }
                            }
                        }
                    }
                    let _ = rustix::net::shutdown(socket.as_fd(), rustix::net::Shutdown::Write);
                    return Vec::new();
                }
            };
            match next {
                Outbound::Flush(done) => {
                    let _ = done.send(());
                }
                Outbound::Write(write) => match self.write_one(id, &socket, write, &halt).await {
                    Ok(()) => {}
                    Err(Some(rem)) => return unwritten(Some(rem), queue),
                    Err(None) => return Vec::new(),
                },
            }
        }
    }

    /// Reports a socket write's progress or failure to the machine.
    fn report(&self, id: ConnId, input: Input) {
        let outputs = service::lock(&self.state).step(input);
        if let Some(fault) = refusal(&outputs) {
            debug!(conn = id, %fault, "the connections machine refused a socket write's report");
        }
    }

    fn on_socket_read(self: &Arc<Self>, id: ConnId, bytes: &[u8]) {
        let max_buf = self.max_buffer_bytes.load(Ordering::Relaxed);
        let should_drive = {
            let mut state = service::lock(&self.state);
            let Some(conn) = state.live.get(&id) else {
                return;
            };
            let dialed = conn.dialed.is_some();
            let buffered = state.machine.unread(id).len();
            if dialed {
                conn.heard.send_replace(true);
                // A package reads a dialed connection's bytes when it asks: they wait in the
                // machine, bounded as a request is, and a peer that sends more than a package
                // reads loses the connection rather than the daemon its memory.
                let input = if max_buf > 0 && buffered.saturating_add(bytes.len()) > max_buf {
                    warn!(
                        conn = id,
                        "a dialed connection's unread bytes exceed the buffer; it closes"
                    );
                    Input::Close { connection: id }
                } else {
                    Input::Read {
                        connection: id,
                        bytes: bytes.to_vec(),
                    }
                };
                let outputs = state.step(input);
                if let Some(fault) = refusal(&outputs) {
                    warn!(conn = id, %fault, "the connections machine refused received bytes");
                }
                return;
            }
            if max_buf > 0 && buffered.saturating_add(bytes.len()) > max_buf {
                // The daemon's own answer to a request beyond the buffer, under the live engine's
                // generation; with no engine alive the connection closes without one.
                if let Some(generation) = state.engine() {
                    let _ = state.step(Input::Respond {
                        connection: id,
                        generation,
                        bytes: self.host_responses.load().format_payload_too_large(max_buf),
                    });
                }
                let _ = state.step(Input::Close { connection: id });
                None
            } else {
                let outputs = state.step(Input::Read {
                    connection: id,
                    bytes: bytes.to_vec(),
                });
                if let Some(fault) = refusal(&outputs) {
                    warn!(conn = id, %fault, "the connections machine refused received bytes");
                }
                let len = state.machine.unread(id).len();
                let peek_off = state.machine.peek_off(id);
                let has_consumer = state.consumer.is_some();
                let generation = state.engine();
                if has_consumer
                    && let Some(generation) = generation
                    && let Some(conn) = state.live.get_mut(&id)
                    && conn.driving != Some(generation)
                    && len >= conn.awaited
                    && len > peek_off
                {
                    conn.driving = Some(generation);
                    Some(generation)
                } else {
                    None
                }
            }
        };
        if let Some(generation) = should_drive {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id, generation).await;
            });
        }
    }

    /// Hands `id`'s unread bytes to the byte consumer in a handler call the machine started (a
    /// `Call`) and carries the consumer's decision out only through the machine: the commit,
    /// the response and the close each take effect once it accepted them, and a decision it
    /// refused (an engine generation it no longer serves) leaves the bytes unread for the next
    /// call.
    async fn drive_accept(self: &Arc<Self>, id: ConnId, driving_generation: Launch) {
        struct DriveGuard<'a> {
            manager: &'a ConnectionManager,
            id: ConnId,
            generation: Launch,
            armed: bool,
        }
        impl Drop for DriveGuard<'_> {
            fn drop(&mut self) {
                if self.armed
                    && let Some(conn) = service::lock(&self.manager.state).live.get_mut(&self.id)
                    && conn.driving == Some(self.generation)
                {
                    conn.driving = None;
                }
            }
        }
        let mut drive_guard = DriveGuard {
            manager: self,
            id,
            generation: driving_generation,
            armed: true,
        };
        loop {
            let Ok(_flight) = Arc::clone(&self.accept_gate).try_read_owned() else {
                return;
            };
            let (call, frame, consumer, abandon, conn_closed) = {
                let mut state = service::lock(&self.state);
                let clear_driving = |state: &mut ManagerState| {
                    if let Some(conn) = state.live.get_mut(&id)
                        && conn.driving == Some(driving_generation)
                    {
                        conn.driving = None;
                    }
                };
                // A dialed connection's bytes are the package's to read, never a handler's.
                if !state
                    .live
                    .get(&id)
                    .is_some_and(|conn| conn.dialed.is_none())
                {
                    clear_driving(&mut state);
                    drive_guard.armed = false;
                    return;
                }
                let len = state.machine.unread(id).len();
                // A frame that needs more bytes than are unread waits for them without a call,
                // as does one whose handler peeked every unread byte: a call would hand it none.
                let awaited = state.live.get(&id).map_or(0, |conn| conn.awaited);
                if len == 0 || len < awaited || len <= state.machine.peek_off(id) {
                    clear_driving(&mut state);
                    drive_guard.armed = false;
                    return;
                }
                // The consumer of the call's own generation: a consumer set later starts the
                // next generation, which refuses this call's decision.
                let Some(consumer) = state.consumer.clone() else {
                    clear_driving(&mut state);
                    drive_guard.armed = false;
                    return;
                };
                let outputs = state.step(Input::AcceptStart {
                    connection: id,
                    len,
                });
                let Some(call) = outputs.into_iter().find_map(|output| match output {
                    Output::Call(call) => Some(call),
                    _ => None,
                }) else {
                    clear_driving(&mut state);
                    drive_guard.armed = false;
                    return;
                };
                // The call's frame: what the handler peeked, as far as the call states it kept,
                // and the call's segment. It leaves the connection while the call is in flight
                // and returns only when the call answers that it needs more bytes.
                let (mut frame, conn_closed) = state
                    .live
                    .get_mut(&id)
                    .map(|conn| (std::mem::take(&mut conn.peeked), conn.closed.clone()))
                    .unwrap_or_else(|| (Vec::new(), CancellationToken::new()));
                frame.truncate(call.peek_off());
                frame.extend_from_slice(call.bytes());
                let abandon = state.abandon.clone();
                (call, frame, consumer, abandon, conn_closed)
            };
            let generation = call.generation();

            enum CallWait {
                Abandoned,
                Closed,
                Decided(ByteDecision),
            }
            let waited = tokio::select! {
                biased;
                () = abandon.cancelled() => CallWait::Abandoned,
                () = conn_closed.cancelled() => CallWait::Closed,
                decision = async {
                    match &consumer {
                        Consumer::Sync(f) => f(id, generation, &frame),
                        Consumer::Async(f) => f(id, generation, frame.clone()).await,
                    }
                } => CallWait::Decided(decision),
            };
            let decision = match waited {
                // An exec abandoned the call: it consumed nothing, and its bytes stay unread
                // without advancing `peek_off`, so dropping `AcceptStop` before `DaemonExecStart`
                // immediately re-drives the frame.
                CallWait::Abandoned => {
                    self.abandon_call(call, frame);
                    return;
                }
                // The connection already closed (`Output::Close` removed it from `live` and
                // cleared its accept flight in `Connections`); stop immediately.
                CallWait::Closed => return,
                CallWait::Decided(decision) => decision,
            };

            // What the call decided replaces what the previous one awaited, applied strictly under
            // the state lock only when the machine accepts this call's generation so a stale call
            // finishing after `restart_engine` never overwrites the new generation's `awaited`.
            let awaited = match decision {
                ByteDecision::NeedBytes { total } => total,
                _ => 0,
            };
            match decision {
                ByteDecision::NeedMore | ByteDecision::NeedBytes { .. } => {
                    self.need_more(call, frame, awaited);
                    // Re-check the loop header instead of returning: while a spawned
                    // `drive_pending`/`drive_if_pending` call awaited its async consumer, the
                    // socket reader (`on_socket_read`) may have buffered the remaining bytes of
                    // the frame (whose own `AcceptStart` was declined while this call was in
                    // flight). If nothing new arrived (or `len < awaited`), the loop top exits
                    // immediately.
                }
                ByteDecision::Commit {
                    consumed,
                    response,
                    close_after,
                } => {
                    let committed = {
                        let mut state = service::lock(&self.state);
                        let outputs = state.step(call.commit(consumed));
                        if refusal(&outputs).is_some() {
                            false
                        } else {
                            if let Some(conn) = state.live.get_mut(&id) {
                                conn.awaited = 0;
                            }
                            if !response.is_empty() {
                                self.respond_committed(&mut state, id, generation, response);
                            }
                            if close_after {
                                let _ = state.step(Input::Close { connection: id });
                            }
                            true
                        }
                    };
                    if !committed || close_after {
                        return;
                    }
                    let has_more = {
                        let mut state = service::lock(&self.state);
                        let more =
                            state.live.contains_key(&id) && !state.machine.unread(id).is_empty();
                        if !more {
                            if let Some(conn) = state.live.get_mut(&id)
                                && conn.driving == Some(driving_generation)
                            {
                                conn.driving = None;
                            }
                            drive_guard.armed = false;
                        }
                        more
                    };
                    if !has_more {
                        return;
                    }
                }
                ByteDecision::Stream {
                    consumed,
                    initial,
                    start,
                } => {
                    let delivered = {
                        let mut state = service::lock(&self.state);
                        let outputs = state.step(call.commit(consumed));
                        let delivered = outputs.into_iter().find_map(|output| match output {
                            Output::Delivered(delivered) => Some(delivered),
                            _ => None,
                        });
                        match delivered {
                            Some(delivered)
                                if initial.is_empty()
                                    || self
                                        .respond_committed(&mut state, id, generation, initial) =>
                            {
                                if let Some(conn) = state.live.get_mut(&id) {
                                    conn.awaited = 0;
                                }
                                Some(delivered)
                            }
                            _ => None,
                        }
                    };
                    // The response starts only for bytes the machine committed, after its head
                    // was queued: its chunks follow the head on the writer's queue.
                    if let Some(delivered) = delivered {
                        start(delivered);
                    }
                    return;
                }
                ByteDecision::Close { response } => {
                    let mut state = service::lock(&self.state);
                    let outputs = state.step(call.need_more());
                    if refusal(&outputs).is_some() {
                        return;
                    }
                    if let Some(conn) = state.live.get_mut(&id) {
                        conn.awaited = 0;
                    }
                    if !response.is_empty() {
                        self.respond_committed(&mut state, id, generation, response);
                    }
                    let _ = state.step(Input::Close { connection: id });
                    return;
                }
            }
        }
    }

    /// Answers `call` that its handler needs more bytes: the machine records the call's bytes as
    /// peeked, and the connection keeps `frame` and `awaited` only when the machine accepted the
    /// transition for `call`'s generation.
    fn need_more(&self, call: Call, frame: Vec<u8>, awaited: usize) {
        let id = call.connection();
        let mut state = service::lock(&self.state);
        let outputs = state.step(call.need_more());
        if refusal(&outputs).is_none()
            && let Some(conn) = state.live.get_mut(&id)
        {
            conn.awaited = awaited;
            conn.peeked = frame;
        }
    }

    /// Abandons `call` because an exec's grace period elapsed before the consumer answered: the
    /// machine clears the in-flight call without advancing `peek_off` (`Input::AcceptAbandon`),
    /// and the connection restores only the previously peeked prefix (`frame[..peek_off]`) so a
    /// subsequent retry after `AcceptStop::drop` reconstructs the full frame without duplicating
    /// or losing bytes.
    fn abandon_call(&self, call: Call, mut frame: Vec<u8>) {
        let id = call.connection();
        let prev_peek_off = call.peek_off();
        let mut state = service::lock(&self.state);
        let outputs = state.step(call.abandon());
        if refusal(&outputs).is_none()
            && let Some(conn) = state.live.get_mut(&id)
        {
            frame.truncate(prev_peek_off);
            conn.awaited = 0;
            conn.peeked = frame;
        }
    }

    /// Queues `response` for the request bytes the machine just committed under `generation`;
    /// one the machine refuses (its send buffer would overflow) closes the connection rather
    /// than leaving the request without its response. Whether it was queued.
    fn respond_committed(
        &self,
        state: &mut ManagerState,
        id: ConnId,
        generation: Launch,
        response: Vec<u8>,
    ) -> bool {
        let outputs = state.step(Input::Respond {
            connection: id,
            generation,
            bytes: response,
        });
        match refusal(&outputs) {
            None => true,
            Some(fault) => {
                warn!(conn = id, %fault, "the response of a committed request was refused; the connection closes");
                let _ = state.step(Input::Close { connection: id });
                false
            }
        }
    }

    fn on_close(&self, id: ConnId) {
        let _ = service::lock(&self.state).step(Input::Close { connection: id });
    }
}

/// How a connection's reader ended.
enum Ended {
    /// A handover stopped it.
    Halted,
    /// The daemon shuts down; the connection stays open for the process's end.
    Shutdown,
    /// The peer closed the connection or its socket failed.
    Closed,
}

/// The writes a halted writer had not written: `current`, then every write still queued.
fn unwritten(
    current: Option<SocketWrite>,
    mut queue: mpsc::Receiver<Outbound>,
) -> Vec<SocketWrite> {
    let mut writes: Vec<SocketWrite> = current.into_iter().collect();
    while let Ok(next) = queue.try_recv() {
        if let Outbound::Write(write) = next {
            writes.push(write);
        }
    }
    writes
}

fn stream_from_fd(fd: OwnedFd, unix: bool) -> io::Result<Either<TcpStream, UnixStream>> {
    if unix {
        let std_stream = std::os::unix::net::UnixStream::from(fd);
        std_stream.set_nonblocking(true)?;
        Ok(Either::Right(UnixStream::from_std(std_stream)?))
    } else {
        let std_stream = std::net::TcpStream::from(fd);
        std_stream.set_nonblocking(true)?;
        let _ = std_stream.set_nodelay(true);
        Ok(Either::Left(TcpStream::from_std(std_stream)?))
    }
}

#[cfg(test)]
mod tests;
