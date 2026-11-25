//! OS connection backend over [`evoserve_core::connections::Connections`].
//!
//! The daemon owns TCP/Unix listening sockets and accepted connection file descriptors, and
//! carries out the outputs of the verified [`Connections`] machine, which holds every
//! connection's state: its unconsumed received bytes, its unwritten response bytes and their
//! committed offsets. Each effect on a connection flows from a permit only the machine makes: a
//! take from a backlog from a `Grant`, serving a socket from an `Accepted`, handing bytes to the
//! handler from a `Call`, starting a stream from a `Delivered` commit, writing bytes from a
//! `Write` (whose progress the writer reports by consuming it), closing from a `Close`, and an
//! exec's handover from a `Handover`. A response the machine refuses therefore has no effect.
//! Protocol parsing (HTTP/1.1, OpenAI, SQL, Dynamo, OTLP, Prometheus) lives outside the daemon in
//! wasm packages (`packages/*`); the daemon never parses HTTP or runs package code.
//!
//! Across an in-place `exec` ([`ConnectionManager::hand_over`]) every connection's reader and
//! writer stop first, between two system calls and with every byte they read or wrote reported
//! to the machine, so the handover states exactly what the next image goes on from: it reads
//! what the sockets received meanwhile and writes every unwritten byte once. An exec that does
//! not replace the image gives the machine back to this one ([`Held`]).

pub mod command;
mod egress;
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
use serde::{Deserialize, Serialize};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio_util::either::Either;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use evoserve_core::Machine as _;
use evoserve_core::connections::{
    Call, ConnId, ConnectionFault, Connections, Delivered, EngineGen, Grant, HandoffSnapshot,
    Handover, Input, ListenerId, Output, Write,
};

use self::listener::Listener;

/// Listener slot registered in [`Connections`] for the daemon's client socket.
pub(crate) const CLIENT_LISTENER: ListenerId = 0;

/// Listener slot registered in [`Connections`] for the daemon's admin Unix socket.
pub(crate) const ADMIN_LISTENER: ListenerId = 1;

/// How long an exec waits for the handler calls in flight to settle before it abandons the rest,
/// whose bytes stay unread for the image that goes on.
const ACCEPT_GRACE: Duration = Duration::from_secs(2);

/// Inherited `(socket_fd, rx_memfd, tx_memfd)` triples passed across daemon `exec`.
pub(crate) type HandoffFds = Vec<(OwnedFd, OwnedFd, OwnedFd)>;

/// Log targets of the daemon's OS connection layer (`--log-level-connections`).
pub const LOG_TARGETS: &[&str] = &["daemon::connections"];

/// Synchronous callback supplied by a byte-stream consumer (for example a test harness) to react
/// to the bytes a handler call hands over: the connection, the call's engine generation, and the
/// connection's unread bytes.
pub(crate) type ByteConsumer =
    Arc<dyn Fn(ConnId, EngineGen, &[u8]) -> ByteDecision + Send + Sync + 'static>;

/// Asynchronous callback supplied by a byte-stream consumer (such as the daemon's engine
/// `HandleBytes` bridge) so socket readers await engine RPCs directly without `block_in_place`.
pub(crate) type AsyncByteConsumer = Arc<
    dyn Fn(ConnId, EngineGen, Vec<u8>) -> BoxFuture<'static, ByteDecision> + Send + Sync + 'static,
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

/// One preserved connection crossing an in-place daemon `exec`: its socket's kind and listener,
/// and where its unconsumed received bytes (`rx`) and unwritten response bytes (`tx`) lie in the
/// two memfds that travel with it (`[read_pos, write_pos)` of each).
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
    pub(crate) rx_read_pos: usize,
    pub(crate) rx_write_pos: usize,
    pub(crate) tx_read_pos: usize,
    pub(crate) tx_write_pos: usize,
}

/// Complete connection-layer snapshot handed across an in-place daemon `exec`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ConnectionsHandoff {
    pub(crate) machine: HandoffSnapshot,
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
    /// The address a package dialed, for an outbound connection: its received bytes are read by
    /// the package ([`ConnectionManager::receive`]), never handed to a handler.
    dialed: Option<String>,
    /// The peer of a dialed connection closed its side: the connection stays open until the
    /// package read every byte received before the close.
    eof: bool,
    unix: bool,
    /// A duplicate of the socket's descriptor: what the handover passes on, and what this
    /// image's reader and writer start again from when an exec does not happen.
    fd: OwnedFd,
    /// The writer's queue: each [`Write`] the machine handed, in order.
    outbound: mpsc::UnboundedSender<Outbound>,
    /// Stops the connection's reader and writer between two system calls for a handover.
    halt: CancellationToken,
    /// The task that runs the reader and, once it ends, waits for the writer.
    io: Option<JoinHandle<Vec<Write>>>,
    /// The daemon's shutdown, which ends the reader without closing the connection.
    shutdown: CancellationToken,
    /// The unread bytes the last handler call said its frame needs at least
    /// ([`ByteDecision::NeedBytes`]); 0 when any new byte may complete it.
    awaited: usize,
    /// The frame the connection's byte consumer was handed and answered `NeedMore` for: the
    /// machine hands each call only the segment past what the handler peeked
    /// ([`evoserve_core::connections::Call::peek_off`]), so the call's frame is the first
    /// `peek_off` of these bytes followed by the segment. A request that arrives in many small
    /// reads is copied out of the machine once in all rather than once a read.
    peeked: Vec<u8>,
    /// Whether the peer of a dialed connection sent bytes or closed its side since it was
    /// dialed: what ends a response delivered there ([`ConnectionManager::peer_spoke`]).
    heard: watch::Sender<bool>,
}

enum Outbound {
    Write(Write),
    Flush(tokio::sync::oneshot::Sender<()>),
    Close,
}

/// Daemon-side connection manager backing [`Connections`] with OS sockets.
pub(crate) struct ConnectionManager {
    state: Mutex<ManagerState>,
    max_buffer_bytes: AtomicUsize,
    /// The intake as the machine states it after its last step, `(open, outstanding)`
    /// (`Connections::intake_open`, and `Connections::taking` plus `Connections::dialing`): what
    /// wakes the accept loops when an exec stops or resumes the intake, and an exec's stop once
    /// every granted take and dial settled.
    intake: watch::Sender<(bool, u64)>,
    /// Tracks whether `drive_accept` may initiate new `AcceptStart` cycles and how many
    /// `drive_accept` iterations are currently in flight (`(accept_open, accept_inflight)`).
    /// Stopped and drained before daemon `exec` so no handler call is in flight across the
    /// handover and every accepted compute request is registered before `ActiveStreams::pause_all`.
    accept_gate: watch::Sender<(bool, usize)>,
    /// The engine generation the machine states alive, `None` while it states no engine alive:
    /// what a response formatted by an engine waits on before it is written under it.
    engine: watch::Sender<Option<EngineGen>>,
}

/// A take of one connection from a listener's backlog that the machine granted (its [`Grant`]):
/// the accept loop takes a connection only while it holds one, and settles it with the
/// connection's registration ([`ConnectionManager::register`]) or, dropped unused, with the
/// grant's `untaken`.
pub(crate) struct Take {
    manager: Arc<ConnectionManager>,
    grant: Option<Grant>,
}

impl Drop for Take {
    fn drop(&mut self) {
        if let Some(grant) = self.grant.take() {
            self.manager.step_intake(grant.untaken());
        }
    }
}

/// The intake of a [`ConnectionManager`]'s listeners stopped for a daemon `exec`
/// ([`ConnectionManager::stop_accepting`]); dropped before the exec's handover, as when the exec
/// does not happen, it resumes the intake ([`Input::ResumeIntake`]).
pub(crate) struct AcceptStop {
    manager: Arc<ConnectionManager>,
}

impl Drop for AcceptStop {
    fn drop(&mut self) {
        self.manager.step_intake(Input::ResumeIntake);
    }
}

/// Stops `drive_accept` from initiating further `AcceptStart` cycles during a daemon `exec`
/// ([`ConnectionManager::stop_driving_accepts`]); if dropped before `exec` replaces the process,
/// re-enables accept driving and wakes any buffered connections.
pub(crate) struct AcceptDriveStop {
    manager: Arc<ConnectionManager>,
}

impl Drop for AcceptDriveStop {
    fn drop(&mut self) {
        let published = {
            let mut state = service::lock(&self.manager.state);
            state.accept_open = true;
            if state.abandon.is_cancelled() {
                state.abandon = CancellationToken::new();
            }
            (state.accept_open, state.accept_inflight)
        };
        self.manager.accept_gate.send_replace(published);
        self.manager.drive_pending();
    }
}

/// RAII guard decrementing `ManagerState::accept_inflight` when one `drive_accept` cycle finishes
/// (`AcceptCommit`, `AcceptNeedMore`, or `Close`).
struct AcceptFlightGuard {
    manager: Arc<ConnectionManager>,
}

impl Drop for AcceptFlightGuard {
    fn drop(&mut self) {
        let published = {
            let mut state = service::lock(&self.manager.state);
            state.accept_inflight = state.accept_inflight.saturating_sub(1);
            (state.accept_open, state.accept_inflight)
        };
        self.manager.accept_gate.send_replace(published);
    }
}

/// The connections held for an exec's handover ([`ConnectionManager::hand_over`]): every
/// connection's reader and writer stopped, and the machine's [`Handover`]. A successful exec
/// replaces the process and drops nothing; dropping it means the exec did not happen, and gives
/// the machine and the connections back to this image: the handover's `failed` report, readers
/// and writers started again, and every unwritten byte handed to them again.
pub(crate) struct Held {
    manager: Arc<ConnectionManager>,
    handover: Option<Handover>,
    /// The writes the stopped writers had not written, per connection, while the machine holds no
    /// handover: given back to the restarted writers in order.
    unwritten: BTreeMap<ConnId, Vec<Write>>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.manager
            .give_back(self.handover.take(), std::mem::take(&mut self.unwritten));
    }
}

struct ManagerState {
    machine: Connections,
    live: BTreeMap<ConnId, LiveConnection>,
    next_id: u64,
    accept_open: bool,
    accept_inflight: usize,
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
    /// reach each connection's writer in the machine's order; returns the other outputs: the
    /// permits the caller acts on and the records.
    fn step(&mut self, input: Input) -> Vec<Output> {
        self.machine.take(input);
        let mut kept = Vec::new();
        while let Some(output) = self.machine.next() {
            match output {
                Output::Write(write) => {
                    // A write for a connection without a writer is not carried out: its bytes
                    // stay unwritten in the machine.
                    if let Some(conn) = self.live.get(&write.connection()) {
                        let _ = conn.outbound.send(Outbound::Write(write));
                    }
                }
                Output::Close(close) => {
                    if let Some(conn) = self.live.remove(&close.connection()) {
                        let _ = conn.outbound.send(Outbound::Close);
                    }
                }
                Output::Fault(fault) => {
                    debug!(%fault, "the connections machine refused an input");
                    kept.push(Output::Fault(fault));
                }
                other => kept.push(other),
            }
        }
        kept
    }

    /// The engine generation the machine states alive.
    fn engine(&self) -> Option<EngineGen> {
        self.machine
            .engine_alive()
            .then(|| self.machine.engine_gen())
    }

    /// Ends the machine's live engine generation (`LoseEngine`), refusing from then on every
    /// handler call in flight under it and every response formatted under it, and starts the next
    /// (`RestartEngine`). Every connection keeps its unread bytes, which the next generation's
    /// calls are handed. Returns the next generation.
    fn restart_engine(&mut self) -> Option<EngineGen> {
        if self.machine.engine_alive() {
            let _ = self.step(Input::LoseEngine);
        }
        let _ = self.step(Input::RestartEngine);
        // What a call of the generation that ended said its frames await is that engine's: the
        // next generation's calls see every unread byte.
        for conn in self.live.values_mut() {
            conn.awaited = 0;
            // The next generation's handler peeked nothing: its first call hands the whole frame.
            conn.peeked = Vec::new();
        }
        self.engine()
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
fn refusal(outputs: &[Output]) -> Option<&ConnectionFault> {
    outputs.iter().find_map(|output| match output {
        Output::Fault(fault) => Some(fault),
        _ => None,
    })
}

fn payload_too_large_response(max_bytes: usize) -> Vec<u8> {
    let body = serde_json::json!({
        "error": {
            "message": format!("Request exceeds maximum buffer size of {max_bytes} bytes"),
            "type": "invalid_request_error",
            "param": serde_json::Value::Null,
            "code": "payload_too_large",
        }
    })
    .to_string();
    format!(
        "HTTP/1.1 413 Payload Too Large\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}",
        body.len(),
    )
    .into_bytes()
}

impl ConnectionManager {
    /// Creates a new connection manager with an empty [`Connections`] state machine, whose
    /// connections keep their bytes unread until a consumer is set ([`Self::set_consumer`]).
    pub(crate) fn new(max_buffer_bytes: usize) -> Arc<Self> {
        let machine = Connections::new([CLIENT_LISTENER, ADMIN_LISTENER]);
        let engine = machine.engine_alive().then(|| machine.engine_gen());
        Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine,
                live: BTreeMap::new(),
                next_id: 1,
                accept_open: true,
                accept_inflight: 0,
                abandon: CancellationToken::new(),
                consumer: None,
            }),
            max_buffer_bytes: AtomicUsize::new(max_buffer_bytes),
            intake: watch::Sender::new((true, 0)),
            accept_gate: watch::Sender::new((true, 0)),
            engine: watch::Sender::new(engine),
        })
    }

    /// Restores a connection manager across `exec` from `handoff` and its inherited descriptors
    /// (`[socket_fd, rx_memfd, tx_memfd]` per connection in `handoff.connections` order): reads
    /// each connection's buffered bytes back from its memfds into the machine it restores
    /// (so the handoff file carries none of them), starts each connection's reader and writer
    /// under `shutdown`, and reports the adoption (`DaemonExecFinish`), whose writes hand every
    /// unwritten byte to the writers once. The connections keep their bytes unread until a
    /// consumer is set ([`Self::set_consumer`]).
    pub(crate) fn resume(
        mut handoff: ConnectionsHandoff,
        fds: Vec<(OwnedFd, OwnedFd, OwnedFd)>,
        shutdown: CancellationToken,
    ) -> anyhow::Result<Arc<Self>> {
        let max_live_id = handoff.connections.iter().map(|c| c.id).max().unwrap_or(0);
        let max_machine_id = handoff
            .machine
            .connections
            .keys()
            .copied()
            .chain(handoff.machine.closed.iter().map(|&(_, hi)| hi))
            .max()
            .unwrap_or(0);
        let next_id = handoff
            .next_id
            .max(max_live_id.saturating_add(1))
            .max(max_machine_id.saturating_add(1))
            .max(1);

        let mut sockets = Vec::with_capacity(handoff.connections.len());
        for (record, (socket_fd, rx_fd, tx_fd)) in handoff.connections.into_iter().zip(fds) {
            if let Some(entry) = handoff.machine.connections.get_mut(&record.id) {
                entry.rx_buf = shm::take(rx_fd, record.rx_read_pos, record.rx_write_pos)?;
                entry.tx_buf = shm::take(tx_fd, record.tx_read_pos, record.tx_write_pos)?;
            }
            sockets.push((record, socket_fd));
        }

        let (machine, adopted) = Connections::restore(handoff.machine);
        let intake = intake_of(&machine);
        let engine = machine.engine_alive().then(|| machine.engine_gen());
        let default_limit =
            proto::config::REQUEST_BODY_BYTES.saturating_add(proto::config::REQUEST_HEAD_BYTES);
        let manager = Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine,
                live: BTreeMap::new(),
                next_id,
                accept_open: true,
                accept_inflight: 0,
                abandon: CancellationToken::new(),
                consumer: None,
            }),
            max_buffer_bytes: AtomicUsize::new(default_limit),
            intake: watch::Sender::new(intake),
            accept_gate: watch::Sender::new((true, 0)),
            engine: watch::Sender::new(engine),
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
            manager
                .intake
                .send_replace(intake_of(&state.machine));
        }
        Ok(manager)
    }

    /// Updates the maximum unread receive buffer size enforced per connection.
    pub(crate) fn set_max_buffer_bytes(&self, max_buffer_bytes: usize) {
        self.max_buffer_bytes
            .store(max_buffer_bytes, Ordering::Relaxed);
    }

    /// Sets `consumer` to handle every connection's bytes from the machine's next engine
    /// generation on ([`Self::restart_engine`]). A call the previous consumer has in flight is
    /// refused whatever it decides, its bytes left unread for a call of `consumer`, so no request
    /// is answered by a consumer that no longer handles the connections.
    pub(crate) fn set_consumer(self: &Arc<Self>, consumer: Consumer) {
        let engine = {
            let mut state = service::lock(&self.state);
            state.consumer = Some(consumer);
            state.restart_engine()
        };
        self.engine.send_replace(engine);
        self.drive_pending();
    }

    /// Starts the machine's next engine generation, handled by the same consumer, once the engine
    /// processes the consumer hands the connections' bytes to changed (C3): every handler call in
    /// flight and every response formatted under the generation that ends are refused, their
    /// request bytes left unread, and every connection's unread bytes are handed to the next
    /// generation's calls. Sockets stay open and no byte is dropped.
    pub(crate) fn restart_engine(self: &Arc<Self>) {
        let engine = service::lock(&self.state).restart_engine();
        self.engine.send_replace(engine);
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

    /// Runs the accept loop on `listener` under [`CLIENT_LISTENER`] until `accepting` is cancelled.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "delegates to serve_on for CLIENT_LISTENER")
    )]
    pub(crate) async fn serve(
        self: Arc<Self>,
        listener: Listener,
        accepting: CancellationToken,
    ) -> io::Result<()> {
        self.serve_on(CLIENT_LISTENER, listener, accepting).await
    }

    /// Runs the accept loop on `listener`, registering accepted sockets under `listener_id`, until
    /// `accepting` is cancelled. The loop drives the machine's intake (C4): it takes a connection
    /// from the listener's backlog only under a take the machine granted (a [`Grant`]), and
    /// while an exec stops the intake it takes none, so a client that connects meanwhile waits in
    /// the backlog for the next image, which inherits the listener and accepts it.
    pub(crate) async fn serve_on(
        self: Arc<Self>,
        listener_id: ListenerId,
        listener: Listener,
        accepting: CancellationToken,
    ) -> io::Result<()> {
        let mut intake = self.intake.subscribe();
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
                    if let Err(error) = self.register(take, stream, accepting.clone()) {
                        warn!(listener = listener_id, %error, "registering accepted connection failed");
                    }
                }
                Err(error) => {
                    drop(take);
                    warn!(listener = listener_id, %error, "accepting on listener failed");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    }

    /// A take of one connection from `listener`'s backlog, when the machine grants it (its
    /// [`Grant`]); `None` while an exec stops the intake.
    pub(crate) fn take(self: &Arc<Self>, listener: ListenerId) -> Option<Take> {
        let mut state = service::lock(&self.state);
        let outputs = state.step(Input::Take { listener });
        let intake = intake_of(&state.machine);
        drop(state);
        self.intake.send_replace(intake);
        let grant = outputs.into_iter().find_map(|output| match output {
            Output::Grant(grant) => Some(grant),
            _ => None,
        })?;
        Some(Take {
            manager: Arc::clone(self),
            grant: Some(grant),
        })
    }

    /// Steps the machine's intake with `input` and publishes the intake it then states.
    fn step_intake(&self, input: Input) {
        let mut state = service::lock(&self.state);
        let _ = state.step(input);
        let intake = intake_of(&state.machine);
        drop(state);
        self.intake.send_replace(intake);
    }

    /// Registers one already-accepted TCP or Unix stream under [`CLIENT_LISTENER`] in
    /// [`Connections`] and spawns its reader/writer tasks.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "delegates to accept_stream_on for CLIENT_LISTENER"
        )
    )]
    pub(crate) fn accept_stream(
        self: &Arc<Self>,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
        self.accept_stream_on(CLIENT_LISTENER, stream, shutdown)
    }

    /// Registers one already-connected TCP or Unix stream under `listener_id` in [`Connections`]
    /// and spawns its reader/writer tasks, under a take the machine grants it first; refused
    /// while an exec stops the intake.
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
        mut take: Take,
        stream: Either<TcpStream, UnixStream>,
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
        self.intake
            .send_replace(intake_of(&state.machine));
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
        self.attach(&mut state, id, listener_id, None, unix, fd, stream, shutdown);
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
        generation: EngineGen,
        bytes: Vec<u8>,
    ) -> Result<(), ConnectionFault> {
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
    pub(crate) async fn serving_generation(&self) -> EngineGen {
        let mut engine = self.engine.subscribe();
        loop {
            if let Some(generation) = *engine.borrow_and_update() {
                return generation;
            }
            if engine.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }

    /// Closes connection `id` through [`Connections`] and shuts down its write half after any
    /// already-queued writes flush.
    pub(crate) fn close_connection(&self, id: ConnId) {
        self.on_close(id);
    }

    /// Waits for already-queued outbound bytes on every live socket to flush before `exec` or
    /// shutdown.
    pub(crate) async fn flush_outbound(&self) {
        let waiters: Vec<tokio::sync::oneshot::Receiver<()>> = {
            let state = service::lock(&self.state);
            state
                .live
                .values()
                .filter_map(|conn| {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    conn.outbound.send(Outbound::Flush(tx)).ok().map(|()| rx)
                })
                .collect()
        };
        let _ = tokio::time::timeout(
            Duration::from_millis(50),
            futures::future::join_all(waiters),
        )
        .await;
    }

    /// Stops the listeners' intake for an in-place daemon `exec` (the machine's
    /// [`Input::StopIntake`], the exec's first transition) and waits until every take the machine
    /// granted before it settled, so the handover ([`ConnectionManager::hand_over`]) holds every
    /// connection the kernel gave this image and the next image accepts every later one from the
    /// inherited listeners. Dropping the returned stop before the handover resumes the intake:
    /// an exec that does not happen gives the listeners back to this image.
    pub(crate) async fn stop_accepting(self: &Arc<Self>) -> AcceptStop {
        let mut intake = self.intake.subscribe();
        self.step_intake(Input::StopIntake);
        let stop = AcceptStop {
            manager: Arc::clone(self),
        };
        let _ = intake.wait_for(|(_, outstanding)| *outstanding == 0).await;
        stop
    }

    /// Stops initiating new `drive_accept` cycles and settles every handler call in flight: each
    /// has [`ACCEPT_GRACE`] to end, and the rest are abandoned (their bytes stay unread, for the
    /// image that goes on with the connection), so no call is in flight across the handover and
    /// every compute request whose bytes were committed is registered before daemon `exec`
    /// pauses active streams.
    pub(crate) async fn stop_driving_accepts(self: &Arc<Self>) -> AcceptDriveStop {
        let mut gate = self.accept_gate.subscribe();
        let published = {
            let mut state = service::lock(&self.state);
            state.accept_open = false;
            (state.accept_open, state.accept_inflight)
        };
        self.accept_gate.send_replace(published);
        let stop = AcceptDriveStop {
            manager: Arc::clone(self),
        };
        let settled =
            tokio::time::timeout(ACCEPT_GRACE, gate.wait_for(|(_, inflight)| *inflight == 0))
                .await
                .is_ok();
        if !settled {
            service::lock(&self.state).abandon.cancel();
            let _ = gate.wait_for(|(_, inflight)| *inflight == 0).await;
        }
        stop
    }

    /// Holds every connection for an in-place daemon `exec`: stops each connection's reader and
    /// writer between two system calls (each having reported every byte it read or wrote to the
    /// machine), then starts the machine's handover (`DaemonExecStart`) and returns the
    /// serializable handoff, the inherited `(socket_fd, rx_memfd, tx_memfd)` triples, and the
    /// [`Held`] connections, whose drop gives everything back to this image when the exec does not
    /// happen.
    ///
    /// Every connection's unconsumed received bytes and unwritten response bytes, as the machine
    /// states them, travel in its two memfds, so the handoff file carries none of them.
    ///
    /// # Errors
    ///
    /// Fails when accepts are still driven (the exec stops them first,
    /// [`Self::stop_driving_accepts`]), when the machine refuses the handover, or when a memfd or
    /// a descriptor cannot be made; the connections are given back then.
    pub(crate) async fn hand_over(
        self: &Arc<Self>,
    ) -> io::Result<(ConnectionsHandoff, HandoffFds, Held)> {
        let stopped: Vec<(ConnId, JoinHandle<Vec<Write>>)> = {
            let mut state = service::lock(&self.state);
            if state.accept_open || state.accept_inflight > 0 {
                return Err(io::Error::other(
                    "the connections cannot be handed over while handler calls are driven",
                ));
            }
            state
                .live
                .iter_mut()
                .filter_map(|(&id, conn)| {
                    conn.halt.cancel();
                    conn.io.take().map(|io| (id, io))
                })
                .collect()
        };
        let mut held = Held {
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
                warn!(%fault, "the connections machine refused the handover");
                None
            }
            _ => None,
        });
        let Some(handover) = handover else {
            drop(state);
            return Err(io::Error::other(
                "the connections machine refused the handover",
            ));
        };
        // The machine states every unwritten byte now, and its handover failure or the next
        // image's adoption hands them to writers again: the stopped writers' writes go.
        held.unwritten.clear();
        let mut snapshot = state.machine.snapshot(&handover);
        held.handover = Some(handover);
        let next_id = state.next_id;
        let mut records = Vec::with_capacity(state.live.len());
        let mut fds = Vec::with_capacity(state.live.len());
        for (&id, conn) in &state.live {
            let unread = state.machine.unread(id);
            let pending = state.machine.pending_write(id);
            fds.push((
                conn.fd.try_clone()?,
                shm::hold(unread)?,
                shm::hold(pending)?,
            ));
            records.push(ConnectionRecord {
                id,
                listener: conn.listener,
                dialed: conn.dialed.clone(),
                unix: conn.unix,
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
            ConnectionsHandoff {
                machine: snapshot,
                connections: records,
                next_id,
            },
            fds,
            held,
        ))
    }

    /// Gives the connections held for an exec back to this image ([`Held`]): starts every
    /// stopped connection's reader and writer again, then reports the handover's failure, whose
    /// writes hand every unwritten byte to the new writers, or, when the machine held no
    /// handover, hands them the writes the stopped writers had not written.
    fn give_back(
        self: &Arc<Self>,
        handover: Option<Handover>,
        unwritten: BTreeMap<ConnId, Vec<Write>>,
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
                let cancelled = state.step(handover.failed());
                if let Some(fault) = refusal(&cancelled) {
                    warn!(%fault, "the connections machine refused the handover's failure");
                }
            }
            None => {
                for (id, writes) in unwritten {
                    if let Some(conn) = state.live.get(&id) {
                        for write in writes {
                            let _ = conn.outbound.send(Outbound::Write(write));
                        }
                    }
                }
            }
        }
        let engine = state.engine();
        drop(state);
        self.engine.send_replace(engine);
    }

    /// Drives buffered unread bytes on every live connection to the live generation's consumer,
    /// without starting another generation (used when another engine joins those that handle the
    /// live one).
    pub(crate) fn drive_pending(self: &Arc<Self>) {
        let pending_ids: Vec<ConnId> = {
            let state = service::lock(&self.state);
            state
                .live
                .iter()
                .filter(|(_, conn)| conn.dialed.is_none())
                .map(|(&id, _)| id)
                .filter(|&id| !state.machine.unread(id).is_empty())
                .collect()
        };
        for id in pending_ids {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id).await;
            });
        }
    }

    /// Resumes accepting pipelined bytes already buffered on `id` after an async streamed
    /// response completes on a keep-alive connection.
    pub(crate) fn drive_if_pending(self: &Arc<Self>, id: ConnId) {
        let has_unread = {
            let state = service::lock(&self.state);
            state.live.get(&id).is_some_and(|conn| conn.dialed.is_none())
                && !state.machine.unread(id).is_empty()
        };
        if has_unread {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id).await;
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

    /// Waits until the peer of dialed connection `id` sends bytes or closes its side, or `id`
    /// closes: at once when it already did or `id` is not live. A response delivered on a
    /// dialed connection (`Request::reply_to`) goes one way, so whatever its peer sends back
    /// asks to end it (Dynamo's response plane sends only its `stop` and `kill` control
    /// messages). Never resolves for an accepted connection, whose peer's bytes are requests.
    pub(crate) async fn peer_spoke(&self, id: ConnId) {
        let heard = {
            let state = service::lock(&self.state);
            state
                .live
                .get(&id)
                .map(|conn| conn.dialed.is_some().then(|| conn.heard.subscribe()))
        };
        let mut heard = match heard {
            Some(Some(heard)) => heard,
            Some(None) => return std::future::pending().await,
            None => return,
        };
        // The sender goes with the connection: a closed connection ends the wait too.
        let _ = heard.wait_for(|heard| *heard).await;
    }

    /// Number of currently tracked live connections.
    #[cfg(test)]
    pub(crate) fn open_count(&self) -> usize {
        service::lock(&self.state).live.len()
    }

    /// Current engine generation tracked by [`Connections`].
    #[cfg(test)]
    pub(crate) fn engine_generation(&self) -> u64 {
        service::lock(&self.state).machine.engine_gen()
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
        let (outbound, queue) = mpsc::unbounded_channel::<Outbound>();
        let io = tokio::spawn(Arc::clone(self).serve_socket(
            id,
            Socket::of(stream),
            queue,
            halt.clone(),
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
                halt,
                io: Some(io),
                shutdown,
                awaited: 0,
                peeked: Vec::new(),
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
        let (outbound, queue) = mpsc::unbounded_channel::<Outbound>();
        let io = tokio::spawn(Arc::clone(self).serve_socket(
            id,
            Socket::of(stream),
            queue,
            halt.clone(),
            conn.shutdown.clone(),
        ));
        conn.outbound = outbound;
        conn.halt = halt;
        conn.io = Some(io);
        Ok(())
    }

    /// Reads connection `id`'s socket into the machine and drives its handler calls, beside a
    /// writer that writes what the machine hands it, until the peer closes (the connection
    /// closes), the daemon shuts down, or a handover halts both. Returns the writes a halted
    /// writer had not written.
    async fn serve_socket(
        self: Arc<Self>,
        id: ConnId,
        socket: Socket,
        queue: mpsc::UnboundedReceiver<Outbound>,
        halt: CancellationToken,
        shutdown: CancellationToken,
    ) -> Vec<Write> {
        let writer =
            tokio::spawn(Arc::clone(&self).write_socket(id, socket.clone(), queue, halt.clone()));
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
                // finds bytes read and not reported.
                Ok(n) => self.on_socket_read(id, &buf[..n]).await,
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

    /// Writes each [`Write`] the machine hands connection `id`, reporting every system call's
    /// progress by consuming the write, until the connection closes or a handover halts it
    /// between two system calls. Returns the writes it had not written when halted: the one in
    /// progress with its remaining bytes, then those still queued.
    async fn write_socket(
        self: Arc<Self>,
        id: ConnId,
        socket: Socket,
        mut queue: mpsc::UnboundedReceiver<Outbound>,
        halt: CancellationToken,
    ) -> Vec<Write> {
        loop {
            let next = tokio::select! {
                biased;
                () = halt.cancelled() => return unwritten(None, queue),
                next = queue.recv() => next,
            };
            match next {
                None => return Vec::new(),
                Some(Outbound::Flush(done)) => {
                    let _ = done.send(());
                }
                Some(Outbound::Close) => {
                    let _ = rustix::net::shutdown(socket.as_fd(), rustix::net::Shutdown::Write);
                    return Vec::new();
                }
                Some(Outbound::Write(mut write)) => loop {
                    let ready = tokio::select! {
                        biased;
                        () = halt.cancelled() => return unwritten(Some(write), queue),
                        ready = socket.writable() => ready,
                    };
                    let wrote = match ready {
                        Ok(()) => socket.try_write(write.bytes()),
                        Err(error) => Err(error),
                    };
                    match wrote {
                        Ok(0) => {
                            self.report(id, write.failed());
                            return Vec::new();
                        }
                        Ok(count) => {
                            let (written, rest) = write.wrote(count);
                            self.report(id, written);
                            match rest {
                                Some(rest) => write = rest,
                                None => break,
                            }
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                        Err(_) => {
                            self.report(id, write.failed());
                            return Vec::new();
                        }
                    }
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

    async fn on_socket_read(self: &Arc<Self>, id: ConnId, bytes: &[u8]) {
        let max_buf = self.max_buffer_bytes.load(Ordering::Relaxed);
        let oversized = {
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
                    warn!(conn = id, "a dialed connection's unread bytes exceed the buffer; it closes");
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
                        bytes: payload_too_large_response(max_buf),
                    });
                }
                let _ = state.step(Input::Close { connection: id });
                true
            } else {
                let outputs = state.step(Input::Read {
                    connection: id,
                    bytes: bytes.to_vec(),
                });
                if let Some(fault) = refusal(&outputs) {
                    warn!(conn = id, %fault, "the connections machine refused received bytes");
                }
                false
            }
        };
        if !oversized {
            self.drive_accept(id).await;
        }
    }

    /// Hands `id`'s unread bytes to the byte consumer in a handler call the machine started (a
    /// `Call`) and carries the consumer's decision out only through the machine: the commit,
    /// the response and the close each take effect once it accepted them, and a decision it
    /// refused (an engine generation it no longer serves) leaves the bytes unread for the next
    /// call.
    async fn drive_accept(self: &Arc<Self>, id: ConnId) {
        loop {
            let (call, frame, consumer, abandon, _flight) = {
                let mut state = service::lock(&self.state);
                // A dialed connection's bytes are the package's to read, never a handler's.
                if !state.accept_open
                    || !state.live.get(&id).is_some_and(|conn| conn.dialed.is_none())
                {
                    return;
                }
                let len = state.machine.unread(id).len();
                // A frame that needs more bytes than are unread waits for them without a call,
                // as does one whose handler peeked every unread byte: a call would hand it none.
                let awaited = state.live.get(&id).map_or(0, |conn| conn.awaited);
                if len == 0 || len < awaited || len <= state.machine.peek_off(id) {
                    return;
                }
                // The consumer of the call's own generation: a consumer set later starts the
                // next generation, which refuses this call's decision.
                let Some(consumer) = state.consumer.clone() else {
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
                    return;
                };
                // The call's frame: what the handler peeked, as far as the call states it kept,
                // and the call's segment. It leaves the connection while the call is in flight
                // and returns only when the call answers that it needs more bytes.
                let mut frame = state
                    .live
                    .get_mut(&id)
                    .map(|conn| std::mem::take(&mut conn.peeked))
                    .unwrap_or_default();
                frame.truncate(call.peek_off());
                frame.extend_from_slice(call.bytes());
                state.accept_inflight += 1;
                let published = (state.accept_open, state.accept_inflight);
                let abandon = state.abandon.clone();
                drop(state);
                self.accept_gate.send_replace(published);
                (
                    call,
                    frame,
                    consumer,
                    abandon,
                    AcceptFlightGuard {
                        manager: Arc::clone(self),
                    },
                )
            };
            let generation = call.generation();

            let decided = tokio::select! {
                biased;
                () = abandon.cancelled() => None,
                decision = async {
                    match &consumer {
                        Consumer::Sync(f) => f(id, generation, &frame),
                        Consumer::Async(f) => f(id, generation, frame.clone()).await,
                    }
                } => Some(decision),
            };
            // An exec abandoned the call: it consumed nothing, and its bytes stay unread.
            let Some(decision) = decided else {
                self.need_more(call, frame);
                return;
            };

            // What the call decided replaces what the previous one awaited.
            let awaited = match decision {
                ByteDecision::NeedBytes { total } => total,
                _ => 0,
            };
            if let Some(conn) = service::lock(&self.state).live.get_mut(&id) {
                conn.awaited = awaited;
            }
            match decision {
                ByteDecision::NeedMore | ByteDecision::NeedBytes { .. } => {
                    self.need_more(call, frame);
                    return;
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
                        let state = service::lock(&self.state);
                        state.live.contains_key(&id) && !state.machine.unread(id).is_empty()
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
    /// peeked, and the connection keeps `frame`, which the next call's segment continues.
    fn need_more(&self, call: Call, frame: Vec<u8>) {
        let id = call.connection();
        let mut state = service::lock(&self.state);
        let outputs = state.step(call.need_more());
        if refusal(&outputs).is_none()
            && let Some(conn) = state.live.get_mut(&id)
        {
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
        generation: EngineGen,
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
fn unwritten(current: Option<Write>, mut queue: mpsc::UnboundedReceiver<Outbound>) -> Vec<Write> {
    let mut writes: Vec<Write> = current.into_iter().collect();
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
mod tests {
    use std::sync::atomic::AtomicUsize;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use super::*;
    use crate::config::AdminConfig;

    /// A consumer that answers every complete request (`\r\n\r\n`) with `body` and closes.
    fn answering(body: &'static str) -> ByteConsumer {
        Arc::new(move |_id, _generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            ByteDecision::Commit {
                consumed: end + 4,
                response: format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
                .into_bytes(),
                close_after: true,
            }
        })
    }

    /// Hands `manager`'s connections over as an exec does: the intake stopped, the handler calls
    /// settled, every reader and writer stopped.
    async fn hand_over(
        manager: &Arc<ConnectionManager>,
    ) -> (
        ConnectionsHandoff,
        HandoffFds,
        Held,
        AcceptDriveStop,
        AcceptStop,
    ) {
        let accepting = manager.stop_accepting().await;
        let driving = manager.stop_driving_accepts().await;
        let (handoff, fds, held) = manager.hand_over().await.unwrap();
        (handoff, fds, held, driving, accepting)
    }

    /// The previous image as `fexecve` leaves it: replaced without running a destructor, so the
    /// held connections are never given back to it.
    fn replaced(held: Held, driving: AcceptDriveStop, accepting: AcceptStop) {
        let _replaced = std::mem::ManuallyDrop::new((held, driving, accepting));
    }

    /// A socket pair whose kernel buffers hold far less than a large response, so its writer
    /// waits for the client part way through.
    fn narrow_pair() -> (UnixStream, UnixStream) {
        let (server, client) = UnixStream::pair().unwrap();
        rustix::net::sockopt::set_socket_send_buffer_size(&server, 16 * 1024).unwrap();
        rustix::net::sockopt::set_socket_recv_buffer_size(&client, 16 * 1024).unwrap();
        (server, client)
    }

    async fn read_all(client: &mut UnixStream) -> Vec<u8> {
        let mut bytes = Vec::new();
        tokio::time::timeout(Duration::from_secs(10), client.read_to_end(&mut bytes))
            .await
            .expect("the response ends")
            .unwrap();
        bytes
    }

    /// Loopback end-to-end test: raw HTTP/1.1 bytes arrive on a real TCP socket, cross the
    /// daemon's `ConnectionManager` and the `evoserve_core::Connections` machine, and receive a
    /// byte-stream response without Axum or in-daemon HTTP parsing.
    #[tokio::test]
    async fn tcp_loopback_roundtrips_through_the_connections_machine() {
        let listener = Listener::bind(&AdminConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..AdminConfig::default()
        })
        .await
        .unwrap();
        let addr = listener.endpoint().unwrap().to_string();

        let manager = ConnectionManager::new(64 * 1024);
        manager.set_consumer(Consumer::Sync(answering("ok")));

        let shutdown = CancellationToken::new();
        let server = tokio::spawn(Arc::clone(&manager).serve(listener, shutdown.clone()));

        let mut client = TcpStream::connect(&addr).await.unwrap();
        // Send fragmented request across two writes to exercise `NeedMore` -> `Commit`.
        client.write_all(b"GET /health HTTP/1.1\r\n").await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        client.write_all(b"host: localhost\r\n\r\n").await.unwrap();

        let mut resp = Vec::new();
        client.read_to_end(&mut resp).await.unwrap();
        assert_eq!(
            String::from_utf8(resp).unwrap(),
            "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
        );

        shutdown.cancel();
        server.await.unwrap().unwrap();
    }

    /// Bytes a client sends while an exec's handover holds its connection (the old image's
    /// reader stopped, the next image not yet reading) reach the next image's handler exactly
    /// once, after the bytes received before the handover, which travel in the handover.
    #[tokio::test]
    async fn bytes_arriving_during_a_handover_are_delivered_once_after_resume() {
        let (server_sock, mut client) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        // The first image's handler always needs more: the request is not complete before the
        // handover.
        manager.set_consumer(Consumer::Sync(Arc::new(|_id, _generation, _bytes| {
            ByteDecision::NeedMore
        })));
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        client
            .write_all(b"POST /v1/chat HTTP/1.1\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;

        let (handoff, fds, held, driving, accepting) = hand_over(&manager).await;
        // The handover holds the connection: these bytes wait in the socket.
        client.write_all(b"host: x\r\n\r\n").await.unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        shutdown.cancel();
        replaced(held, driving, accepting);

        let committed = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&committed);
        let next = CancellationToken::new();
        let resumed = ConnectionManager::resume(handoff, fds, next.clone()).unwrap();
        resumed.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            service::lock(&seen).push(bytes[..end + 4].to_vec());
            ByteDecision::Commit {
                consumed: end + 4,
                response: b"HTTP/1.1 204 No Content\r\nconnection: close\r\n\r\n".to_vec(),
                close_after: true,
            }
        })));

        let response = read_all(&mut client).await;
        assert!(response.starts_with(b"HTTP/1.1 204"));
        assert_eq!(
            *service::lock(&committed),
            vec![b"POST /v1/chat HTTP/1.1\r\nhost: x\r\n\r\n".to_vec()]
        );
        next.cancel();
    }

    /// A response larger than the socket's buffer, to a client that reads only after the exec,
    /// reaches it exactly once: the old image's writer stopped between two writes having
    /// reported what it wrote, and the next image writes the rest from there.
    #[tokio::test]
    async fn a_response_written_across_a_handover_reaches_the_client_once() {
        let body: Vec<u8> = (0..(1 << 20)).map(|i| (i % 251) as u8).collect();
        let (server_sock, mut client) = narrow_pair();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        let response = body.clone();
        manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            ByteDecision::Commit {
                consumed: end + 4,
                response: response.clone(),
                close_after: false,
            }
        })));
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        client
            .write_all(b"GET /large HTTP/1.1\r\n\r\n")
            .await
            .unwrap();
        // The writer fills the socket's buffer and waits for the client, which does not read.
        tokio::time::sleep(Duration::from_millis(100)).await;

        let (handoff, fds, held, driving, accepting) = hand_over(&manager).await;
        let carried = handoff.connections[0].tx_write_pos;
        assert!(
            carried > 0 && carried < body.len(),
            "carried {carried} bytes"
        );
        shutdown.cancel();
        replaced(held, driving, accepting);

        let next = CancellationToken::new();
        let resumed = ConnectionManager::resume(handoff, fds, next.clone()).unwrap();
        let mut received = vec![0_u8; body.len()];
        tokio::time::timeout(Duration::from_secs(10), client.read_exact(&mut received))
            .await
            .expect("the response ends")
            .unwrap();
        assert!(received == body, "the response arrived altered");
        resumed.close_connection(1);
        let mut rest = Vec::new();
        client.read_to_end(&mut rest).await.unwrap();
        assert!(rest.is_empty(), "{} bytes arrived twice", rest.len());
        next.cancel();
    }

    /// An exec that fails after the handover gives the connections back to this image: the bytes
    /// that waited in the socket meanwhile are read and answered, a response written in part
    /// before the handover is finished from where it stopped, and the listeners accept again.
    #[tokio::test]
    async fn a_failed_handover_resumes_serving() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("client.sock");
        let listener = Listener::bind_over(&sock_path, 0o600).unwrap();
        let manager = ConnectionManager::new(64 * 1024);
        manager.set_consumer(Consumer::Sync(answering("served")));
        let shutdown = CancellationToken::new();
        let server = tokio::spawn(Arc::clone(&manager).serve(listener, shutdown.clone()));

        let mut client = UnixStream::connect(&sock_path).await.unwrap();
        client.write_all(b"GET / HTTP/1.1\r\n").await.unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;

        let (_handoff, _fds, held, driving, accepting) = hand_over(&manager).await;
        client.write_all(b"\r\n").await.unwrap();
        // The exec did not happen: what it held is given back, in the order it was taken.
        drop(held);
        drop(driving);
        drop(accepting);

        let response = read_all(&mut client).await;
        assert!(
            String::from_utf8_lossy(&response).ends_with("served"),
            "unexpected response: {}",
            String::from_utf8_lossy(&response)
        );

        let mut later = UnixStream::connect(&sock_path).await.unwrap();
        later.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
        let response = read_all(&mut later).await;
        assert!(String::from_utf8_lossy(&response).ends_with("served"));
        shutdown.cancel();
        server.await.unwrap().unwrap();
    }

    /// A response the writer had written in part when a failed exec's handover stopped it is
    /// finished from where it stopped, once.
    #[tokio::test]
    async fn a_failed_handover_finishes_a_response_from_where_it_stopped() {
        let body: Vec<u8> = (0..(1 << 20)).map(|i| (i % 241) as u8).collect();
        let (server_sock, mut client) = narrow_pair();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        let response = body.clone();
        manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            ByteDecision::Commit {
                consumed: end + 4,
                response: response.clone(),
                close_after: true,
            }
        })));
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        client
            .write_all(b"GET /large HTTP/1.1\r\n\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;

        let (_handoff, _fds, held, driving, accepting) = hand_over(&manager).await;
        drop(held);
        drop(driving);
        drop(accepting);

        let received = read_all(&mut client).await;
        assert_eq!(received.len(), body.len());
        assert!(received == body, "the response arrived altered");
        shutdown.cancel();
    }

    /// A client that connects while an exec's handover holds the accept loops waits in the
    /// listener's backlog, neither refused nor reset, and is served once the listener accepts
    /// again (here this image's, as when an exec does not happen; across an exec the next
    /// image's, which inherits the listener).
    #[tokio::test]
    async fn a_client_connecting_while_accepting_is_stopped_waits_and_is_served() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("client.sock");
        let listener = Listener::bind_over(&sock_path, 0o600).unwrap();

        let manager = ConnectionManager::new(64 * 1024);
        manager.set_consumer(Consumer::Sync(answering("served")));
        let shutdown = CancellationToken::new();
        let server = tokio::spawn(Arc::clone(&manager).serve(listener, shutdown.clone()));

        let stopped = manager.stop_accepting().await;
        let mut client = UnixStream::connect(&sock_path).await.unwrap();
        client.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
        let mut first = [0_u8; 1];
        let early = tokio::time::timeout(Duration::from_millis(200), client.read(&mut first));
        assert!(
            early.await.is_err(),
            "a client was answered while accepting was stopped"
        );

        drop(stopped);
        let response = read_all(&mut client).await;
        assert!(
            String::from_utf8_lossy(&response).ends_with("served"),
            "unexpected response: {}",
            String::from_utf8_lossy(&response)
        );
        shutdown.cancel();
        server.await.unwrap().unwrap();
    }

    /// A streamed response starts only once the machine committed its request bytes, after its
    /// head: its chunks follow the head.
    #[tokio::test]
    async fn admin_listener_and_streaming_response_deliver_chunks_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("admin.sock");
        let admin_listener = Listener::bind_over(&sock_path, 0o600).unwrap();

        let manager = ConnectionManager::new(64 * 1024);
        let mgr_weak = Arc::downgrade(&manager);
        manager.set_consumer(Consumer::Sync(Arc::new(move |id, generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            let Some(mgr) = mgr_weak.upgrade() else {
                return ByteDecision::NeedMore;
            };
            assert_eq!(mgr.listener_of(id), Some(ADMIN_LISTENER));
            ByteDecision::Stream {
                consumed: end + 4,
                initial: b"HTTP/1.1 200 OK\r\n\r\nhead\n".to_vec(),
                start: Box::new(move |delivered| {
                    assert_eq!(delivered.connection(), id);
                    tokio::spawn(async move {
                        mgr.respond(id, generation, b"chunk-1\n".to_vec()).unwrap();
                        mgr.respond(id, generation, b"chunk-2\n".to_vec()).unwrap();
                        mgr.close_connection(id);
                    });
                }),
            }
        })));

        let shutdown = CancellationToken::new();
        let server = tokio::spawn(Arc::clone(&manager).serve_on(
            ADMIN_LISTENER,
            admin_listener,
            shutdown.clone(),
        ));

        let mut client = UnixStream::connect(&sock_path).await.unwrap();
        client
            .write_all(b"POST /admin/query HTTP/1.1\r\nhost: admin\r\n\r\n")
            .await
            .unwrap();
        let resp = read_all(&mut client).await;
        assert_eq!(
            String::from_utf8(resp).unwrap(),
            "HTTP/1.1 200 OK\r\n\r\nhead\nchunk-1\nchunk-2\n"
        );

        shutdown.cancel();
        server.await.unwrap().unwrap();
    }

    /// A commit the machine refuses (the engine generation changed while the handler ran) has no
    /// effect: the stream it decided does not start, its head is not written, and the request
    /// bytes stay unread for the call under the new generation, which streams the response once.
    #[tokio::test]
    async fn a_refused_commit_starts_no_stream() {
        let (server_sock, mut client) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(AtomicUsize::new(0));
        let mgr_weak = Arc::downgrade(&manager);
        let (counted, starts) = (Arc::clone(&calls), Arc::clone(&started));
        manager.set_consumer(Consumer::Sync(Arc::new(move |id, generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            let Some(mgr) = mgr_weak.upgrade() else {
                return ByteDecision::NeedMore;
            };
            if counted.fetch_add(1, Ordering::SeqCst) == 0 {
                // The engine that ran this call is replaced before it answers.
                mgr.restart_engine();
            }
            let starts = Arc::clone(&starts);
            ByteDecision::Stream {
                consumed: end + 4,
                initial: format!("HTTP/1.1 200 OK\r\n\r\ngeneration {generation}\n").into_bytes(),
                start: Box::new(move |_delivered| {
                    starts.fetch_add(1, Ordering::SeqCst);
                    mgr.close_connection(id);
                }),
            }
        })));
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        client
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n")
            .await
            .unwrap();

        // The response is the call's under the generation that replaced the first call's.
        let resp = read_all(&mut client).await;
        assert_eq!(
            String::from_utf8(resp).unwrap(),
            format!(
                "HTTP/1.1 200 OK\r\n\r\ngeneration {}\n",
                manager.engine_generation()
            )
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(started.load(Ordering::SeqCst), 1);
        shutdown.cancel();
    }

    #[tokio::test]
    async fn oversized_inbound_payload_receives_413_and_closes_connection() {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(128);
        manager.set_consumer(Consumer::Sync(Arc::new(|_id, _gen, _bytes| {
            ByteDecision::NeedMore
        })));
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();

        let body = "x".repeat(256);
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client_sock.write_all(req.as_bytes()).await.unwrap();

        let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
        assert!(
            text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "expected 413 response, got:\n{text}"
        );
        assert!(text.contains("connection: close"), "{text}");
        assert!(text.contains("payload_too_large"), "{text}");
        assert_eq!(manager.open_count(), 0);
        shutdown.cancel();
    }

    /// A body that arrives in many reads is handed to the consumer once it is whole: a call that
    /// states the bytes its frame awaits (`NeedBytes`, as the engine's HTTP framing states a
    /// declared body's end) is not followed by another until they are buffered, so the bytes
    /// the consumer is handed stay linear in the request's size, not quadratic.
    #[tokio::test]
    async fn a_fragmented_body_is_handed_over_once_it_is_whole() {
        let body = "x".repeat(64 * 1024);
        let request = format!(
            "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let whole = request.len();
        let handed = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        let (counted, called) = (Arc::clone(&handed), Arc::clone(&calls));
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(1 << 20);
        manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
            counted.fetch_add(bytes.len(), Ordering::SeqCst);
            called.fetch_add(1, Ordering::SeqCst);
            let Some(head) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            if bytes.len() < whole {
                return ByteDecision::NeedBytes { total: whole };
            }
            assert!(head < whole);
            ByteDecision::Commit {
                consumed: whole,
                response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                    .to_vec(),
                close_after: true,
            }
        })));
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();

        // The head first, then the body a kibibyte at a time, each written before the next.
        let (head, rest) = request.split_at(whole - body.len());
        client_sock.write_all(head.as_bytes()).await.unwrap();
        for piece in rest.as_bytes().chunks(1024) {
            client_sock.write_all(piece).await.unwrap();
            client_sock.flush().await.unwrap();
            tokio::task::yield_now().await;
        }
        let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");

        // The head's call, at most one more for a read that split the head, and the whole
        // request's: never one a read.
        let calls = calls.load(Ordering::SeqCst);
        assert!(calls <= 3, "{calls} calls");
        let handed = handed.load(Ordering::SeqCst);
        assert!(
            handed <= 2 * whole,
            "{handed} bytes handed for a request of {whole}"
        );
        shutdown.cancel();
    }

    /// A request whose bytes arrive one a read, as a chunked body of tiny chunks does, reaches
    /// its consumer as the connection's unread bytes on every call although the machine hands
    /// each call only the segment its handler has not peeked, and no call is made without a
    /// byte the consumer was not handed before.
    #[tokio::test]
    async fn a_request_read_a_byte_at_a_time_is_handed_whole_on_every_call() {
        let request = b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n0\r\n\r\n";
        let frames = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let seen = Arc::clone(&frames);
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(1 << 20);
        manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
            service::lock(&seen).push(bytes.to_vec());
            if !bytes.ends_with(b"0\r\n\r\n") {
                return ByteDecision::NeedMore;
            }
            ByteDecision::Commit {
                consumed: bytes.len(),
                response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                    .to_vec(),
                close_after: true,
            }
        })));
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();

        for byte in request {
            client_sock.write_all(&[*byte]).await.unwrap();
            client_sock.flush().await.unwrap();
            tokio::task::yield_now().await;
        }
        let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");

        // Every frame is the request's prefix of its length, each longer than the one before.
        let frames = service::lock(&frames).clone();
        assert_eq!(frames.last().map(Vec::as_slice), Some(&request[..]));
        let mut handed = 0;
        for frame in &frames {
            assert_eq!(frame.as_slice(), &request[..frame.len()]);
            assert!(frame.len() > handed, "a call handed no new byte");
            handed = frame.len();
        }
        shutdown.cancel();
    }

    /// The unread buffer, sized by the route policy (`proto::config::request_buffer_bytes`),
    /// holds a video submission's body past `max_request_body` for its handler, which reads it
    /// whole; a request past the largest route's limit is refused with 413 before any handler.
    #[tokio::test]
    async fn the_buffer_holds_the_video_routes_media_allowance() {
        let server = proto::config::ServerConfig {
            max_request_head: 64,
            max_request_body: 128,
            ..proto::config::ServerConfig::default()
        };
        let media = proto::config::MediaConfig {
            max_request_bytes: Some(300),
            ..proto::config::MediaConfig::default()
        };
        let ceiling = proto::config::request_buffer_bytes(&server, &media);
        let body = "x".repeat(500);
        let request = format!(
            "POST /v1/videos/sync HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        assert!(request.len() > server.max_request_body + server.max_request_head);
        assert!(request.len() < ceiling);

        // The consumer answers once the whole declared body is unread, as the engine's framing
        // does; until then it needs more.
        let whole = request.len();
        let seen = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&seen);
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(ceiling);
        manager.set_consumer(Consumer::Sync(Arc::new(move |_id, _generation, bytes| {
            observed.fetch_max(bytes.len(), Ordering::SeqCst);
            if bytes.len() < whole {
                return ByteDecision::NeedMore;
            }
            ByteDecision::Commit {
                consumed: whole,
                response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                    .to_vec(),
                close_after: true,
            }
        })));
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        // The body arrives in fragments, so the buffer grows past the general limit first.
        for piece in request.as_bytes().chunks(100) {
            client_sock.write_all(piece).await.unwrap();
            client_sock.flush().await.unwrap();
        }
        let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
        assert_eq!(seen.load(Ordering::SeqCst), whole);

        // Past the ceiling, the daemon refuses before a handler decides.
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        let past = "x".repeat(ceiling);
        client_sock
            .write_all(format!("POST /v1/videos/sync HTTP/1.1\r\n\r\n{past}").as_bytes())
            .await
            .unwrap();
        let text = String::from_utf8(read_all(&mut client_sock).await).unwrap();
        assert!(
            text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "{text}"
        );
        shutdown.cancel();
    }

    #[tokio::test]
    async fn exec_handoff_with_only_closed_connections_does_not_reuse_closed_conn_ids() {
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        manager.set_consumer(Consumer::Sync(answering("ok")));

        // Open and close a connection before `exec`, leaving zero live connections at handoff.
        {
            let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
            manager
                .accept_stream_on(ADMIN_LISTENER, Either::Right(server_sock), shutdown.clone())
                .unwrap();
            client_sock
                .write_all(b"POST /admin/query HTTP/1.1\r\nhost: admin\r\n\r\n")
                .await
                .unwrap();
            let resp = read_all(&mut client_sock).await;
            assert!(String::from_utf8_lossy(&resp).ends_with("ok"));
        }
        assert_eq!(manager.open_count(), 0);

        let (handoff, fds, held, driving, accepting) = hand_over(&manager).await;
        shutdown.cancel();
        replaced(held, driving, accepting);
        assert!(handoff.connections.is_empty());
        assert!(handoff.next_id > 1);

        let next_shutdown = CancellationToken::new();
        let resumed = ConnectionManager::resume(handoff, fds, next_shutdown.clone()).unwrap();
        resumed.set_consumer(Consumer::Sync(answering("ok")));
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        resumed
            .accept_stream_on(
                ADMIN_LISTENER,
                Either::Right(server_sock),
                next_shutdown.clone(),
            )
            .unwrap();
        client_sock
            .write_all(b"POST /admin/query HTTP/1.1\r\nhost: admin\r\n\r\n")
            .await
            .unwrap();
        let resp = read_all(&mut client_sock).await;
        assert!(String::from_utf8_lossy(&resp).ends_with("ok"));
        next_shutdown.cancel();
    }

    #[tokio::test]
    async fn handoff_omits_duplicate_rx_tx_bytes() {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        // No consumer is set, so the request stays unread until the next image's.
        let manager = ConnectionManager::new(64 * 1024);
        let conn_id = manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        let payload = b"GET /health HTTP/1.1\r\nhost: local\r\n\r\n";
        client_sock.write_all(payload).await.unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;

        let (handoff, fds, held, driving, accepting) = hand_over(&manager).await;
        shutdown.cancel();
        replaced(held, driving, accepting);
        let rec = handoff.machine.connections.get(&conn_id).unwrap();
        assert!(
            rec.rx_buf.is_empty(),
            "handoff snapshot must not duplicate rx_memfd bytes"
        );
        assert!(
            rec.tx_buf.is_empty(),
            "handoff snapshot must not duplicate tx_memfd bytes"
        );
        assert_eq!(handoff.connections[0].rx_write_pos, payload.len());

        // Resume with an async consumer and verify buffered rx bytes are rehydrated from memfd.
        let next_shutdown = CancellationToken::new();
        let resumed = ConnectionManager::resume(handoff, fds, next_shutdown.clone()).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        resumed.set_consumer(Consumer::Async(Arc::new(move |_id, _gen, bytes| {
            let seen_clone = Arc::clone(&seen_clone);
            Box::pin(async move {
                *service::lock(&seen_clone) = bytes.clone();
                ByteDecision::Commit {
                    consumed: bytes.len(),
                    response:
                        b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\nconnection: close\r\n\r\nasync"
                            .to_vec(),
                    close_after: true,
                }
            })
        })));

        let resp = read_all(&mut client_sock).await;
        assert_eq!(*service::lock(&seen), payload);
        assert!(String::from_utf8_lossy(&resp).ends_with("async"));
        next_shutdown.cancel();
    }
}
