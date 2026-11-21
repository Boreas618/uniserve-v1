//! OS connection backend over [`uniserve_core::connections::Connections`].
//!
//! The daemon owns TCP/Unix listening sockets, accepted connection file descriptors, and
//! anonymous shared-memory buffers (`ShmBuffer`), and drives every lifecycle transition through
//! the verified pure-Rust [`Connections`] state machine. Protocol parsing (HTTP/1.1, OpenAI,
//! SQL, Dynamo, OTLP, Prometheus) lives outside the daemon in wasm packages (`packages/*`); the
//! daemon never parses HTTP or runs package code.

pub mod command;
pub(crate) mod listener;
pub(crate) mod ready;
pub(crate) mod shm;

use std::collections::BTreeMap;
use std::io;
use std::os::fd::{AsFd as _, OwnedFd};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::{mpsc, watch};
use tokio_util::either::Either;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use uniserve_core::Machine as _;
use uniserve_core::connections::{
    ConnId, Connections, HandoffSnapshot, Input, ListenerId, Output,
};

use self::listener::Listener;
use self::shm::ShmBuffer;

/// Listener slot registered in [`Connections`] for the daemon's client socket.
pub(crate) const CLIENT_LISTENER: ListenerId = 0;

/// Listener slot registered in [`Connections`] for the daemon's admin Unix socket.
pub(crate) const ADMIN_LISTENER: ListenerId = 1;

/// Inherited `(socket_fd, rx_memfd, tx_memfd)` triples passed across daemon `exec`.
pub(crate) type HandoffFds = Vec<(OwnedFd, OwnedFd, OwnedFd)>;

/// Feeds one input into [`Connections`] and drains all emitted outputs.
fn step(machine: &mut Connections, input: Input) -> Vec<Output> {
    machine.take(input);
    let mut outputs = Vec::new();
    while let Some(output) = machine.next() {
        outputs.push(output);
    }
    outputs
}

/// Log targets of the daemon's OS connection layer (`--log-level-http`).
pub const LOG_TARGETS: &[&str] = &["daemon::connections"];

/// Synchronous callback supplied by a byte-stream consumer (for example a test harness) to react
/// to newly arrived bytes on a connection.
pub(crate) type ByteConsumer =
    Arc<dyn Fn(ConnId, u64, &[u8]) -> ByteDecision + Send + Sync + 'static>;

/// Asynchronous callback supplied by a byte-stream consumer (such as the daemon's engine
/// `HandleBytes` bridge) so socket readers await engine RPCs directly without `block_in_place`.
pub(crate) type AsyncByteConsumer =
    Arc<dyn Fn(ConnId, u64, Vec<u8>) -> BoxFuture<'static, ByteDecision> + Send + Sync + 'static>;

#[derive(Clone)]
enum Consumer {
    Sync(ByteConsumer),
    Async(AsyncByteConsumer),
}

/// What a byte consumer decides after inspecting unread bytes in a connection's shared-memory
/// buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ByteDecision {
    /// Need more bytes before a complete frame/request is present.
    NeedMore,
    /// Consumed `consumed` bytes and produced `response` bytes to write back on the socket.
    Commit {
        consumed: usize,
        response: Vec<u8>,
        close_after: bool,
    },
    /// Consumed `consumed` bytes, optionally wrote `initial` bytes, and left the connection open
    /// so an async responder task can stream subsequent chunks via
    /// [`ConnectionManager::send_response`] and finish with [`ConnectionManager::close_connection`].
    Stream { consumed: usize, initial: Vec<u8> },
    /// Protocol framing error: write optional bytes and close the connection.
    Close { response: Vec<u8> },
}

/// One preserved connection crossing an in-place daemon `exec`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ConnectionRecord {
    pub(crate) id: ConnId,
    #[serde(default)]
    pub(crate) listener: ListenerId,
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

/// Per-connection OS state paired with its entry in [`Connections`].
struct LiveConnection {
    listener: ListenerId,
    unix: bool,
    fd: OwnedFd,
    rx: ShmBuffer,
    tx: ShmBuffer,
    outbound: mpsc::UnboundedSender<Outbound>,
    /// Monotonic sequence incremented after every `AcceptCommit` + initial response enqueue so
    /// spawned streaming tasks never write chunks ahead of the HTTP response head.
    commit_tx: watch::Sender<u64>,
}

enum Outbound {
    Write(Vec<u8>),
    Flush(tokio::sync::oneshot::Sender<()>),
    Close,
}

/// Daemon-side connection manager backing [`Connections`] with OS sockets and `memfd` buffers.
pub(crate) struct ConnectionManager {
    state: Mutex<ManagerState>,
    consumer: Mutex<Option<Consumer>>,
    max_buffer_bytes: AtomicUsize,
    /// The listeners' intake as the machine states it after its last step, `(open, taking)`
    /// (`Connections::intake_open`, `Connections::taking`): what wakes the accept loops when an
    /// exec stops or resumes the intake, and an exec's stop once every granted take settled.
    intake: watch::Sender<(bool, u64)>,
    /// Tracks whether `drive_accept` may initiate new `AcceptStart` cycles and how many
    /// `drive_accept` iterations are currently in flight (`(accept_open, accept_inflight)`).
    /// Stopped and drained before daemon `exec` so `Connections::accept_flight` is empty across
    /// handoff and every accepted compute request is registered before `ActiveStreams::pause_all`.
    accept_gate: watch::Sender<(bool, usize)>,
}

/// A take of one connection from a listener's backlog that the machine granted
/// ([`Input::Take`]): the accept loop takes a connection only while it holds one, and settles it
/// with the connection's registration ([`ConnectionManager::register`]) or, dropped unused,
/// with [`Input::Untake`].
pub(crate) struct Take {
    manager: Arc<ConnectionManager>,
    listener: ListenerId,
    settled: bool,
}

impl Drop for Take {
    fn drop(&mut self) {
        if !self.settled {
            self.manager.step_intake(Input::Untake {
                listener: self.listener,
            });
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

struct ManagerState {
    machine: Connections,
    live: BTreeMap<ConnId, LiveConnection>,
    next_id: u64,
    accept_open: bool,
    accept_inflight: usize,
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
    /// Creates a new connection manager with an empty [`Connections`] state machine.
    pub(crate) fn new(max_buffer_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine: Connections::new([CLIENT_LISTENER, ADMIN_LISTENER]),
                live: BTreeMap::new(),
                next_id: 1,
                accept_open: true,
                accept_inflight: 0,
            }),
            consumer: Mutex::new(None),
            max_buffer_bytes: AtomicUsize::new(max_buffer_bytes),
            intake: watch::Sender::new((true, 0)),
            accept_gate: watch::Sender::new((true, 0)),
        })
    }

    /// Restores a connection manager across `exec` from `handoff` and its inherited descriptors
    /// (`[socket_fd, rx_memfd, tx_memfd]` per connection in `handoff.connections` order),
    /// hydrating `Connections` buffers from the kernel memfds (so the handoff file carries zero
    /// duplicate payload bytes), driving `DaemonExecFinish`, and resuming socket I/O tasks under
    /// `shutdown`.
    pub(crate) fn resume(
        mut handoff: ConnectionsHandoff,
        fds: Vec<(OwnedFd, OwnedFd, OwnedFd)>,
        consumer: Option<ByteConsumer>,
        shutdown: CancellationToken,
    ) -> anyhow::Result<Arc<Self>> {
        let max_live_id = handoff
            .connections
            .iter()
            .map(|c| c.id)
            .max()
            .unwrap_or(0);
        let max_machine_id = handoff
            .machine
            .connections
            .keys()
            .copied()
            .max()
            .unwrap_or(0);
        let next_id = handoff
            .next_id
            .max(max_live_id.saturating_add(1))
            .max(max_machine_id.saturating_add(1))
            .max(1);

        // Reconstruct each connection's memfds first and hydrate `HandoffSnapshot`'s empty
        // `rx_buf`/`tx_buf` from those memfds before restoring `Connections`. `DaemonExecFinish`
        // then emits `Output::Write` exactly once for any pending `tx_buf`.
        let mut prepared = Vec::with_capacity(handoff.connections.len());
        for (record, (socket_fd, rx_fd, tx_fd)) in handoff.connections.into_iter().zip(fds) {
            let mut rx = ShmBuffer::from_fd(rx_fd, record.rx_read_pos, record.rx_write_pos)?;
            let mut tx = ShmBuffer::from_fd(tx_fd, record.tx_read_pos, record.tx_write_pos)?;
            if let Some(entry) = handoff.machine.connections.get_mut(&record.id) {
                if entry.rx_buf.is_empty() && rx.readable_len() > 0 {
                    entry.rx_buf = rx.peek_all()?;
                }
                if entry.tx_buf.is_empty() && tx.readable_len() > 0 {
                    entry.tx_buf = tx.peek_all()?;
                }
            }
            // Clear the tx memfd cursor now that `Connections` owns pending outbound bytes;
            // hot-path writes stay in RAM and only spill to `tx` on the next `hand_over()`.
            let tx_len = tx.readable_len();
            tx.consume(tx_len);
            let stream = stream_from_fd(socket_fd.try_clone()?, record.unix)?;
            prepared.push((record, socket_fd, rx, tx, stream));
        }

        let mut machine = Connections::restore(handoff.machine);
        let outputs = step(&mut machine, Input::DaemonExecFinish);
        let intake = (machine.intake_open(), machine.taking());
        let default_limit = proto::config::REQUEST_BODY_BYTES
            .saturating_add(proto::config::REQUEST_HEAD_BYTES);
        let manager = Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine,
                live: BTreeMap::new(),
                next_id,
                accept_open: true,
                accept_inflight: 0,
            }),
            consumer: Mutex::new(consumer.map(Consumer::Sync)),
            max_buffer_bytes: AtomicUsize::new(default_limit),
            intake: watch::Sender::new(intake),
            accept_gate: watch::Sender::new((true, 0)),
        });

        for (record, socket_fd, rx, tx, stream) in prepared {
            manager.attach_live(
                record.id,
                record.listener,
                record.unix,
                socket_fd,
                rx,
                tx,
                stream,
                shutdown.clone(),
            );
        }
        manager.apply_outputs(outputs);
        Ok(manager)
    }

    /// Updates the maximum unread receive buffer size enforced per connection.
    pub(crate) fn set_max_buffer_bytes(&self, max_buffer_bytes: usize) {
        self.max_buffer_bytes
            .store(max_buffer_bytes, Ordering::Relaxed);
    }

    /// Returns whether a byte-stream consumer is currently installed.
    pub(crate) fn has_consumer(&self) -> bool {
        service::lock(&self.consumer).is_some()
    }

    /// Installs or replaces a synchronous byte-stream consumer.
    pub(crate) fn set_consumer(&self, consumer: Option<ByteConsumer>) {
        *service::lock(&self.consumer) = consumer.map(Consumer::Sync);
    }

    /// Installs or replaces an asynchronous byte-stream consumer awaited directly inside each
    /// connection's reader task without `tokio::task::block_in_place`.
    pub(crate) fn set_async_consumer(&self, consumer: Option<AsyncByteConsumer>) {
        *service::lock(&self.consumer) = consumer.map(Consumer::Async);
    }

    /// Returns which listener accepted `id`, if `id` is currently live.
    pub(crate) fn listener_of(&self, id: ConnId) -> Option<ListenerId> {
        service::lock(&self.state).live.get(&id).map(|c| c.listener)
    }

    /// Current commit sequence of `id`, used with [`Self::wait_commit_after`] by spawned
    /// streaming tasks to ensure `ByteDecision::Stream`'s initial head is enqueued first.
    pub(crate) fn commit_seq(&self, id: ConnId) -> Option<u64> {
        service::lock(&self.state)
            .live
            .get(&id)
            .map(|c| *c.commit_tx.borrow())
    }

    /// Waits until `id`'s commit sequence advances past `seq` (meaning `drive_accept` has
    /// committed `ByteDecision::Stream` and enqueued its initial bytes), or `id` closes.
    pub(crate) async fn wait_commit_after(&self, id: ConnId, seq: u64) {
        let mut rx = {
            let state = service::lock(&self.state);
            let Some(conn) = state.live.get(&id) else {
                return;
            };
            if *conn.commit_tx.borrow() > seq {
                return;
            }
            conn.commit_tx.subscribe()
        };
        while *rx.borrow_and_update() <= seq {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }

    /// Resolves once connection `id` is closed and removed from the live table.
    pub(crate) async fn wait_closed(&self, id: ConnId) {
        let mut rx = {
            let state = service::lock(&self.state);
            let Some(conn) = state.live.get(&id) else {
                return;
            };
            conn.commit_tx.subscribe()
        };
        while rx.changed().await.is_ok() {}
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
    /// from the listener's backlog only under a take the machine granted ([`Input::Take`]), and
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
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
            }
        }
    }

    /// A take of one connection from `listener`'s backlog, when the machine grants it
    /// ([`Input::Take`]); `None` while an exec stops the intake.
    pub(crate) fn take(self: &Arc<Self>, listener: ListenerId) -> Option<Take> {
        let granted = self.step_intake(Input::Take { listener });
        granted.then(|| Take {
            manager: Arc::clone(self),
            listener,
            settled: false,
        })
    }

    /// Steps the machine's intake with `input` and publishes the intake it then states; whether
    /// the machine took the input (no fault).
    fn step_intake(&self, input: Input) -> bool {
        let mut state = service::lock(&self.state);
        let outputs = step(&mut state.machine, input);
        let intake = (state.machine.intake_open(), state.machine.taking());
        drop(state);
        self.intake.send_replace(intake);
        !outputs
            .iter()
            .any(|output| matches!(output, Output::Fault(_)))
    }

    /// Registers one already-accepted TCP or Unix stream under [`CLIENT_LISTENER`] in
    /// [`Connections`] with shared-memory rx/tx buffers and spawns its reader/writer tasks.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "delegates to accept_stream_on for CLIENT_LISTENER")
    )]
    pub(crate) fn accept_stream(
        self: &Arc<Self>,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
        self.accept_stream_on(CLIENT_LISTENER, stream, shutdown)
    }

    /// Registers one already-connected TCP or Unix stream under `listener_id` in [`Connections`]
    /// with shared-memory rx/tx buffers and spawns its reader/writer tasks, under a take the
    /// machine grants it first; refused while an exec stops the intake.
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

    /// Registers `stream`, the connection taken under `take`, in [`Connections`] with shared-memory
    /// rx/tx buffers and spawns its reader/writer tasks: its `Accept` settles the take.
    pub(crate) fn register(
        self: &Arc<Self>,
        mut take: Take,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
        let listener_id = take.listener;
        let (unix, fd) = match &stream {
            Either::Left(tcp) => (false, tcp.as_fd().try_clone_to_owned()?),
            Either::Right(uds) => (true, uds.as_fd().try_clone_to_owned()?),
        };
        let rx = ShmBuffer::new(ShmBuffer::INITIAL_CAPACITY)?;
        let tx = ShmBuffer::new(ShmBuffer::INITIAL_CAPACITY)?;
        let (id, outputs) = {
            let mut state = service::lock(&self.state);
            let id: ConnId = state.next_id;
            state.next_id = state.next_id.saturating_add(1);
            let outputs = step(
                &mut state.machine,
                Input::Accept {
                    listener: listener_id,
                    connection: id,
                },
            );
            take.settled = true;
            let intake = (state.machine.intake_open(), state.machine.taking());
            self.intake.send_replace(intake);
            (id, outputs)
        };
        for output in &outputs {
            if let Output::Fault(fault) = output {
                warn!(conn = id, listener = listener_id, ?fault, "Connections::Accept faulted");
            }
        }
        self.attach_live(id, listener_id, unix, fd, rx, tx, stream, shutdown);
        self.apply_outputs(outputs);
        Ok(id)
    }

    /// Returns whether connection `id` is still live.
    pub(crate) fn is_live(&self, id: ConnId) -> bool {
        service::lock(&self.state).live.contains_key(&id)
    }

    /// Snapshots the currently unread bytes buffered on `id` (used when retrying `HandleBytes`
    /// after a mid-call engine switch without cloning the input on the happy path).
    pub(crate) fn unread_bytes(&self, id: ConnId) -> Vec<u8> {
        service::lock(&self.state).machine.unread(id).to_vec()
    }

    /// Appends outbound response `bytes` to `id`'s send buffer under the current live engine
    /// generation (reattaching the engine in [`Connections`] first if a serving engine has already
    /// recovered ahead of the status watcher) so streaming chunks are never dropped across an
    /// engine switch or trial rollback. Returns `false` if `id` has already closed.
    pub(crate) fn send_response_current(&self, id: ConnId, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() {
            return self.is_live(id);
        }
        let (live, outputs) = {
            let mut state = service::lock(&self.state);
            if !state.live.contains_key(&id) {
                return false;
            }
            let mut out = Vec::new();
            if !state.machine.engine_alive() {
                out.extend(step(&mut state.machine, Input::RestartEngine));
            }
            let generation = state.machine.engine_gen();
            let respond_out = step(
                &mut state.machine,
                Input::Respond {
                    connection: id,
                    generation,
                    bytes,
                },
            );
            for output in &respond_out {
                if let Output::Fault(fault) = output {
                    warn!(conn = id, generation, ?fault, "Connections::Respond faulted");
                }
            }
            out.extend(respond_out);
            (state.live.contains_key(&id), out)
        };
        self.apply_outputs(outputs);
        live
    }

    /// Appends outbound response `bytes` to `id`'s send buffer under engine `generation` and
    /// schedules them for socket transmission without closing the connection. Returns `false` if
    /// `id` has already closed.
    #[cfg(test)]
    pub(crate) fn send_response(&self, id: ConnId, generation: u64, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() {
            return self.is_live(id);
        }
        let (live, outputs) = {
            let mut state = service::lock(&self.state);
            if !state.live.contains_key(&id) {
                return false;
            }
            let out = step(
                &mut state.machine,
                Input::Respond {
                    connection: id,
                    generation,
                    bytes,
                },
            );
            (state.live.contains_key(&id), out)
        };
        self.apply_outputs(outputs);
        live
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
            std::time::Duration::from_millis(50),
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
        let _ = intake.wait_for(|(_, taking)| *taking == 0).await;
        stop
    }

    /// Stops initiating new `drive_accept` cycles and waits for all in-flight `HandleBytes`
    /// accept cycles to settle so `Connections::accept_flight` is empty and every accepted compute
    /// request is registered before daemon `exec` hands over connections and pauses active streams.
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
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            gate.wait_for(|(_, inflight)| *inflight == 0),
        )
        .await;
        stop
    }

    /// Freezes connection state for an in-place daemon `exec` (`DaemonExecStart`), returning the
    /// serializable handoff snapshot and the inherited `(socket_fd, rx_memfd, tx_memfd)` triples.
    ///
    /// Unread inbound bytes stay in `rx_memfd` and any unsent outbound bytes are flushed into
    /// `tx_memfd` once here, then cleared from [`HandoffSnapshot`] so the msgpack handoff file
    /// carries zero duplicate connection payload bytes.
    pub(crate) fn hand_over(&self) -> io::Result<(ConnectionsHandoff, HandoffFds)> {
        let mut state = service::lock(&self.state);
        let started = step(&mut state.machine, Input::DaemonExecStart);
        if let Some(Output::Fault(fault)) = started
            .iter()
            .find(|output| matches!(output, Output::Fault(_)))
        {
            return Err(io::Error::other(format!(
                "the connections cannot be handed over: {fault}"
            )));
        }
        let mut snapshot = state.machine.snapshot();
        let next_id = state.next_id;
        let mut records = Vec::with_capacity(state.live.len());
        let mut fds = Vec::with_capacity(state.live.len());
        for (&id, conn) in &mut state.live {
            if let Some(entry) = snapshot.connections.get_mut(&id) {
                if !entry.tx_buf.is_empty() {
                    conn.tx.push(&entry.tx_buf)?;
                }
                entry.rx_buf.clear();
                entry.tx_buf.clear();
            }
            records.push(ConnectionRecord {
                id,
                listener: conn.listener,
                unix: conn.unix,
                rx_read_pos: conn.rx.read_pos(),
                rx_write_pos: conn.rx.write_pos(),
                tx_read_pos: conn.tx.read_pos(),
                tx_write_pos: conn.tx.write_pos(),
            });
            fds.push((
                conn.fd.try_clone()?,
                conn.rx.duplicate_fd()?,
                conn.tx.duplicate_fd()?,
            ));
        }
        Ok((
            ConnectionsHandoff {
                machine: snapshot,
                connections: records,
                next_id,
            },
            fds,
        ))
    }

    /// Notifies [`Connections`] that the engine process was lost (C2/C3: sockets stay open,
    /// unread bytes remain buffered in `ShmBuffer`).
    pub(crate) fn lose_engine(&self) {
        let outputs = {
            let mut state = service::lock(&self.state);
            if !state.machine.engine_alive() {
                return;
            }
            step(&mut state.machine, Input::LoseEngine)
        };
        self.apply_outputs(outputs);
    }

    /// Notifies [`Connections`] that a new engine generation is attached and ready to accept
    /// buffered bytes. When the engine is already marked alive, avoids issuing a redundant
    /// `Input::RestartEngine` fault and drives any buffered connections directly.
    pub(crate) fn restart_engine(self: &Arc<Self>) {
        let (outputs, pending_ids) = {
            let mut state = service::lock(&self.state);
            let outputs = if state.machine.engine_alive() {
                Vec::new()
            } else {
                step(&mut state.machine, Input::RestartEngine)
            };
            let ids: Vec<ConnId> = state
                .live
                .keys()
                .copied()
                .filter(|&id| !state.machine.unread(id).is_empty())
                .collect();
            (outputs, ids)
        };
        self.apply_outputs(outputs);
        for id in pending_ids {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id).await;
            });
        }
    }

    /// Drives buffered unread bytes on every live connection without transitioning engine
    /// liveness (used when a consumer attaches on startup/resume or after a live engine switch).
    pub(crate) fn drive_pending(self: &Arc<Self>) {
        let pending_ids: Vec<ConnId> = {
            let state = service::lock(&self.state);
            state
                .live
                .keys()
                .copied()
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
            state.live.contains_key(&id) && !state.machine.unread(id).is_empty()
        };
        if has_unread {
            let mgr = Arc::clone(self);
            tokio::spawn(async move {
                mgr.drive_accept(id).await;
            });
        }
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

    #[expect(
        clippy::too_many_arguments,
        reason = "binds connection id, listener id, socket type, fd, shm buffers, stream, and shutdown token"
    )]
    fn attach_live(
        self: &Arc<Self>,
        id: ConnId,
        listener: ListenerId,
        unix: bool,
        fd: OwnedFd,
        rx: ShmBuffer,
        tx: ShmBuffer,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) {
        let (tx_chan, mut rx_chan) = mpsc::unbounded_channel::<Outbound>();
        let (commit_tx, _) = watch::channel(0u64);
        service::lock(&self.state).live.insert(
            id,
            LiveConnection {
                listener,
                unix,
                fd,
                rx,
                tx,
                outbound: tx_chan,
                commit_tx,
            },
        );

        let manager = Arc::clone(self);
        // Hold each socket behind `Arc` rather than `into_split()` (`OwnedWriteHalf`), because
        // Tokio's `OwnedWriteHalf::drop` calls `shutdown(SHUT_WR)` on the underlying kernel socket
        // description — which would close client connections during an `exec` handover.
        tokio::spawn(async move {
            match stream {
                Either::Left(tcp) => {
                    let tcp = Arc::new(tcp);
                    let write_tcp = Arc::clone(&tcp);
                    let writer_manager = Arc::clone(&manager);
                    let write_task = tokio::spawn(async move {
                        while let Some(msg) = rx_chan.recv().await {
                            match msg {
                                Outbound::Write(bytes) => {
                                    if write_all_tcp(&write_tcp, &bytes).await.is_err() {
                                        writer_manager.on_write_error(id);
                                        return;
                                    }
                                    writer_manager.on_written(id, bytes.len());
                                }
                                Outbound::Flush(done) => {
                                    let _ = done.send(());
                                }
                                Outbound::Close => {
                                    let _ = rustix::net::shutdown(
                                        write_tcp.as_fd(),
                                        rustix::net::Shutdown::Write,
                                    );
                                    return;
                                }
                            }
                        }
                    });
                    let mut buf = [0_u8; 8192];
                    let mut cancelled = false;
                    loop {
                        let readable = tokio::select! {
                            () = shutdown.cancelled() => {
                                cancelled = true;
                                break;
                            }
                            res = tcp.readable() => res,
                        };
                        if readable.is_err() {
                            break;
                        }
                        match tcp.try_read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => manager.on_socket_read(id, &buf[..n]).await,
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                            Err(_) => break,
                        }
                    }
                    if !cancelled {
                        manager.on_close(id);
                    }
                    write_task.abort();
                }
                Either::Right(uds) => {
                    let uds = Arc::new(uds);
                    let write_uds = Arc::clone(&uds);
                    let writer_manager = Arc::clone(&manager);
                    let write_task = tokio::spawn(async move {
                        while let Some(msg) = rx_chan.recv().await {
                            match msg {
                                Outbound::Write(bytes) => {
                                    if write_all_unix(&write_uds, &bytes).await.is_err() {
                                        writer_manager.on_write_error(id);
                                        return;
                                    }
                                    writer_manager.on_written(id, bytes.len());
                                }
                                Outbound::Flush(done) => {
                                    let _ = done.send(());
                                }
                                Outbound::Close => {
                                    let _ = rustix::net::shutdown(
                                        write_uds.as_fd(),
                                        rustix::net::Shutdown::Write,
                                    );
                                    return;
                                }
                            }
                        }
                    });
                    let mut buf = [0_u8; 8192];
                    let mut cancelled = false;
                    loop {
                        let readable = tokio::select! {
                            () = shutdown.cancelled() => {
                                cancelled = true;
                                break;
                            }
                            res = uds.readable() => res,
                        };
                        if readable.is_err() {
                            break;
                        }
                        match uds.try_read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => manager.on_socket_read(id, &buf[..n]).await,
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                            Err(_) => break,
                        }
                    }
                    if !cancelled {
                        manager.on_close(id);
                    }
                    write_task.abort();
                }
            }
        });
    }

    async fn on_socket_read(self: &Arc<Self>, id: ConnId, bytes: &[u8]) {
        let max_buf = self.max_buffer_bytes.load(Ordering::Relaxed);
        let (oversized, outputs) = {
            let mut state = service::lock(&self.state);
            let Some(readable_len) = state.live.get(&id).map(|conn| conn.rx.readable_len()) else {
                return;
            };
            if max_buf > 0 && readable_len.saturating_add(bytes.len()) > max_buf {
                let response = payload_too_large_response(max_buf);
                let mut out = if state.machine.engine_alive() {
                    let generation = state.machine.engine_gen();
                    step(
                        &mut state.machine,
                        Input::Respond {
                            connection: id,
                            generation,
                            bytes: response,
                        },
                    )
                } else {
                    if let Some(conn) = state.live.get(&id) {
                        let _ = conn.outbound.send(Outbound::Write(response));
                    }
                    Vec::new()
                };
                out.extend(step(&mut state.machine, Input::Close { connection: id }));
                (true, out)
            } else {
                let Some(conn) = state.live.get_mut(&id) else {
                    return;
                };
                if let Err(error) = conn.rx.push(bytes) {
                    warn!(conn = id, %error, "writing received bytes to shared memory failed");
                    return;
                }
                let out = step(
                    &mut state.machine,
                    Input::Read {
                        connection: id,
                        bytes: bytes.to_vec(),
                    },
                );
                (false, out)
            }
        };
        self.apply_outputs(outputs);
        if !oversized {
            self.drive_accept(id).await;
        }
    }

    async fn drive_accept(self: &Arc<Self>, id: ConnId) {
        let consumer = service::lock(&self.consumer).clone();
        let Some(consumer) = consumer else {
            return;
        };
        loop {
            let (generation, bytes, _flight) = {
                let mut state = service::lock(&self.state);
                if !state.accept_open || !state.live.contains_key(&id) {
                    return;
                }
                // Read unread bytes directly from `Connections` RAM rather than issuing `lseek` +
                // `read` syscalls against `rx_memfd` on every accept step.
                let unread = state.machine.unread(id);
                if unread.is_empty() {
                    return;
                }
                let bytes = unread.to_vec();
                let outputs = step(
                    &mut state.machine,
                    Input::AcceptStart {
                        connection: id,
                        len: bytes.len(),
                    },
                );
                if let Some(Output::Fault(fault)) = outputs
                    .iter()
                    .find(|out| matches!(out, Output::Fault(_)))
                {
                    warn!(conn = id, ?fault, "Connections::AcceptStart faulted");
                    return;
                }
                state.accept_inflight += 1;
                let published = (state.accept_open, state.accept_inflight);
                let generation = state.machine.engine_gen();
                drop(state);
                self.accept_gate.send_replace(published);
                (
                    generation,
                    bytes,
                    AcceptFlightGuard {
                        manager: Arc::clone(self),
                    },
                )
            };

            let decision = match &consumer {
                Consumer::Sync(f) => f(id, generation, &bytes),
                Consumer::Async(f) => f(id, generation, bytes).await,
            };

            match decision {
                ByteDecision::NeedMore => {
                    let outputs = step(
                        &mut service::lock(&self.state).machine,
                        Input::AcceptNeedMore {
                            connection: id,
                            generation,
                        },
                    );
                    self.apply_outputs(outputs);
                    return;
                }
                ByteDecision::Commit {
                    consumed,
                    response,
                    close_after,
                } => {
                    let outputs = {
                        let mut state = service::lock(&self.state);
                        let mut out = step(
                            &mut state.machine,
                            Input::AcceptCommit {
                                connection: id,
                                generation,
                                consumed,
                            },
                        );
                        if let Some(conn) = state.live.get_mut(&id) {
                            conn.rx.consume(consumed);
                            if !response.is_empty() {
                                out.extend(step(
                                    &mut state.machine,
                                    Input::Respond {
                                        connection: id,
                                        generation,
                                        bytes: response,
                                    },
                                ));
                            }
                        }
                        if close_after {
                            out.extend(step(&mut state.machine, Input::Close { connection: id }));
                        }
                        out
                    };
                    self.apply_outputs(outputs);
                    if close_after {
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
                ByteDecision::Stream { consumed, initial } => {
                    let outputs = {
                        let mut state = service::lock(&self.state);
                        let mut out = step(
                            &mut state.machine,
                            Input::AcceptCommit {
                                connection: id,
                                generation,
                                consumed,
                            },
                        );
                        if let Some(conn) = state.live.get_mut(&id) {
                            conn.rx.consume(consumed);
                            if !initial.is_empty() {
                                out.extend(step(
                                    &mut state.machine,
                                    Input::Respond {
                                        connection: id,
                                        generation,
                                        bytes: initial,
                                    },
                                ));
                            }
                        }
                        out
                    };
                    self.apply_outputs(outputs);
                    // Signal any spawned streaming task that `initial` has been enqueued onto
                    // `conn.outbound` so subsequent chunks are strictly ordered after the head.
                    if let Some(conn) = service::lock(&self.state).live.get(&id) {
                        conn.commit_tx.send_modify(|seq| *seq = seq.wrapping_add(1));
                    }
                    return;
                }
                ByteDecision::Close { response } => {
                    let outputs = {
                        let mut state = service::lock(&self.state);
                        let mut out = step(
                            &mut state.machine,
                            Input::AcceptNeedMore {
                                connection: id,
                                generation,
                            },
                        );
                        if state.live.contains_key(&id) && !response.is_empty() {
                            out.extend(step(
                                &mut state.machine,
                                Input::Respond {
                                    connection: id,
                                    generation,
                                    bytes: response,
                                },
                            ));
                        }
                        out.extend(step(&mut state.machine, Input::Close { connection: id }));
                        out
                    };
                    self.apply_outputs(outputs);
                    return;
                }
            }
        }
    }

    fn on_written(&self, id: ConnId, count: usize) {
        let outputs = step(
            &mut service::lock(&self.state).machine,
            Input::Written {
                connection: id,
                count,
            },
        );
        self.apply_outputs(outputs);
    }

    fn on_write_error(&self, id: ConnId) {
        let outputs = step(
            &mut service::lock(&self.state).machine,
            Input::WriteError { connection: id },
        );
        self.apply_outputs(outputs);
    }

    fn on_close(&self, id: ConnId) {
        let outputs = step(
            &mut service::lock(&self.state).machine,
            Input::Close { connection: id },
        );
        self.apply_outputs(outputs);
    }

    fn apply_outputs(&self, outputs: Vec<Output>) {
        let mut state = service::lock(&self.state);
        for output in outputs {
            match output {
                Output::Write {
                    connection, bytes, ..
                } => {
                    if let Some(conn) = state.live.get(&connection)
                        && !bytes.is_empty()
                    {
                        let _ = conn.outbound.send(Outbound::Write(bytes));
                    }
                }
                Output::Close { connection } => {
                    if let Some(conn) = state.live.remove(&connection) {
                        let _ = conn.outbound.send(Outbound::Close);
                    }
                }
                Output::Fault(fault) => {
                    debug!(%fault, "connection fault signalled");
                }
                Output::Accepted { .. }
                | Output::Connect { .. }
                | Output::Delivered { .. }
                | Output::Flushed { .. }
                | Output::ExecStarted { .. }
                | Output::ExecFinished { .. }
                | Output::EngineLost { .. }
                | Output::EngineRestarted { .. } => {}
            }
        }
    }
}

async fn write_all_tcp(stream: &TcpStream, mut bytes: &[u8]) -> io::Result<()> {
    while !bytes.is_empty() {
        stream.writable().await?;
        match stream.try_write(bytes) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

async fn write_all_unix(stream: &UnixStream, mut bytes: &[u8]) -> io::Result<()> {
    while !bytes.is_empty() {
        stream.writable().await?;
        match stream.try_write(bytes) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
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
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use super::*;
    use crate::config::AdminConfig;

    /// Loopback end-to-end test: raw HTTP/1.1 bytes arrive on a real TCP socket, cross the
    /// daemon's `ConnectionManager` + `ShmBuffer` + `uniserve_core::Connections` state machine,
    /// and receive a byte-stream response without Axum or in-daemon HTTP parsing.
    #[tokio::test]
    async fn tcp_loopback_roundtrips_through_shm_and_connections_machine() {
        let listener = Listener::bind(&AdminConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..AdminConfig::default()
        })
        .await
        .unwrap();
        let addr = listener.endpoint().unwrap().to_string();

        let manager = ConnectionManager::new(64 * 1024);
        manager.set_consumer(Some(Arc::new(|_id, _gen, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            ByteDecision::Commit {
                consumed: end + 4,
                response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                    .to_vec(),
                close_after: true,
            }
        })));

        let shutdown = CancellationToken::new();
        let server = tokio::spawn(Arc::clone(&manager).serve(listener, shutdown.clone()));

        let mut client = TcpStream::connect(&addr).await.unwrap();
        // Send fragmented request across two writes to exercise `NeedMore` -> `Commit`.
        client.write_all(b"GET /health HTTP/1.1\r\n").await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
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

    /// Daemon `exec` handoff preserves an open socket and buffered unread bytes in its
    /// `ShmBuffer`, and a subsequent `RestartEngine` replays them without byte loss (C2/C3).
    #[tokio::test]
    async fn exec_handoff_and_engine_restart_preserve_buffered_bytes() {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        // Simulate engine loss before client bytes arrive: bytes buffer in ShmBuffer.
        manager.lose_engine();
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();

        client_sock
            .write_all(b"GET /health HTTP/1.1\r\nhost: local\r\n\r\n")
            .await
            .unwrap();
        // Give reader task a moment to copy bytes into ShmBuffer.
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        assert_eq!(manager.open_count(), 1);

        // Hand over across simulated exec.
        // An exec's first transition stops the listeners' intake.
        let _stopped = manager.stop_accepting().await;
        let (handoff, fds) = manager.hand_over().unwrap();
        shutdown.cancel();
        assert_eq!(handoff.connections.len(), 1);
        assert!(handoff.connections[0].rx_write_pos > 0);

        // Resume in next image with a consumer and restart engine.
        let next_shutdown = CancellationToken::new();
        let resumed = ConnectionManager::resume(
            handoff,
            fds,
            Some(Arc::new(|_id, _gen, bytes| {
                let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                    return ByteDecision::NeedMore;
                };
                ByteDecision::Commit {
                    consumed: end + 4,
                    response: b"HTTP/1.1 200 OK\r\ncontent-length: 7\r\nconnection: close\r\n\r\nresumed"
                        .to_vec(),
                    close_after: true,
                }
            })),
            next_shutdown.clone(),
        )
        .unwrap();
        resumed.restart_engine();
        assert_eq!(resumed.engine_generation(), 1);

        let mut resp = Vec::new();
        client_sock.read_to_end(&mut resp).await.unwrap();
        assert!(
            String::from_utf8_lossy(&resp).ends_with("resumed"),
            "unexpected response: {}",
            String::from_utf8_lossy(&resp)
        );
        next_shutdown.cancel();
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
        manager.set_consumer(Some(Arc::new(|_id, _generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            ByteDecision::Commit {
                consumed: end + 4,
                response:
                    b"HTTP/1.1 200 OK\r\ncontent-length: 6\r\nconnection: close\r\n\r\nserved"
                        .to_vec(),
                close_after: true,
            }
        })));
        let shutdown = CancellationToken::new();
        let server = tokio::spawn(Arc::clone(&manager).serve(listener, shutdown.clone()));

        let stopped = manager.stop_accepting().await;
        let mut client = UnixStream::connect(&sock_path).await.unwrap();
        client.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
        let mut first = [0_u8; 1];
        let early = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            client.read(&mut first),
        );
        assert!(
            early.await.is_err(),
            "a client was answered while accepting was stopped"
        );

        drop(stopped);
        let mut response = Vec::new();
        client.read_to_end(&mut response).await.unwrap();
        assert!(
            String::from_utf8_lossy(&response).ends_with("served"),
            "unexpected response: {}",
            String::from_utf8_lossy(&response)
        );
        shutdown.cancel();
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn admin_listener_and_streaming_response_deliver_chunks_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("admin.sock");
        let admin_listener = Listener::bind_over(&sock_path, 0o600).unwrap();

        let manager = ConnectionManager::new(64 * 1024);
        let mgr_weak = Arc::downgrade(&manager);
        let handle = tokio::runtime::Handle::current();
        manager.set_consumer(Some(Arc::new(move |id, generation, bytes| {
            let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                return ByteDecision::NeedMore;
            };
            let Some(mgr) = mgr_weak.upgrade() else {
                return ByteDecision::NeedMore;
            };
            assert_eq!(mgr.listener_of(id), Some(ADMIN_LISTENER));
            handle.spawn(async move {
                mgr.send_response(id, generation, b"chunk-1\n".to_vec());
                mgr.send_response(id, generation, b"chunk-2\n".to_vec());
                mgr.close_connection(id);
            });
            ByteDecision::Stream {
                consumed: end + 4,
                initial: b"HTTP/1.1 200 OK\r\n\r\nhead\n".to_vec(),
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
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).await.unwrap();
        assert_eq!(
            String::from_utf8(resp).unwrap(),
            "HTTP/1.1 200 OK\r\n\r\nhead\nchunk-1\nchunk-2\n"
        );

        shutdown.cancel();
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn oversized_inbound_payload_receives_413_and_closes_connection() {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(128);
        manager.set_consumer(Some(Arc::new(|_id, _gen, _bytes| ByteDecision::NeedMore)));
        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();

        let body = "x".repeat(256);
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client_sock.write_all(req.as_bytes()).await.unwrap();

        let mut resp = Vec::new();
        client_sock.read_to_end(&mut resp).await.unwrap();
        let text = String::from_utf8(resp).unwrap();
        assert!(
            text.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "expected 413 response, got:\n{text}"
        );
        assert!(text.contains("connection: close"), "{text}");
        assert!(text.contains("payload_too_large"), "{text}");
        assert_eq!(manager.open_count(), 0);
        shutdown.cancel();
    }

    #[tokio::test]
    async fn exec_handoff_with_only_closed_connections_does_not_reuse_closed_conn_ids() {
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        let echo_consumer = || -> ByteConsumer {
            Arc::new(|_id, _gen, bytes| {
                let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                    return ByteDecision::NeedMore;
                };
                ByteDecision::Commit {
                    consumed: end + 4,
                    response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok"
                        .to_vec(),
                    close_after: true,
                }
            })
        };
        manager.set_consumer(Some(echo_consumer()));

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
            let mut resp = Vec::new();
            client_sock.read_to_end(&mut resp).await.unwrap();
            assert!(String::from_utf8_lossy(&resp).ends_with("ok"));
        }
        assert_eq!(manager.open_count(), 0);

        // An exec's first transition stops the listeners' intake.

        let _stopped = manager.stop_accepting().await;

        let (handoff, fds) = manager.hand_over().unwrap();
        shutdown.cancel();
        assert!(handoff.connections.is_empty());
        assert!(handoff.next_id > 1);

        let next_shutdown = CancellationToken::new();
        let resumed =
            ConnectionManager::resume(handoff, fds, Some(echo_consumer()), next_shutdown.clone())
                .unwrap();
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
        let mut resp = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client_sock.read_to_end(&mut resp),
        )
        .await
        .expect("post-exec connection must not stall on DuplicateConnId")
        .unwrap();
        assert!(String::from_utf8_lossy(&resp).ends_with("ok"));
        next_shutdown.cancel();
    }

    #[tokio::test]
    async fn handoff_omits_duplicate_rx_tx_bytes_and_restart_when_alive_is_idempotent() {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        // Calling restart_engine when already alive must not bump generation or fault.
        assert_eq!(manager.engine_generation(), 0);
        manager.restart_engine();
        assert_eq!(manager.engine_generation(), 0);

        manager.lose_engine();
        let conn_id = manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        let payload = b"GET /health HTTP/1.1\r\nhost: local\r\n\r\n";
        client_sock.write_all(payload).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;

        // An exec's first transition stops the listeners' intake.

        let _stopped = manager.stop_accepting().await;

        let (handoff, fds) = manager.hand_over().unwrap();
        shutdown.cancel();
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
        let resumed =
            ConnectionManager::resume(handoff, fds, None, next_shutdown.clone()).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        resumed.set_async_consumer(Some(Arc::new(move |_id, _gen, bytes| {
            let seen_clone = Arc::clone(&seen_clone);
            Box::pin(async move {
                *service::lock(&seen_clone) = bytes.clone();
                ByteDecision::Commit {
                    consumed: bytes.len(),
                    response: b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\nconnection: close\r\n\r\nasync"
                        .to_vec(),
                    close_after: true,
                }
            })
        })));
        resumed.restart_engine();
        assert_eq!(resumed.engine_generation(), 1);

        let mut resp = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client_sock.read_to_end(&mut resp),
        )
        .await
        .expect("resumed async consumer responds")
        .unwrap();
        assert_eq!(*service::lock(&seen), payload);
        assert!(String::from_utf8_lossy(&resp).ends_with("async"));
        next_shutdown.cancel();
    }

    #[tokio::test]
    async fn stream_commit_seq_orders_response_head_strictly_before_spawned_chunks() {
        let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
        let shutdown = CancellationToken::new();
        let manager = ConnectionManager::new(64 * 1024);
        let mgr_weak = Arc::downgrade(&manager);
        manager.set_async_consumer(Some(Arc::new(move |id, _gen, bytes| {
            let mgr_weak = std::sync::Weak::clone(&mgr_weak);
            Box::pin(async move {
                let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
                    return ByteDecision::NeedMore;
                };
                if let Some(mgr) = mgr_weak.upgrade() {
                    let seq = mgr.commit_seq(id).unwrap_or(0);
                    tokio::spawn(async move {
                        mgr.wait_commit_after(id, seq).await;
                        mgr.send_response_current(id, b"data: tok1\n\n".to_vec());
                        mgr.send_response_current(id, b"data: [DONE]\n\n".to_vec());
                        mgr.close_connection(id);
                    });
                }
                ByteDecision::Stream {
                    consumed: end + 4,
                    initial: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
                }
            })
        })));

        manager
            .accept_stream(Either::Right(server_sock), shutdown.clone())
            .unwrap();
        client_sock
            .write_all(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n")
            .await
            .unwrap();
        let mut resp = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client_sock.read_to_end(&mut resp),
        )
        .await
        .expect("streamed response finishes")
        .unwrap();
        assert_eq!(
            String::from_utf8(resp).unwrap(),
            "HTTP/1.1 200 OK\r\n\r\ndata: tok1\n\ndata: [DONE]\n\n"
        );
        shutdown.cancel();
    }
}
