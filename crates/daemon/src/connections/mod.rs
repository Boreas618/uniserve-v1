//! OS connection backend over [`uniserve_core::connections::Connections`] (`specs/core.md` C6).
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

use serde::{Deserialize, Serialize};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::mpsc;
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

/// Callback supplied by a byte-stream consumer (for example a bridge to an engine-hosted
/// `Handler` package, or a test harness) to react to newly arrived bytes on a connection.
pub(crate) type ByteConsumer =
    Arc<dyn Fn(ConnId, u64, &[u8]) -> ByteDecision + Send + Sync + 'static>;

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
    #[serde(with = "crate::serde_core::handoff_snapshot")]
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
}

enum Outbound {
    Write(Vec<u8>),
    Flush(tokio::sync::oneshot::Sender<()>),
    Close,
}

/// Daemon-side connection manager backing [`Connections`] with OS sockets and `memfd` buffers.
pub(crate) struct ConnectionManager {
    state: Mutex<ManagerState>,
    consumer: Mutex<Option<ByteConsumer>>,
    max_buffer_bytes: AtomicUsize,
}

struct ManagerState {
    machine: Connections,
    live: BTreeMap<ConnId, LiveConnection>,
    next_id: u64,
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
            }),
            consumer: Mutex::new(None),
            max_buffer_bytes: AtomicUsize::new(max_buffer_bytes),
        })
    }

    /// Restores a connection manager across `exec` from `handoff` and its inherited descriptors
    /// (`[socket_fd, rx_memfd, tx_memfd]` per connection in `handoff.connections` order), then
    /// drives `DaemonExecFinish` and resumes socket I/O tasks under `shutdown`.
    pub(crate) fn resume(
        handoff: ConnectionsHandoff,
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
        let mut machine = Connections::restore(handoff.machine);
        let outputs = step(&mut machine, Input::DaemonExecFinish);
        let default_limit = proto::config::REQUEST_BODY_BYTES
            .saturating_add(proto::config::REQUEST_HEAD_BYTES);
        let manager = Arc::new(Self {
            state: Mutex::new(ManagerState {
                machine,
                live: BTreeMap::new(),
                next_id,
            }),
            consumer: Mutex::new(consumer),
            max_buffer_bytes: AtomicUsize::new(default_limit),
        });

        for (record, (socket_fd, rx_fd, tx_fd)) in handoff.connections.into_iter().zip(fds) {
            let rx = ShmBuffer::from_fd(rx_fd, record.rx_read_pos, record.rx_write_pos)?;
            let mut tx = ShmBuffer::from_fd(tx_fd, record.tx_read_pos, record.tx_write_pos)?;
            let pending_tx = tx.peek_all().unwrap_or_default();
            let stream = stream_from_fd(socket_fd.try_clone()?, record.unix)?;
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
            if !pending_tx.is_empty()
                && let Some(conn) = service::lock(&manager.state).live.get(&record.id)
            {
                let _ = conn.outbound.send(Outbound::Write(pending_tx));
            }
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

    /// Installs or replaces the byte-stream consumer invoked when a connection buffers data.
    pub(crate) fn set_consumer(&self, consumer: Option<ByteConsumer>) {
        *service::lock(&self.consumer) = consumer;
    }

    /// Returns which listener accepted `id`, if `id` is currently live.
    pub(crate) fn listener_of(&self, id: ConnId) -> Option<ListenerId> {
        service::lock(&self.state).live.get(&id).map(|c| c.listener)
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
    /// `accepting` is cancelled.
    pub(crate) async fn serve_on(
        self: Arc<Self>,
        listener_id: ListenerId,
        listener: Listener,
        accepting: CancellationToken,
    ) -> io::Result<()> {
        loop {
            let stream = tokio::select! {
                () = accepting.cancelled() => return Ok(()),
                accepted = listener.accept() => accepted,
            };
            match stream {
                Ok(stream) => {
                    if let Err(error) =
                        self.accept_stream_on(listener_id, stream, accepting.clone())
                    {
                        warn!(listener = listener_id, %error, "registering accepted connection failed");
                    }
                }
                Err(error) => {
                    warn!(listener = listener_id, %error, "accepting on listener failed");
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
            }
        }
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

    /// Registers one already-accepted TCP or Unix stream under `listener_id` in [`Connections`]
    /// with shared-memory rx/tx buffers and spawns its reader/writer tasks.
    pub(crate) fn accept_stream_on(
        self: &Arc<Self>,
        listener_id: ListenerId,
        stream: Either<TcpStream, UnixStream>,
        shutdown: CancellationToken,
    ) -> io::Result<ConnId> {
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
            let still_live = if let Some(conn) = state.live.get_mut(&id) {
                for output in &out {
                    if let Output::Write { bytes, .. } = output {
                        let _ = conn.tx.push(bytes);
                    }
                }
                true
            } else {
                false
            };
            (still_live, out)
        };
        self.apply_outputs(outputs);
        live
    }

    /// Appends outbound response `bytes` to `id`'s send buffer under engine `generation` and
    /// schedules them for socket transmission without closing the connection. Returns `false` if
    /// `id` has already closed.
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
            let still_live = if let Some(conn) = state.live.get_mut(&id) {
                for output in &out {
                    if let Output::Write { bytes, .. } = output {
                        let _ = conn.tx.push(bytes);
                    }
                }
                true
            } else {
                false
            };
            (still_live, out)
        };
        self.apply_outputs(outputs);
        live
    }

    /// Closes connection `id` through [`Connections`] and shuts down its write half after any
    /// already-queued writes flush.
    #[allow(dead_code, reason = "used by async streaming responders")]
    pub(crate) fn close_connection(&self, id: ConnId) {
        self.on_close(id);
    }

    /// Waits for already-queued outbound bytes on every live socket to flush before `exec`.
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
            std::time::Duration::from_secs(2),
            futures::future::join_all(waiters),
        )
        .await;
    }

    /// Freezes connection state for an in-place daemon `exec` (`DaemonExecStart`), returning the
    /// serializable handoff snapshot and the inherited `(socket_fd, rx_memfd, tx_memfd)` triples.
    pub(crate) fn hand_over(&self) -> io::Result<(ConnectionsHandoff, HandoffFds)> {
        let mut state = service::lock(&self.state);
        let _ = step(&mut state.machine, Input::DaemonExecStart);
        let snapshot = state.machine.snapshot();
        let next_id = state.next_id;
        let mut records = Vec::with_capacity(state.live.len());
        let mut fds = Vec::with_capacity(state.live.len());
        for (&id, conn) in &state.live {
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
        let outputs = step(&mut service::lock(&self.state).machine, Input::LoseEngine);
        self.apply_outputs(outputs);
    }

    /// Notifies [`Connections`] that a new engine generation is attached and ready to accept
    /// buffered bytes.
    pub(crate) fn restart_engine(self: &Arc<Self>) {
        let (outputs, pending_ids) = {
            let mut state = service::lock(&self.state);
            let outputs = step(&mut state.machine, Input::RestartEngine);
            let ids: Vec<ConnId> = state
                .live
                .iter()
                .filter(|(_, conn)| conn.rx.readable_len() > 0)
                .map(|(&id, _)| id)
                .collect();
            (outputs, ids)
        };
        self.apply_outputs(outputs);
        for id in pending_ids {
            self.drive_accept(id);
        }
    }

    /// Number of currently tracked live connections.
    #[cfg(test)]
    pub(crate) fn open_count(&self) -> usize {
        service::lock(&self.state).live.len()
    }

    /// Current engine generation tracked by [`Connections`].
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
        service::lock(&self.state).live.insert(
            id,
            LiveConnection {
                listener,
                unix,
                fd,
                rx,
                tx,
                outbound: tx_chan,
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
                            Ok(n) => manager.on_socket_read(id, &buf[..n]),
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
                            Ok(n) => manager.on_socket_read(id, &buf[..n]),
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

    fn on_socket_read(self: &Arc<Self>, id: ConnId, bytes: &[u8]) {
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
                    if let Some(conn) = state.live.get_mut(&id) {
                        let _ = conn.tx.push(&response);
                    }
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
            self.drive_accept(id);
        }
    }

    fn drive_accept(self: &Arc<Self>, id: ConnId) {
        let consumer = service::lock(&self.consumer).clone();
        let Some(consumer) = consumer else {
            return;
        };
        loop {
            let (generation, bytes) = {
                let mut state = service::lock(&self.state);
                let bytes = match state.live.get_mut(&id).map(|conn| conn.rx.peek_all()) {
                    Some(Ok(bytes)) if !bytes.is_empty() => bytes,
                    _ => return,
                };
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
                (state.machine.engine_gen(), bytes)
            };

            match consumer(id, generation, &bytes) {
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
                                let _ = conn.tx.push(&response);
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
                    let has_more = service::lock(&self.state)
                        .live
                        .get(&id)
                        .is_some_and(|conn| conn.rx.readable_len() > 0);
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
                                let _ = conn.tx.push(&initial);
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
                        if let Some(conn) = state.live.get_mut(&id)
                            && !response.is_empty()
                        {
                            let _ = conn.tx.push(&response);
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
                    if let Some(conn) = state.live.get_mut(&connection)
                        && !bytes.is_empty()
                    {
                        conn.tx.consume(bytes.len());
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
}
