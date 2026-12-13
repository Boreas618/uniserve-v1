//! Full-duplex multiplexed UDS transport to the host's Storage Server.
//!
//! Owns the dedicated socket writer and reader threads, bounded outbound write batching,
//! request/response correlation (`PendingRpcs`), and unsolicited server [`Event`] delivery
//! (`EventQueue`). Carries no storage-domain state.

use std::collections::{HashMap, VecDeque};
use std::io::{self, ErrorKind as IoErrorKind};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;

use service::{Connection, lock};
use storage::protocol::{
    ClientMessage, Event, Request, Response, ServerMessage, TaskStatus, Tensors, Usage,
};
use storage::{Client, Quota, StorageTag};

/// Maximum number of already-queued outbound requests coalesced by the writer thread before
/// flushing the socket write buffer.
const WRITER_BATCH_LIMIT: usize = 16;

struct WriteItem {
    id: u64,
    request: Request,
    descriptors: Vec<OwnedFd>,
}

#[derive(Clone)]
enum TerminalError {
    Io(IoErrorKind, String),
    Protocol(String),
}

impl TerminalError {
    fn to_storage_error(&self) -> storage::Error {
        match self {
            Self::Io(kind, message) => storage::Error::Io(io::Error::new(*kind, message.clone())),
            Self::Protocol(message) => storage::Error::Protocol(message.clone()),
        }
    }
}

type RpcReply = storage::Result<(Response, Vec<OwnedFd>)>;

struct PendingRpcs {
    next_id: u64,
    waiters: HashMap<u64, mpsc::Sender<RpcReply>>,
    task_waiters: HashMap<u64, mpsc::Sender<storage::Result<(u64, TaskStatus)>>>,
    task_completed: HashMap<u64, (u64, TaskStatus)>,
    terminal: Option<TerminalError>,
    /// Set by [`FullDuplex::abort`] when the owning epoch cancelled/shut down this transport.
    aborted: bool,
}

struct EventQueueState {
    queue: VecDeque<Event>,
    /// Whether unsolicited non-task events are retained in `queue` rather than dropped.
    accepting: bool,
    /// Set once the underlying socket or reader thread terminates.
    closed: bool,
    /// Set by [`FullDuplex::stop_events`] to wake event readers without closing the socket.
    stopped: bool,
}

struct EventQueue {
    state: Mutex<EventQueueState>,
    cv: Condvar,
}

impl EventQueue {
    fn new(accepting: bool) -> Self {
        Self {
            state: Mutex::new(EventQueueState {
                queue: VecDeque::new(),
                accepting,
                closed: false,
                stopped: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn push(&self, event: Event) {
        let mut guard = lock(&self.state);
        if guard.accepting && !guard.closed {
            guard.queue.push_back(event);
            self.cv.notify_one();
        }
    }

    pub(super) fn close(&self) {
        let mut guard = lock(&self.state);
        guard.closed = true;
        self.cv.notify_all();
    }

    fn enable(&self) {
        let mut guard = lock(&self.state);
        guard.accepting = true;
        guard.stopped = false;
    }

    fn stop(&self) {
        let mut guard = lock(&self.state);
        guard.stopped = true;
        self.cv.notify_all();
    }

    fn recv(&self) -> Option<Event> {
        let mut guard = lock(&self.state);
        loop {
            if let Some(event) = guard.queue.pop_front() {
                return Some(event);
            }
            if guard.closed || guard.stopped {
                return None;
            }
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct TransportShared {
    pending: Mutex<PendingRpcs>,
    events: EventQueue,
}

impl TransportShared {
    fn deliver_response(&self, id: u64, response: Response, descriptors: Vec<OwnedFd>) {
        let waiter = lock(&self.pending).waiters.remove(&id);
        if let Some(tx) = waiter {
            let _ = tx.send(Ok((response, descriptors)));
        }
    }

    fn fail_one(&self, id: u64, error: storage::Error) {
        let waiter = lock(&self.pending).waiters.remove(&id);
        if let Some(tx) = waiter {
            let _ = tx.send(Err(error));
        }
    }

    fn deliver_event(&self, event: Event) {
        match event {
            Event::TaskProgress { .. } => {}
            Event::TaskEnded {
                task,
                bytes,
                status,
            } => {
                let waiter = {
                    let mut state = lock(&self.pending);
                    if let Some(tx) = state.task_waiters.remove(&task) {
                        Some(tx)
                    } else {
                        state.task_completed.insert(task, (bytes, status));
                        return;
                    }
                };
                if let Some(tx) = waiter {
                    let _ = tx.send(Ok((bytes, status)));
                }
            }
            other => self.events.push(other),
        }
    }

    fn fail_all(&self, error: TerminalError) {
        let (waiters, task_waiters, terminal) = {
            let mut state = lock(&self.pending);
            let terminal = state.terminal.get_or_insert(error).clone();
            let waiters: Vec<_> = state.waiters.drain().map(|(_, tx)| tx).collect();
            let task_waiters: Vec<_> = state.task_waiters.drain().map(|(_, tx)| tx).collect();
            (waiters, task_waiters, terminal)
        };
        for tx in waiters {
            let _ = tx.send(Err(terminal.to_storage_error()));
        }
        for tx in task_waiters {
            let _ = tx.send(Err(terminal.to_storage_error()));
        }
        self.events.close();
    }

    fn terminal_error(&self) -> storage::Error {
        let state = lock(&self.pending);
        state.terminal.as_ref().map_or_else(
            || {
                storage::Error::Io(io::Error::new(
                    IoErrorKind::UnexpectedEof,
                    "the storage server connection closed",
                ))
            },
            TerminalError::to_storage_error,
        )
    }
}

/// Full-duplex multiplexed socket transport owned directly by [`StorageClient`] and accounting
/// connections: one writer thread + one reader thread over a duplicated socket fd pair, routing
/// replies by wire request `id` and pushing unsolicited events to [`EventQueue`].
pub(super) struct FullDuplex {
    shared: Arc<TransportShared>,
    write_tx: Option<mpsc::Sender<WriteItem>>,
    /// Duplicated socket descriptor used in `Drop` to issue `shutdown(SHUT_RDWR)` and wake both
    /// reader and writer threads immediately.
    close_fd: OwnedFd,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

/// In-flight RPC submitted over [`FullDuplex`] whose reply arrives asynchronously from the reader
/// thread without blocking the caller between pipelined submissions.
pub(super) struct PendingResponse {
    shared: Arc<TransportShared>,
    reply_rx: mpsc::Receiver<storage::Result<(Response, Vec<OwnedFd>)>>,
}

impl PendingResponse {
    pub(super) fn wait(self) -> storage::Result<(Response, Vec<OwnedFd>)> {
        let response = match self.reply_rx.recv() {
            Ok(result) => result?,
            Err(mpsc::RecvError) => return Err(self.shared.terminal_error()),
        };
        match response {
            (Response::Error { kind, message }, _) => Err(storage::Error::Server { kind, message }),
            (
                Response::Refused {
                    shortfall,
                    retirement,
                },
                _,
            ) => Err(storage::Error::refused(shortfall, retirement)),
            other => Ok(other),
        }
    }
}

impl FullDuplex {
    pub(super) fn from_client(client: Client, buffer_events: bool) -> storage::Result<Self> {
        let (connection, _version, next_id, buffered_events) = client.into_connection()?;
        let writer_conn = connection.writer()?;
        let close_fd = rustix::io::dup(connection.as_fd()).map_err(io::Error::from)?;
        let shared = Arc::new(TransportShared {
            pending: Mutex::new(PendingRpcs {
                next_id,
                waiters: HashMap::new(),
                task_waiters: HashMap::new(),
                task_completed: HashMap::new(),
                terminal: None,
                aborted: false,
            }),
            events: EventQueue::new(buffer_events),
        });
        for (event, _) in buffered_events {
            shared.deliver_event(event);
        }

        let (write_tx, write_rx) = mpsc::channel::<WriteItem>();
        let writer_shared = Arc::clone(&shared);
        let writer = std::thread::Builder::new()
            .name("storage-writer".into())
            .spawn(move || run_writer(writer_conn, write_rx, writer_shared))?;

        let reader_shared = Arc::clone(&shared);
        let reader = std::thread::Builder::new()
            .name("storage-reader".into())
            .spawn(move || run_reader(connection, reader_shared))?;

        Ok(Self {
            shared,
            write_tx: Some(write_tx),
            close_fd,
            writer: Some(writer),
            reader: Some(reader),
        })
    }

    pub(super) fn submit(&self, request: &Request) -> storage::Result<PendingResponse> {
        let (reply_tx, reply_rx) = mpsc::channel();
        let id = {
            let mut state = lock(&self.shared.pending);
            if let Some(terminal) = &state.terminal {
                return Err(terminal.to_storage_error());
            }
            let id = state.next_id;
            state.next_id = state.next_id.wrapping_add(1).max(1);
            state.waiters.insert(id, reply_tx);
            id
        };

        let item = WriteItem {
            id,
            request: request.clone(),
            descriptors: Vec::new(),
        };
        let sent = self
            .write_tx
            .as_ref()
            .is_some_and(|tx| tx.send(item).is_ok());
        if !sent {
            lock(&self.shared.pending).waiters.remove(&id);
            return Err(self.shared.terminal_error());
        }

        Ok(PendingResponse {
            shared: Arc::clone(&self.shared),
            reply_rx,
        })
    }

    pub(super) fn request(&self, request: &Request) -> storage::Result<(Response, Vec<OwnedFd>)> {
        self.submit(request)?.wait()
    }

    pub(super) fn wait_task(&self, task: u64) -> storage::Result<(u64, TaskStatus)> {
        let rx = {
            let mut state = lock(&self.shared.pending);
            if let Some(done) = state.task_completed.remove(&task) {
                return Ok(done);
            }
            if let Some(terminal) = &state.terminal {
                return Err(terminal.to_storage_error());
            }
            let (tx, rx) = mpsc::channel();
            state.task_waiters.insert(task, tx);
            rx
        };
        match rx.recv() {
            Ok(outcome) => outcome,
            Err(mpsc::RecvError) => Err(self.shared.terminal_error()),
        }
    }

    pub(super) fn enable_events(&self) {
        self.shared.events.enable();
    }

    pub(super) fn recv_event(&self) -> Option<Event> {
        self.shared.events.recv()
    }

    pub(super) fn stop_events(&self) {
        self.shared.events.stop();
    }

    /// Aborts the transport immediately on epoch shutdown: fails all pending RPCs and task waits
    /// with `Interrupted`, closes the event queue, and issues `shutdown(SHUT_RDWR)` on the socket
    /// descriptor so the Storage Server immediately cancels any parked allocation/reclaim
    /// requests for this client instead of holding engine background threads until revocation.
    pub(super) fn abort(&self) {
        lock(&self.shared.pending).aborted = true;
        self.shared.fail_all(TerminalError::Io(
            IoErrorKind::Interrupted,
            "the epoch shut down".to_owned(),
        ));
        let _ = rustix::net::shutdown(&self.close_fd, rustix::net::Shutdown::Both);
    }

    /// Whether [`Self::abort`] was called on this transport during epoch cancellation/shutdown.
    pub(super) fn is_aborted(&self) -> bool {
        lock(&self.shared.pending).aborted
    }

    pub(super) fn reserve(
        &self,
        gpu: [u8; 16],
        total: u64,
        limit: Option<u64>,
        outside_limit: Option<u64>,
        reservations: Vec<(StorageTag, u64)>,
    ) -> storage::Result<Vec<Quota>> {
        let request = Request::Quota {
            gpu,
            total,
            limit,
            outside_limit,
            reservations,
        };
        match self.request(&request)?.0 {
            Response::Usage(usage) => Ok(usage.quotas),
            other => Err(unexpected_response("quota", &other)),
        }
    }

    pub(super) fn window_begin(&self, gpu: [u8; 16]) -> storage::Result<()> {
        match self.request(&Request::WindowBegin { gpu })?.0 {
            Response::WindowEntered => Ok(()),
            other => Err(unexpected_response("window_begin", &other)),
        }
    }

    pub(super) fn window_end(
        &self,
        gpu: [u8; 16],
        total: u64,
        tag: StorageTag,
        bytes: u64,
    ) -> storage::Result<Usage> {
        match self
            .request(&Request::WindowEnd {
                gpu,
                total,
                tag,
                bytes,
            })?
            .0
        {
            Response::WindowSettled(usage) => Ok(usage),
            other => Err(unexpected_response("window_end", &other)),
        }
    }

    pub(super) fn request_reclaim(&self, gpu: [u8; 16], bytes: u64) -> storage::Result<u64> {
        match self.request(&Request::RequestReclaim { gpu, bytes })?.0 {
            Response::ReclaimSettled { freed } => Ok(freed),
            other => Err(unexpected_response("request_reclaim", &other)),
        }
    }
}

impl Drop for FullDuplex {
    fn drop(&mut self) {
        drop(self.write_tx.take());
        let _ = rustix::net::shutdown(&self.close_fd, rustix::net::Shutdown::Both);
        self.shared.events.close();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

fn run_writer(mut writer: Connection, rx: mpsc::Receiver<WriteItem>, shared: Arc<TransportShared>) {
    while let Ok(first) = rx.recv() {
        if !queue_write_item(&mut writer, &shared, first) {
            return;
        }
        let mut batched = 1usize;
        while batched < WRITER_BATCH_LIMIT {
            match rx.try_recv() {
                Ok(item) => {
                    if !queue_write_item(&mut writer, &shared, item) {
                        return;
                    }
                    batched += 1;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    let _ = writer.flush();
                    writer.shutdown();
                    return;
                }
            }
        }
        if let Err(error) = writer.flush() {
            shared.fail_all(TerminalError::Io(error.kind(), error.to_string()));
            writer.shutdown();
            return;
        }
    }
    writer.shutdown();
}

fn queue_write_item(writer: &mut Connection, shared: &TransportShared, item: WriteItem) -> bool {
    let borrowed: Vec<BorrowedFd<'_>> = item.descriptors.iter().map(AsFd::as_fd).collect();
    let message = ClientMessage::Request {
        id: item.id,
        request: item.request,
    };
    match writer.send_with(&message, &borrowed) {
        Ok(()) => true,
        Err(error) if error.kind() == IoErrorKind::InvalidInput => {
            shared.fail_one(item.id, storage::Error::Io(error));
            true
        }
        Err(error) => {
            shared.fail_all(TerminalError::Io(error.kind(), error.to_string()));
            writer.shutdown();
            false
        }
    }
}

fn run_reader(mut reader: Connection, shared: Arc<TransportShared>) {
    loop {
        match reader.recv_next_with::<ServerMessage>() {
            Ok((ServerMessage::Response { id, response }, descriptors)) => {
                shared.deliver_response(id, response, descriptors);
            }
            Ok((ServerMessage::Event(event), _)) => {
                shared.deliver_event(event);
            }
            Ok((ServerMessage::Welcome(_), _)) => {
                shared.fail_all(TerminalError::Protocol("a second welcome".into()));
                reader.shutdown();
                return;
            }
            Ok((ServerMessage::Challenge { .. }, _)) => {
                shared.fail_all(TerminalError::Protocol(
                    "a challenge after the welcome".into(),
                ));
                reader.shutdown();
                return;
            }
            Err(error) => {
                shared.fail_all(TerminalError::Io(error.kind(), error.to_string()));
                reader.shutdown();
                return;
            }
        }
    }
}

pub(super) fn unexpected_response(request: &str, response: &Response) -> storage::Error {
    storage::Error::Protocol(format!("{request} was responded with {response:?}"))
}

pub(super) fn decode_tensors(
    (response, descriptors): (Response, Vec<OwnedFd>),
) -> storage::Result<(Tensors, Vec<OwnedFd>)> {
    match response {
        Response::Tensors(tensors) => {
            if tensors.storages.len() != descriptors.len() {
                return Err(storage::Error::Protocol(format!(
                    "{} storages arrived with {} descriptors",
                    tensors.storages.len(),
                    descriptors.len()
                )));
            }
            Ok((tensors, descriptors))
        }
        other => Err(unexpected_response("get", &other)),
    }
}
