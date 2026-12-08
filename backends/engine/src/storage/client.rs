//! The engine's client of its host's Storage Server: one
//! [`StorageClient`] per connection, the head's of the epoch or a rank's.
//!
//! **The head.** The engine's main process is the head of its epoch on the host's Storage Server
//! ([`storage::Role::Head`], [`StorageClient::connect_head`]). Over that connection it opens the
//! epoch's session with the deployment's buffer pool (`Open`, the architecture documentation) and
//! closes it once its workers have stopped (`Close`), and it states what only the head knows: a
//! segment of a device region its ranks created ([`StorageClient::grant`]), one they are about to
//! release ([`StorageClient::withdraw`]), and where a rank of another host keeps its part of a
//! region's units ([`StorageClient::place_remote`]).
//!
//! The response to `Open` carries one queue pair per scheduler: the engine's end of each is mapped
//! here and passed to its scheduler, whose submissions and completions travel in it with no system
//! call. The same queue pair holds the registers of its scheduler's groups: each group's
//! `completed` word, which the group's workers write through a mapping of their own
//! ([`StorageClient::completed_registers`]), and the capacity words the buffer pool writes.
//!
//! **A rank.** Everything a rank would lose by exiting, and that costs time or memory to rebuild,
//! is storage the host's Storage Server retains: the weights, which every process that maps them
//! shares read-only, and the exclusive storages of the rank's scope (the cache planes, the memory
//! of a buffer pool region). Each rank of the engine speaks to the same server on a connection of
//! its own ([`storage::Role::Worker`], [`StorageClient::connect_rank`]), which the
//! [`StorageLaunch`] names. The owners of exclusive storage take it through the client
//! ([`ExclusiveStorage`]), the weight store publishes and maps weights through it
//! ([`WeightStore`](crate::storage::weights::WeightStore)), and the rank's share of its GPU's quota
//! is stated and read through it. Over it the rank also states where its part of a device region's
//! units lies ([`StorageClient::place`]) and takes its part of a host region
//! ([`StorageClient::host_part`]).
//!
//! ## A region's storage across processes and epochs
//!
//! A cache plane's storage is keyed by its region's memory and what fixes its shape: a segment's
//! part by the segment the region's segment table names (the epoch that created it and its
//! ordinal), and a storage that is not split into segments by the epoch of the table's first
//! segment ([`ExclusiveConfig::epoch`]). Every epoch that names the region, a standby and a
//! restarted engine of the same scope map the same storages, writable, each as a standby of them
//! that is never promoted to their writer (`Mode::Standby`): the buffer pool, not a writer, keeps
//! the blocks they write apart, so nothing of the cache is copied or passed on between them, and
//! a new claim of the deployment fences every process that maps them. The server creates each
//! storage ([`Client::allocate`]) and the rank maps the descriptor it grants.
//!
//! A rank makes no Storage Server call while it serves: only at startup, when the segments of
//! its planes are given back or created again, and at its orderly close.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{self, ErrorKind as IoErrorKind};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock, Weak, mpsc};
use std::thread::JoinHandle;

use anyhow::{Context as _, bail};
use platform::private::{AccountingGuard, StorageAccounting};
use platform::{DeviceId, Protection};
use proto::request::StandbyStorage;
use serde::{Deserialize, Serialize};
use service::{Connection, lock};
use storage::protocol::{
    ClientMessage, ErrorKind, Event, Priority, Request, Response, Rounds, ServerMessage, Sharing,
    Span, TaskStatus, TensorListing, Tensors, UnitLayout, UnitRun, Usage,
};
use storage::runtime::{GroupId, HostAttachment, Medium, Open, Opened, Segments};
use storage::{
    Claim, Client, HostStorage, Key, Location, Mode, QueueDescriptors, QueuePair, Quota,
    RetainedWeights, Role, Scope, Segment, StorageRecord, StorageTag, TensorRecord,
};

use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::capacity::CapacityPlanner;
use crate::storage::exclusive::{
    CachePlaneRun, ExclusiveConfig, ExclusiveStorage, SegmentPart, SegmentedConfig,
};
use crate::storage::pool::local_copy::{LiveDeviceBuffer, host_buffers};

/// The Storage Server a rank retains its storage at, and its deployment's claim there: what a
/// rank's connection is made from ([`StorageClient::connect_rank`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageLaunch {
    /// The Unix socket of the worker's host's Storage Server.
    pub socket: String,
    /// The deployment the worker's scope belongs to: the served model name.
    pub deployment: String,
    /// The token of the claim the head holds at that server, which the
    /// worker states so that the server knows it belongs to the current
    /// head.
    pub claim: [u8; 16],
    /// Where an engine on another host reaches the server (`host:port`), for
    /// page requests; `None` on the engine's host, or when the server accepts
    /// no other host.
    pub tcp: Option<String>,
    /// Where processes of this host reach the deployment's Storage Servers
    /// on its other nodes (`host:port`), each of which may hold the storage
    /// of the deployment's other epochs: the weights a rank receives from
    /// another host. Empty for a deployment of one node.
    pub peers: Vec<String>,
    /// The epoch the worker belongs to: the exclusive storages it creates
    /// are its epoch's, and it retains what it uses in its epoch.
    pub epoch: u64,
    /// Whether the worker stands by for the worker of its scope: it maps
    /// the exclusive storages that worker holds without taking write
    /// access, warms up on scratch units, parks with the storages read-only
    /// and serves once promoted.
    pub standby: bool,
    /// How the worker, parked as a standby, keeps the device storage of its
    /// graph pools and scratch (`worker_config.standby_storage`).
    pub standby_storage: StandbyStorage,
}

/// A deployment's limit of a GPU of `total` bytes: `fraction` of the whole of it
/// (`mem_fraction_static`), rounded down, as the Storage Server's quota states it.
pub fn quota_limit(total: u64, fraction: f64) -> u64 {
    (total as f64 * fraction) as u64
}

/// A full-duplex multiplexed connection to the host's Storage Server (module documentation): the
/// head's of the epoch, with the session it opened with the deployment's buffer pool, or a rank's,
/// with what the rank retains there and its share of each GPU's quota.
///
/// Cloning shares the same underlying full-duplex connection (dedicated reader and writer threads
/// over one socket). Every RPC takes `&self` and holds no mutex across network I/O, so concurrent
/// callers (`LocalCopyDone`, `Grant`, `Withdraw`, `Usage`, `Reclaimed`, rank allocations) and
/// unsolicited server events (`Event::Reclaim`, `Event::LiftReclaim`, `Event::LocalCopy`) never
/// contend or invert locks.
#[derive(Clone)]
pub struct StorageClient {
    inner: Arc<StorageClientInner>,
}

struct StorageClientInner {
    /// The deployment the connection belongs to.
    deployment: String,
    /// The rank's scope, which keys and retains its storage; `None` on the head's connection,
    /// which retains nothing of a scope.
    scope: Option<Scope>,
    /// The epoch the connection belongs to, which retains what a rank uses and keys the
    /// storages of no segmented region.
    epoch: u64,
    /// Full-duplex multiplexed transport (dedicated reader & writer threads over one socket).
    transport: FullDuplex,
    /// Fast in-memory rank bookkeeping (GPU UUID cache, taken/retained keys, local segment buffer
    /// registrations); NEVER held across any Storage Server RPC or CUDA VMM operation.
    local: Mutex<LocalState>,
    /// The layout the head opened the session with and the buffer pool's response to it; `None`
    /// on a rank's connection and until the head opens the session. NEVER held across any RPC.
    session: RwLock<Option<(Open, Opened)>>,
    /// Socket and worker role used to open a dedicated measurement-window connection for
    /// `platform::private` (`WindowBegin`/`WindowEnd`/`RequestReclaim`) with its own server-side
    /// `WindowOwner` identity.
    window_launch: Option<(PathBuf, Role)>,
}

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

    fn close(&self) {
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
struct FullDuplex {
    version: u32,
    shared: Arc<TransportShared>,
    write_tx: Option<mpsc::Sender<WriteItem>>,
    /// Duplicated socket descriptor used in `Drop` to issue `shutdown(SHUT_RDWR)` and wake both
    /// reader and writer threads immediately.
    close_fd: OwnedFd,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

impl FullDuplex {
    fn from_client(client: Client, buffer_events: bool) -> storage::Result<Self> {
        let (connection, version, next_id, buffered_events) = client.into_connection()?;
        let writer_conn = connection.writer()?;
        let close_fd = rustix::io::dup(connection.as_fd()).map_err(io::Error::from)?;
        let shared = Arc::new(TransportShared {
            pending: Mutex::new(PendingRpcs {
                next_id,
                waiters: HashMap::new(),
                task_waiters: HashMap::new(),
                task_completed: HashMap::new(),
                terminal: None,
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
            version,
            shared,
            write_tx: Some(write_tx),
            close_fd,
            writer: Some(writer),
            reader: Some(reader),
        })
    }

    fn version(&self) -> u32 {
        self.version
    }

    fn request(&self, request: &Request) -> storage::Result<(Response, Vec<OwnedFd>)> {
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

        let response = match reply_rx.recv() {
            Ok(result) => result?,
            Err(mpsc::RecvError) => return Err(self.shared.terminal_error()),
        };
        match response {
            (Response::Error { kind, message }, _) => Err(storage::Error::Server { kind, message }),
            other => Ok(other),
        }
    }

    fn wait_task(&self, task: u64) -> storage::Result<(u64, TaskStatus)> {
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

    fn enable_events(&self) {
        self.shared.events.enable();
    }

    fn recv_event(&self) -> Option<Event> {
        self.shared.events.recv()
    }

    fn stop_events(&self) {
        self.shared.events.stop();
    }

    fn reserve(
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

    fn window_begin(&self, gpu: [u8; 16]) -> storage::Result<()> {
        if self.version < 51 {
            return Err(storage::Error::Protocol(format!(
                "the server speaks protocol version {}, which does not serve window_begin (51 required)",
                self.version
            )));
        }
        match self.request(&Request::WindowBegin { gpu })?.0 {
            Response::WindowEntered => Ok(()),
            other => Err(unexpected_response("window_begin", &other)),
        }
    }

    fn window_end(
        &self,
        gpu: [u8; 16],
        total: u64,
        tag: StorageTag,
        bytes: u64,
    ) -> storage::Result<Usage> {
        if self.version < 51 {
            return Err(storage::Error::Protocol(format!(
                "the server speaks protocol version {}, which does not serve window_end (51 required)",
                self.version
            )));
        }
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

    fn request_reclaim(&self, gpu: [u8; 16], bytes: u64) -> storage::Result<u64> {
        if self.version < 51 {
            return Err(storage::Error::Protocol(format!(
                "the server speaks protocol version {}, which does not serve request_reclaim (51 required)",
                self.version
            )));
        }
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

fn unexpected_response(request: &str, response: &Response) -> storage::Error {
    storage::Error::Protocol(format!("{request} was responded with {response:?}"))
}

fn decode_tensors(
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

/// Per-GPU Storage Server reclaim context read in one `usage(vec![gpu])` round-trip.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ReclaimGpuInfo {
    /// Calibrated host-link transfer rate (`bytes/s`) reported by the Storage Server for `gpu`.
    pub host_link_bytes_per_second: Option<u64>,
    /// [`Segment`]s on `gpu` currently held by more than one epoch (`epochs.len() > 1`).
    /// Releasing a shared segment from one epoch frees 0 physical GPU bytes in the ledger.
    pub shared_cache_segments: BTreeSet<Segment>,
    /// Whether another epoch of this deployment currently holds any GPU reservation on `gpu`.
    pub has_other_epoch: bool,
}

/// Dedicated Storage Server connection implementing [`StorageAccounting`] for a serving rank's GPU.
///
/// Uses its own server-side `WindowOwner` connection identity so `WindowEnd` settles directly
/// against the measurement window's owner while still running over [`FullDuplex`].
struct ServingAccounting {
    this: Arc<StorageClient>,
    tag: StorageTag,
    gpu: [u8; 16],
    total: u64,
    client: FullDuplex,
}

impl ServingAccounting {
    /// Zeroes this slot's process-owned reservations on BOTH its main rank connection (`this`:
    /// `StorageTag::Private` / any fallback `Process`) and its dedicated measurement-window
    /// connection (`client`: `StorageTag::Process`) before either socket closes, so
    /// `StorageServer::DisconnectProc` records `0` `lost` bytes on both connections.
    fn clear_reservations(&self) {
        let _ = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Process, 0), (self.tag, 0)],
        );
        let _ = self.client.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(StorageTag::Process, 0)],
        );
    }

    /// Re-books the live process's `StorageTag::Private` onto this surviving slot's main rank
    /// connection (`this`) and routes `StorageTag::Process` strictly through its dedicated window
    /// connection (`WindowBegin`/`WindowEnd`) so `StorageTag::Process` never leaves a stale peak
    /// on the main rank connection that would mask later `settle_process` reductions.
    fn sync_survivor(&self, device: DeviceId) {
        let private = platform::private::reserved_bytes(device);
        let _ = self.this.inner.transport.reserve(
            self.gpu,
            self.total,
            None,
            None,
            vec![(self.tag, private)],
        );
        let process = platform::private::process_bytes(device);
        if let Ok(window) = platform::private::MeasuredWindow::enter(
            device,
            platform::private::StorageTag::Process,
            process,
        ) {
            let _ = window.settle_total(process);
        }
    }
}

impl StorageAccounting for ServingAccounting {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.this
            .reserve_tag(device, self.total, self.tag, bytes)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.client
            .window_end(self.gpu, self.total, tag, bytes)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
        match self.client.request_reclaim(self.gpu, bytes) {
            Ok(freed) => Ok(freed > 0),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }) => Ok(false),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }
}

/// Process-wide per-device multiplexer keeping `platform::private` accounting live across
/// overlapping `EpochSlot`s inside one `hlse engine` host.
///
/// When an earlier epoch slot shuts down while a successor slot is still serving on `device`:
/// 1. the retiring slot zeroes its own `StorageTag::Process` and `StorageTag::Private` entries at
///    the Storage Server before its worker socket closes so `DisconnectProc` leaves `0` bytes in
///    `lost` and immediately releases that retiring epoch's `ProcessQuota`;
/// 2. the hub transfers active `StorageAccounting` ownership to the surviving slot and re-books
///    current process/private bytes onto the surviving slot's `StorageClient`;
/// 3. `platform::private`'s underlying `AccountingGuard` drops only when the last slot on `device`
///    exits.
///
/// `window_holder` pins the exact slot backend that called [`StorageAccounting::begin_window`] so
/// the paired [`StorageAccounting::end_window`] always routes to the same Storage Server
/// `WindowOwner` even if a sibling slot registers or exits while the window is open.
struct DeviceAccountingHub<B: StorageAccounting = ServingAccounting> {
    device: DeviceId,
    slots: Mutex<Vec<(u64, u64, Arc<B>)>>,
    window_holder: Mutex<Option<Arc<B>>>,
    platform_guard: Mutex<Option<AccountingGuard>>,
}

impl DeviceAccountingHub<ServingAccounting> {
    fn for_device(device: DeviceId) -> Arc<Self> {
        static HUBS: OnceLock<Mutex<BTreeMap<i32, Arc<DeviceAccountingHub>>>> = OnceLock::new();
        let map = HUBS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut guard = lock(map);
        Arc::clone(guard.entry(device.0).or_insert_with(|| {
            Arc::new(Self {
                device,
                slots: Mutex::new(Vec::new()),
                window_holder: Mutex::new(None),
                platform_guard: Mutex::new(None),
            })
        }))
    }
}

impl<B: StorageAccounting> DeviceAccountingHub<B> {
    fn active(&self) -> platform::Result<Arc<B>> {
        lock(&self.slots)
            .last()
            .map(|(_, _, backend)| Arc::clone(backend))
            .ok_or_else(|| {
                platform::Error::InvalidArgument(format!(
                    "no active epoch slot accounting registered for {}",
                    self.device
                ))
            })
    }
}

impl<B: StorageAccounting> StorageAccounting for DeviceAccountingHub<B> {
    fn charge(&self, device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.active()?.charge(device, bytes)
    }

    fn begin_window(&self, device: DeviceId) -> platform::Result<()> {
        let slot = self.active()?;
        slot.begin_window(device)?;
        *lock(&self.window_holder) = Some(slot);
        Ok(())
    }

    fn end_window(&self, device: DeviceId, tag: StorageTag, bytes: u64) -> platform::Result<()> {
        let slot = match lock(&self.window_holder).take() {
            Some(slot) => slot,
            None => self.active()?,
        };
        slot.end_window(device, tag, bytes)
    }

    fn reclaim(&self, device: DeviceId, bytes: u64) -> platform::Result<bool> {
        self.active()?.reclaim(device, bytes)
    }
}

static NEXT_ACCOUNTING_TOKEN: AtomicU64 = AtomicU64::new(1);

/// RAII accounting registration for one rank of one `EpochSlot` (or a standalone sanitizer child).
pub(crate) struct SlotAccountingGuard(SlotAccountingKind);

enum SlotAccountingKind {
    /// Standalone non-MPS sanitizer process directly owning `platform::private::AccountingGuard`.
    Standalone { _guard: AccountingGuard },
    /// Co-resident serving `EpochSlot` registered in [`DeviceAccountingHub`].
    Multiplexed {
        hub: Arc<DeviceAccountingHub>,
        token: u64,
    },
}

impl Drop for SlotAccountingGuard {
    fn drop(&mut self) {
        let SlotAccountingKind::Multiplexed { hub, token } = &self.0 else {
            return;
        };
        // Flush deferred CUDA unmaps (`GraphPool`, `VirtualRange`, `PhysicalAllocation`) before
        // detaching this slot so its `GraphPool` zeroing, `PrivateReservation` drops, and
        // `created_bytes` decrements complete before we sample `reserved_bytes` for the survivor.
        let _ = platform::reclaim::flush();
        let (removed, survivor) = {
            // Wait for any active in-process `MeasuredWindow` on `hub.device` to complete before
            // detaching the retiring slot, then release the local window lock prior to RPCs.
            let _window = platform::private::lock_device_window(hub.device);
            let mut slots = lock(&hub.slots);
            let removed = slots
                .iter()
                .position(|(t, _, _)| *t == *token)
                .map(|idx| slots.remove(idx).2);
            let survivor = slots.last().map(|(_, _, b)| Arc::clone(b));
            (removed, survivor)
        };
        // Zero the retiring slot's process/private reservations on BOTH its main and dedicated
        // window connections BEFORE they disconnect so `StorageServer::DisconnectProc` records `0`
        // `lost` bytes and immediately deducts that retiring session's `ProcessQuota`.
        if let Some(retiring) = removed {
            retiring.clear_reservations();
        }
        if let Some(survivor) = survivor {
            // Re-book live `Private` on the surviving slot's main connection and `Process`
            // strictly through the dedicated window connection so later `settle_process` calls
            // can lower `Item::Process` without hitting a stale peak on the main connection.
            survivor.sync_survivor(hub.device);
        } else {
            // Last slot on this device exited: release the underlying `platform::private` hook.
            drop(lock(&hub.platform_guard).take());
        }
    }
}

/// Dedicated Storage Server connection for a shadow sandbox worker's GPU, combining both private
/// VMM allocations (`charge`) and driver-measured context/module bytes (`end_window`) into the
/// single [`StorageTag::Sanitizer`] reservation (outside deployment quota, bounded by whole-GPU
/// room).
struct ShadowAccounting {
    gpu: [u8; 16],
    total: u64,
    private_bytes: AtomicU64,
    driver_bytes: AtomicU64,
    client: FullDuplex,
}

impl StorageAccounting for ShadowAccounting {
    fn charge(&self, _device: DeviceId, bytes: u64) -> platform::Result<()> {
        self.private_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.driver_bytes.load(Ordering::Acquire));
        self.client
            .reserve(
                self.gpu,
                self.total,
                None,
                None,
                vec![(StorageTag::Sanitizer, total_shadow)],
            )
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
        self.client
            .window_begin(self.gpu)
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn end_window(&self, _device: DeviceId, _tag: StorageTag, bytes: u64) -> platform::Result<()> {
        self.driver_bytes.store(bytes, Ordering::Release);
        let total_shadow = bytes.saturating_add(self.private_bytes.load(Ordering::Acquire));
        self.client
            .window_end(self.gpu, self.total, StorageTag::Sanitizer, total_shadow)
            .map(|_| ())
            .map_err(|error| platform::Error::InvalidArgument(error.to_string()))
    }

    fn reclaim(&self, _device: DeviceId, bytes: u64) -> platform::Result<bool> {
        match self.client.request_reclaim(self.gpu, bytes) {
            Ok(freed) => Ok(freed > 0),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                ..
            }) => Ok(false),
            Err(error) => Err(platform::Error::InvalidArgument(error.to_string())),
        }
    }
}

/// Fast local bookkeeping held beside the full-duplex transport; NEVER locked across RPCs.
struct LocalState {
    /// The GPU UUID of each device the rank addressed, by ordinal.
    gpus: BTreeMap<i32, [u8; 16]>,
    /// The exclusive storages the rank took and maps.
    taken: BTreeSet<Key>,
    /// All keys retained by this rank's `(scope, epoch)` at the Storage Server when
    /// `retained_synced` is true, allowing `release_keys` to send `retain` directly without a
    /// full-server `list()` round trip.
    retained: BTreeSet<Key>,
    retained_synced: bool,
    /// Locations outside the rank's own whose copies it retains: another GPU of the host whose
    /// retained weights the rank's derivations read ([`StorageClient::record_retained_at`]).
    elsewhere: BTreeSet<Location>,
    /// Live segmented [`Storage`] weak handles keyed by base VA so `restore_many` and
    /// `import_existing_segments` can pin keepalives in [`host_buffers()`] without extending
    /// storage lifetime past `Arena::drop`.
    storages: HashMap<u64, Weak<Storage>>,
    /// Registrations placed by this rank in [`host_buffers()`] for in-process zero-IPC P2P copies,
    /// automatically unregistered on segment give-back or client drop.
    buffer_tokens: HashMap<(Key, [u8; 16]), u64>,
}

impl Drop for LocalState {
    fn drop(&mut self) {
        let registry = host_buffers();
        for ((key, gpu), token) in self.buffer_tokens.drain() {
            registry.unregister(key, gpu, token);
        }
    }
}

impl LocalState {
    /// Where the rank's retained storage lies: the GPUs it addressed, host storage, and the
    /// other locations whose copies it retains.
    fn locations(&self) -> Vec<Location> {
        let mut locations: Vec<Location> = self
            .gpus
            .values()
            .map(|gpu| Location::Device { gpu: *gpu })
            .chain(std::iter::once(Location::Host { numa_node: None }))
            .collect();
        for location in &self.elsewhere {
            if !locations.contains(location) {
                locations.push(*location);
            }
        }
        locations
    }
}

impl StorageClient {
    /// Connects to the Storage Server at `socket` as the head of `epoch` of `deployment`: the
    /// main process of the engine its daemon started at launch `generation`
    /// (`EngineArgs::engine`), whose ranks state the same generation. The generation names the
    /// engine's session among those of its epoch (a standby's beside the serving engine's).
    /// The head states `claim`, the token of the claim its daemon holds at that server
    /// ([`StorageLaunch::claim`]): the server opens the engine's session only under the
    /// deployment's current claim.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or refuses the head.
    pub fn connect_head(
        socket: &Path,
        deployment: &str,
        epoch: u64,
        generation: u64,
        claim: [u8; 16],
    ) -> anyhow::Result<Self> {
        let role = Role::Head {
            deployment: deployment.to_owned(),
            epoch,
            generation,
            claim: Some(Claim(claim)),
        };
        let client = Client::connect(socket, role).with_context(|| {
            format!(
                "connecting to the Storage Server at {} as the head of epoch {epoch}",
                socket.display()
            )
        })?;

        Self::over(client, deployment.to_owned(), None, epoch, None, true)
            .context("starting full-duplex Storage Server head transport")
    }

    /// Connects as rank `rank` of worker group `group`, started by the group's launch
    /// `generation`, to the server `launch` names.
    ///
    /// # Errors
    ///
    /// When the server cannot be reached or refuses the rank.
    pub fn connect_rank(
        launch: &StorageLaunch,
        group: &str,
        rank: u32,
        generation: u64,
    ) -> Result<Arc<Self>> {
        let scope = Scope {
            deployment: launch.deployment.clone(),
            group: group.to_owned(),
            rank,
        };
        let role = Role::Worker {
            scope: scope.clone(),
            generation,
            claim: Claim(launch.claim),
            epoch: launch.epoch,
        };
        let socket = PathBuf::from(&launch.socket);
        let client = Client::connect(&socket, role.clone())
            .map_err(|error| storage_error("connecting to the storage server", error))?;

        Ok(Arc::new(
            Self::over(
                client,
                launch.deployment.clone(),
                Some(scope),
                launch.epoch,
                Some((socket, role)),
                false,
            )
            .map_err(|error| storage_error("starting full-duplex storage transport", error))?,
        ))
    }

    /// The client over `client`, a connection of `deployment` in `epoch`, of the rank of `scope`
    /// or, without one, of the head.
    fn over(
        client: Client,
        deployment: String,
        scope: Option<Scope>,
        epoch: u64,
        window_launch: Option<(PathBuf, Role)>,
        buffer_events: bool,
    ) -> storage::Result<Self> {
        let transport = FullDuplex::from_client(client, buffer_events)?;
        Ok(Self {
            inner: Arc::new(StorageClientInner {
                deployment,
                scope,
                epoch,
                transport,
                local: Mutex::new(LocalState {
                    gpus: BTreeMap::new(),
                    taken: BTreeSet::new(),
                    retained: BTreeSet::new(),
                    retained_synced: false,
                    elsewhere: BTreeSet::new(),
                    storages: HashMap::new(),
                    buffer_tokens: HashMap::new(),
                }),
                session: RwLock::new(None),
                window_launch,
            }),
        })
    }

    /// Registers `device` with `platform::private` so every private VMM allocation
    /// (`StorageTag::Private` or `StorageTag::Sanitizer`) pre-books against the Storage Server
    /// before `cuMemCreate` and every [`platform::private::MeasuredWindow`] serializes through a
    /// dedicated Storage Server connection without deadlocking on `self.state`.
    ///
    /// Serving ranks register into the per-device [`DeviceAccountingHub`] (one entry per distinct
    /// epoch on `device`) so co-resident `EpochSlot`s seamlessly share `platform::private` and a
    /// retiring slot cleanly zeroes its own `ProcessQuota` without tearing down accounting for
    /// surviving slots. Returns `Ok(None)` if another rank of the same epoch already registered
    /// `device`.
    pub(crate) fn register_private_device(
        self: &Arc<Self>,
        device: DeviceId,
        tag: StorageTag,
    ) -> Result<Option<SlotAccountingGuard>> {
        let Some((socket, role)) = self.inner.window_launch.clone() else {
            return Ok(None);
        };
        let gpu = self.gpu(device)?;
        let total = device.total_memory()?;
        let this = Arc::clone(self);

        if tag == StorageTag::Sanitizer {
            let guard = platform::private::register_if_unregistered(device, move || {
                let dedicated = Client::connect(&socket, role)
                    .and_then(|c| FullDuplex::from_client(c, false))
                    .map_err(|error| platform::Error::InvalidArgument(error.to_string()))?;
                Ok(Arc::new(ShadowAccounting {
                    gpu,
                    total,
                    private_bytes: AtomicU64::new(0),
                    driver_bytes: AtomicU64::new(0),
                    client: dedicated,
                }) as Arc<dyn StorageAccounting>)
            })?;
            return Ok(guard.map(|guard| {
                SlotAccountingGuard(SlotAccountingKind::Standalone { _guard: guard })
            }));
        }

        let hub = DeviceAccountingHub::for_device(device);
        if lock(&hub.slots)
            .iter()
            .any(|(_, epoch, _)| *epoch == self.inner.epoch)
        {
            return Ok(None);
        }
        let dedicated = Client::connect(&socket, role)
            .and_then(|c| FullDuplex::from_client(c, false))
            .map_err(|error| storage_error("connecting dedicated accounting client", error))?;
        let backend = Arc::new(ServingAccounting {
            this,
            tag,
            gpu,
            total,
            client: dedicated,
        });
        let token = NEXT_ACCOUNTING_TOKEN.fetch_add(1, Ordering::Relaxed);
        {
            let mut slots = lock(&hub.slots);
            if slots.iter().any(|(_, epoch, _)| *epoch == self.inner.epoch) {
                return Ok(None);
            }
            slots.push((token, self.inner.epoch, backend));
        }
        {
            let mut platform_guard = lock(&hub.platform_guard);
            if platform_guard.is_none() {
                let hub_backend: Arc<dyn StorageAccounting> =
                    Arc::clone(&hub) as Arc<dyn StorageAccounting>;
                match platform::private::register(device, hub_backend) {
                    Ok(guard) => *platform_guard = Some(guard),
                    Err(error) => {
                        lock(&hub.slots).retain(|(t, _, _)| *t != token);
                        return Err(error.into());
                    }
                }
            }
        }
        Ok(Some(SlotAccountingGuard(SlotAccountingKind::Multiplexed {
            hub,
            token,
        })))
    }

    /// Reports completion (or Transfer Server fallback) of a same-PID [`Event::LocalCopy`] task
    /// delegated to this engine head (`Request::LocalCopyDone`).
    pub(crate) fn local_copy_done(&self, number: u64, ok: bool, fallback: bool) -> Result<()> {
        let version = self.inner.transport.version();
        if version < storage::protocol::LOCAL_COPY_VERSION {
            return Err(storage_error(
                "reporting local copy completion",
                storage::Error::Protocol(format!(
                    "the server speaks protocol version {version}, which does not serve \
                     local_copy_done ({} required)",
                    storage::protocol::LOCAL_COPY_VERSION,
                )),
            ));
        }
        match self
            .inner
            .transport
            .request(&Request::LocalCopyDone {
                number,
                ok,
                fallback,
            })
            .map_err(|error| storage_error("reporting local copy completion", error))?
            .0
        {
            Response::LocalCopyNoted => Ok(()),
            other => Err(storage_error(
                "reporting local copy completion",
                unexpected_response("local_copy_done", &other),
            )),
        }
    }

    /// Registers a mapped KV segment part in the process-wide [`host_buffers()`] address table so
    /// sibling co-resident epochs inside this `hlse engine` host can resolve same-PID `LocalCopy`
    /// spans without IPC handle export/import.
    #[expect(
        clippy::too_many_arguments,
        reason = "segment registration maps storage identity, device, VA range, and writability"
    )]
    fn register_segment_buffer(
        local: &mut LocalState,
        key: Key,
        gpu: [u8; 16],
        device: DeviceId,
        storage: &Arc<Storage>,
        part_offset: u64,
        part_len: u64,
        dual_ro: bool,
    ) {
        if part_len == 0 {
            return;
        }
        let read_ptr = storage.address().saturating_add(part_offset);
        let write_ptr = if dual_ro {
            storage
                .write_lease_at(part_offset, part_len)
                .ok()
                .map(|lease| {
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "base-private CopyEngine destination for in-process LocalCopy; \
                                  never exposed to ops tensors or package handles"
                    )]
                    // SAFETY: `LiveDeviceBuffer` holds `Arc::clone(storage)` as its keepalive, so
                    // the base-private VA stays reserved and valid while the registry entry lives.
                    unsafe {
                        lease.launch_address()
                    }
                })
        } else {
            None
        };
        let registry = host_buffers();
        if let Some(prev) = local.buffer_tokens.remove(&(key, gpu)) {
            registry.unregister(key, gpu, prev);
        }
        let keepalive: Arc<dyn std::any::Any + Send + Sync> =
            Arc::clone(storage) as Arc<dyn std::any::Any + Send + Sync>;
        let token = registry.register_raw(
            key,
            LiveDeviceBuffer::new(device, gpu, read_ptr, write_ptr, part_len, keepalive),
        );
        local.buffer_tokens.insert((key, gpu), token);
    }

    /// Updates a single process-owned ledger tag without changing the deployment's quota limit.
    fn reserve_tag(&self, device: DeviceId, total: u64, tag: StorageTag, bytes: u64) -> Result<()> {
        let gpu = self.gpu(device)?;
        self.inner
            .transport
            .reserve(gpu, total, None, None, vec![(tag, bytes)])
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "the {} storage on {device} does not fit its quota: {message}",
                    tag.name()
                )),
                error => storage_error("reserving private device storage", error),
            })?;
        Ok(())
    }

    /// The group name of this rank's scope, when this is a rank connection.
    pub(crate) fn scope_group(&self) -> Option<String> {
        self.inner.scope.as_ref().map(|scope| scope.group.clone())
    }

    /// The rank ordinal of this rank's scope, when this is a rank connection.
    pub(crate) fn scope_rank(&self) -> Option<u32> {
        self.inner.scope.as_ref().map(|scope| scope.rank)
    }

    /// Whether this connection carries `expected` as its rank scope.
    pub fn has_scope(&self, expected: &Scope) -> bool {
        self.inner.scope.as_ref() == Some(expected)
    }

    /// Builds a [`CapacityPlanner`] for this rank's scope and epoch under `quota`.
    pub(crate) fn capacity_planner(
        &self,
        quota: &Quota,
        kept: u64,
        process: u64,
        free: u64,
    ) -> Result<CapacityPlanner> {
        let scope = self.rank_scope()?;
        CapacityPlanner::from_quota(quota, scope, self.inner.epoch, kept, process, free)
    }

    /// The scope of the rank whose connection this is, which keys what it retains.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] on the head's connection, which retains nothing of a scope.
    fn rank_scope(&self) -> Result<&Scope> {
        self.inner.scope.as_ref().ok_or_else(|| {
            Error::Invalid("the head's connection retains no storage of a rank".to_owned())
        })
    }

    /// The connection's epoch.
    pub fn epoch(&self) -> u64 {
        self.inner.epoch
    }

    /// The deployment the connection belongs to.
    pub fn deployment(&self) -> &str {
        &self.inner.deployment
    }

    /// Lists all storages and tensors held by the host's Storage Server.
    pub fn list(&self, what: &str) -> Result<storage::Listing> {
        self.list_raw().map_err(|error| storage_error(what, error))
    }

    fn list_raw(&self) -> storage::Result<storage::Listing> {
        match self.inner.transport.request(&Request::List)?.0 {
            Response::Listing(listing) => Ok(*listing),
            other => Err(unexpected_response("list", &other)),
        }
    }

    /// Reads the copies of `keys` at `at` (every location when empty) in `mode`.
    pub fn get(
        &self,
        what: &str,
        keys: Vec<Key>,
        mode: Mode,
        at: Vec<Location>,
    ) -> Result<(Tensors, Vec<OwnedFd>)> {
        self.get_raw(keys, mode, at)
            .map_err(|error| storage_error(what, error))
    }

    fn get_raw(
        &self,
        keys: Vec<Key>,
        mode: Mode,
        at: Vec<Location>,
    ) -> storage::Result<(Tensors, Vec<OwnedFd>)> {
        decode_tensors(
            self.inner
                .transport
                .request(&Request::Get { keys, mode, at })?,
        )
    }

    /// Allocates one storage of at least `bytes` at `location`.
    pub(crate) fn allocate(
        &self,
        what: &str,
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> Result<(u64, StorageRecord, OwnedFd)> {
        self.allocate_raw(location, bytes, segment)
            .map_err(|error| storage_error(what, error))
    }

    fn allocate_raw(
        &self,
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> storage::Result<(u64, StorageRecord, OwnedFd)> {
        match self.inner.transport.request(&Request::Allocate {
            location,
            bytes,
            segment,
        })? {
            (Response::Allocated { storage, record }, descriptors) => {
                let mut descriptors = descriptors.into_iter();
                match (descriptors.next(), descriptors.next()) {
                    (Some(descriptor), None) => Ok((storage, record, descriptor)),
                    _ => Err(storage::Error::Protocol(
                        "an allocation arrived without its one descriptor".to_owned(),
                    )),
                }
            }
            (other, _) => Err(unexpected_response("allocate", &other)),
        }
    }

    /// Allocates a batch of storages atomically at `location` (Protocol v53+).
    pub(crate) fn allocate_batch(
        &self,
        what: &str,
        location: Location,
        sizes: Vec<u64>,
    ) -> Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        self.allocate_batch_raw(location, sizes)
            .map_err(|error| storage_error(what, error))
    }

    /// Like [`Self::allocate_batch`], surfacing [`ErrorKind::Quota`] refusals as `Ok(Err(message))`.
    #[expect(
        clippy::type_complexity,
        reason = "separates transport failure from server Quota refusal without a wrapper type"
    )]
    pub(crate) fn allocate_batch_within_quota(
        &self,
        what: &str,
        location: Location,
        sizes: Vec<u64>,
    ) -> Result<std::result::Result<Vec<(u64, StorageRecord, OwnedFd)>, String>> {
        match self.allocate_batch_raw(location, sizes) {
            Ok(granted) => Ok(Ok(granted)),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => Ok(Err(message)),
            Err(error) => Err(storage_error(what, error)),
        }
    }

    fn allocate_batch_raw(
        &self,
        location: Location,
        sizes: Vec<u64>,
    ) -> storage::Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let version = self.inner.transport.version();
        if version < 53 {
            return Err(storage::Error::Protocol(format!(
                "allocate_batch requires protocol version 53 (agreed version {version})"
            )));
        }
        let expected = sizes.len();
        match self
            .inner
            .transport
            .request(&Request::AllocateBatch { location, sizes })?
        {
            (Response::AllocatedBatch { storages }, descriptors) => {
                if storages.len() != expected || descriptors.len() != expected {
                    return Err(storage::Error::Protocol(format!(
                        "allocate_batch returned {} records and {} descriptors for {expected} requested",
                        storages.len(),
                        descriptors.len()
                    )));
                }
                Ok(storages
                    .into_iter()
                    .zip(descriptors)
                    .map(|((storage, record), descriptor)| (storage, record, descriptor))
                    .collect())
            }
            (other, _) => Err(unexpected_response("allocate_batch", &other)),
        }
    }

    /// Publishes `tensors` backed by `storages` (or frees `storages` when `tensors` is empty).
    pub(crate) fn put(
        &self,
        what: &str,
        storages: Vec<u64>,
        tensors: Vec<TensorRecord>,
    ) -> Result<()> {
        self.put_raw(storages, tensors)
            .map_err(|error| storage_error(what, error))
    }

    fn put_raw(&self, storages: Vec<u64>, tensors: Vec<TensorRecord>) -> storage::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Put { storages, tensors })?
            .0
        {
            Response::Put => Ok(()),
            other => Err(unexpected_response("put", &other)),
        }
    }

    /// Retains `keys` at `at` (every location when empty), releasing other retained tensors there.
    pub(crate) fn retain(&self, what: &str, keys: Vec<Key>, at: Vec<Location>) -> Result<u64> {
        self.retain_raw(keys, at)
            .map_err(|error| storage_error(what, error))
    }

    fn retain_raw(&self, keys: Vec<Key>, at: Vec<Location>) -> storage::Result<u64> {
        match self
            .inner
            .transport
            .request(&Request::Retain { keys, at })?
            .0
        {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected_response("retain", &other)),
        }
    }

    fn unretain_raw(&self, keys: Vec<Key>, at: Vec<Location>) -> storage::Result<u64> {
        let version = self.inner.transport.version();
        if version < 56 {
            return Err(storage::Error::Protocol(format!(
                "unretain requires protocol version 56 (agreed version {version})"
            )));
        }
        match self
            .inner
            .transport
            .request(&Request::Unretain { keys, at })?
            .0
        {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected_response("unretain", &other)),
        }
    }

    /// Derives `tensors` via Transfer Server `spans` in `rounds`, surfacing quota refusals as
    /// `Ok(Err(message))`.
    pub(crate) fn derive_within_quota(
        &self,
        what: &str,
        tensors: Vec<(Location, TensorRecord)>,
        spans: Vec<Span>,
        rounds: Rounds,
    ) -> Result<std::result::Result<u64, String>> {
        let request = Request::Derive {
            tensors,
            spans,
            rounds,
        };
        match self.inner.transport.request(&request) {
            Ok((Response::Derived { bytes }, _)) => Ok(Ok(bytes)),
            Ok((other, _)) => Err(storage_error(what, unexpected_response("derive", &other))),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => Ok(Err(message)),
            Err(error) => Err(storage_error(what, error)),
        }
    }

    /// Submits `spans` as one transfer task and blocks until `Event::TaskEnded` reports its outcome.
    pub(crate) fn copy_and_wait(
        &self,
        what: &str,
        spans: Vec<Span>,
        priority: Priority,
        update: u64,
    ) -> Result<(u64, u64, TaskStatus)> {
        let task = match self
            .inner
            .transport
            .request(&Request::Submit {
                spans,
                priority,
                update,
            })
            .map_err(|error| storage_error(what, error))?
            .0
        {
            Response::Submitted { task } => task,
            other => {
                return Err(storage_error(what, unexpected_response("submit", &other)));
            }
        };
        let (bytes, status) = self
            .inner
            .transport
            .wait_task(task)
            .map_err(|error| storage_error(what, error))?;
        Ok((task, bytes, status))
    }

    /// Opens a Transfer Server GPU-context session covering `gpus`.
    pub(crate) fn open_transfer_session(&self, what: &str, gpus: Vec<[u8; 16]>) -> Result<u64> {
        self.open_session_raw(gpus)
            .map_err(|error| storage_error(what, error))
    }

    fn open_session_raw(&self, gpus: Vec<[u8; 16]>) -> storage::Result<u64> {
        match self
            .inner
            .transport
            .request(&Request::OpenSession { gpus })?
            .0
        {
            Response::SessionOpened { session } => Ok(session),
            other => Err(unexpected_response("open session", &other)),
        }
    }

    /// Closes a Transfer Server GPU-context session.
    pub(crate) fn close_transfer_session(&self, what: &str, session: u64) -> Result<()> {
        self.close_session_raw(session)
            .map_err(|error| storage_error(what, error))
    }

    fn close_session_raw(&self, session: u64) -> storage::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::CloseSession { session })?
            .0
        {
            Response::SessionClosed => Ok(()),
            other => Err(unexpected_response("close session", &other)),
        }
    }

    /// Reads the shared tensors and weights manifests retained by peer Storage Server `endpoint`.
    pub(crate) fn peer_weights(&self, what: &str, endpoint: String) -> Result<RetainedWeights> {
        let version = self.inner.transport.version();
        if version < 45 {
            return Err(storage_error(
                what,
                storage::Error::Protocol(format!(
                    "the server speaks protocol version {version}, which does not serve peer \
                     weights (45 required)"
                )),
            ));
        }
        match self
            .inner
            .transport
            .request(&Request::PeerWeights { endpoint })
            .map_err(|error| storage_error(what, error))?
            .0
        {
            Response::Weights(weights) => Ok(weights),
            other => Err(storage_error(
                what,
                unexpected_response("peer_weights", &other),
            )),
        }
    }

    fn usage_raw(&self, gpus: Vec<[u8; 16]>) -> storage::Result<Usage> {
        match self.inner.transport.request(&Request::Usage { gpus })?.0 {
            Response::Usage(usage) => Ok(usage),
            other => Err(unexpected_response("usage", &other)),
        }
    }

    fn locations(&self) -> Vec<Location> {
        lock(&self.inner.local).locations()
    }

    /// The UUID of `device`, which the keys and records of its storage name.
    pub(super) fn gpu(&self, device: DeviceId) -> Result<[u8; 16]> {
        if let Some(&uuid) = lock(&self.inner.local).gpus.get(&device.0) {
            return Ok(uuid);
        }
        let uuid = device.uuid()?.0;
        lock(&self.inner.local).gpus.insert(device.0, uuid);
        Ok(uuid)
    }

    /// Records keys retained at the Storage Server, keeping the local retention set complete so
    /// [`Self::release_keys`] avoids full-server `list()` round trips.
    pub(crate) fn record_retained(&self, keys: impl IntoIterator<Item = Key>) {
        lock(&self.inner.local).retained.extend(keys);
    }

    /// [`Self::record_retained`] for copies at `location`, which may lie outside the rank's own
    /// locations (another GPU of the host): every later restatement of what the rank retains
    /// names that location, so it keeps those copies until the rank releases them.
    pub(crate) fn record_retained_at(
        &self,
        keys: impl IntoIterator<Item = Key>,
        location: Location,
    ) {
        let mut local = lock(&self.inner.local);
        local.retained.extend(keys);
        local.elsewhere.insert(location);
    }

    /// Ends the epoch's retention of `keys` at the rank's locations, as the rank doing `doing`.
    pub(super) fn end_retention(&self, keys: &BTreeSet<Key>, doing: &str) -> Result<()> {
        self.release_keys(keys, doing)
    }

    /// The key of an exclusive storage of the rank: the digest of its scope, the epoch of its
    /// region's memory (the rank's own for a storage of no segmented region), its name, its
    /// length and its GPU. It covers the storage's shape only, so every epoch that names the
    /// region, and a restart of the epoch, maps the storage again whatever else changed.
    fn exclusive_key(&self, config: &ExclusiveConfig<'_>, gpu: &[u8; 16]) -> Result<Key> {
        Ok(storage::key::exclusive(
            self.rank_scope()?,
            config.name,
            config.bytes as u64,
            gpu,
            config.epoch.unwrap_or(self.inner.epoch),
        ))
    }

    /// The key of one part of a segmented storage, as the exclusive storage
    /// `{name}#{column}/{ordinal}` of the part's length that the segment's epoch created.
    fn part_key(&self, name: &str, part: &SegmentPart, gpu: &[u8; 16]) -> Result<Key> {
        Ok(storage::key::exclusive(
            self.rank_scope()?,
            &segment_name(name, part),
            part.length as u64,
            gpu,
            part.segment.epoch,
        ))
    }

    /// The scope's retained device bytes on `device`, which NVML attributes to no process: the
    /// bytes of the storages the rank uses (its weights and the exclusive storages it took), and
    /// the bytes of the exclusive storages a predecessor left that the rank has not taken.
    ///
    /// The owners take the second again, or release them when their shape changed, before
    /// allocating storage of their own, so a rank sizing its memory counts the first as its
    /// own and the second as free.
    pub(crate) fn scope_bytes(&self, device: DeviceId) -> Result<(u64, u64)> {
        let scope = self.rank_scope()?;
        let gpu = self.gpu(device)?;
        let listing = self.list("listing the storage server")?;

        let total: u64 = listing
            .device_bytes
            .iter()
            .filter(|entry| {
                entry.gpu == Some(gpu) && entry.scope == *scope && entry.epoch == self.inner.epoch
            })
            .map(|entry| entry.bytes)
            .sum();

        let untaken = {
            let local = lock(&self.inner.local);
            untaken_device_bytes(&listing, scope, self.inner.epoch, gpu, &local.taken).min(total)
        };

        Ok((total.saturating_sub(untaken), untaken))
    }

    /// Releases the exclusive storages a predecessor left that no owner of this rank took and
    /// that `taking` does not take now, of the owner `owner` alone when it names one.
    fn release_untaken(&self, taking: &BTreeSet<Key>, owner: Option<&str>) -> Result<()> {
        let listing = self.list("listing the storage server")?;

        let (keep, untaken, at) = {
            let local = lock(&self.inner.local);
            let mut keep = Vec::new();
            let mut untaken = 0usize;
            for tensor in listing.tensors.iter().filter(|tensor| self.retains(tensor)) {
                if tensor.access == Sharing::Private
                    && owner.is_none_or(|owner| storage_of(&tensor.name) == owner)
                    && !local.taken.contains(&tensor.key)
                    && !taking.contains(&tensor.key)
                {
                    untaken += 1;
                } else {
                    keep.push(tensor.key);
                }
            }
            (keep, untaken, local.locations())
        };

        if untaken > 0 {
            self.retain("releasing untaken storages", keep.clone(), at)?;
            tracing::info!(
                released = untaken,
                "released exclusive storages no owner takes again"
            );
        }
        let mut local = lock(&self.inner.local);
        local.retained = keep.into_iter().collect();
        local.retained_synced = true;
        Ok(())
    }

    /// The Storage Server's half of taking the segmented storage of `config`, whose parts are
    /// retained under `keys` in their order.
    fn take_parts(
        &self,
        config: &SegmentedConfig<'_>,
        keys: &[Option<Key>],
    ) -> Result<(Tensors, Vec<OwnedFd>)> {
        let retained_count = keys
            .iter()
            .zip(config.parts)
            .filter(|(key, part)| key.is_some() && part.is_retained())
            .count();
        let wanted: Vec<Key> = keys
            .iter()
            .zip(config.parts)
            .filter_map(|(key, part)| {
                (part.is_retained() && part.create)
                    .then_some(*key)
                    .flatten()
            })
            .collect();
        let has_ungranted = wanted.len() < retained_count;
        let (got, descriptors) = if wanted.is_empty() {
            (
                Tensors {
                    tensors: Vec::new(),
                    storages: Vec::new(),
                    missing: Vec::new(),
                },
                Vec::new(),
            )
        } else {
            self.get(
                "taking a segmented storage",
                wanted,
                Mode::Standby,
                Vec::new(),
            )?
        };

        if (!got.missing.is_empty() || has_ungranted) && retained_count > 0 {
            let taking = got.tensors.iter().map(|tensor| tensor.key).collect();
            self.release_untaken(&taking, Some(config.name))?;
        }
        Ok((got, descriptors))
    }

    /// Ends the epoch's retention of `keys` alone.
    fn release_keys(&self, keys: &BTreeSet<Key>, doing: &str) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }

        let at = self.locations();
        // Protocol v56+ supports `Request::Unretain`, sending only the dropped keys (~150 B)
        // rather than resending every still-retained key (~1 MB of MessagePack arrays) or
        // listing the entire Storage Server on the first give-back.
        if self.inner.transport.version() >= 56 {
            let dropped: Vec<Key> = keys.iter().copied().collect();
            self.unretain_raw(dropped, at)
                .map_err(|error| storage_error(doing, error))?;
            let mut local = lock(&self.inner.local);
            if local.retained_synced {
                for key in keys {
                    local.retained.remove(key);
                }
            }
            return Ok(());
        }

        let synced_keep = {
            let mut local = lock(&self.inner.local);
            if local.retained_synced {
                for key in keys {
                    local.retained.remove(key);
                }
                Some(local.retained.iter().copied().collect::<Vec<_>>())
            } else {
                None
            }
        };
        let keep = match synced_keep {
            Some(keep) => keep,
            None => {
                let listing = self.list("listing the storage server")?;
                let kept: BTreeSet<Key> = listing
                    .tensors
                    .iter()
                    .filter(|tensor| self.retains(tensor) && !keys.contains(&tensor.key))
                    .map(|tensor| tensor.key)
                    .collect();
                let mut local = lock(&self.inner.local);
                local.retained = kept;
                local.retained_synced = true;
                local.retained.iter().copied().collect()
            }
        };

        self.retain(doing, keep, at)?;
        Ok(())
    }

    /// Whether the rank's scope retains `tensor` in the rank's epoch; the head's connection
    /// retains nothing.
    fn retains(&self, tensor: &TensorListing) -> bool {
        tensor.retainers.iter().any(|retainer| {
            self.inner.scope.as_ref() == Some(&retainer.scope) && retainer.epoch == self.inner.epoch
        })
    }

    /// States this epoch's quota of the GPU of `device`, `fraction` of the whole of it.
    pub(crate) fn state_quota(&self, device: DeviceId, fraction: f64) -> Result<bool> {
        let total = device.total_memory()?;

        let quota = self.reserve(device, total, quota_limit(total, fraction), Vec::new())?;
        let replaces =
            self.inner.scope.as_ref().is_some_and(|scope| {
                CapacityPlanner::reserved_by(&quota, scope, self.inner.epoch) > 0
            });
        // A fresh `(scope, epoch)` with zero existing quota reservations has no pre-existing
        // tensors at the Storage Server, so local retention tracking starts synchronized.
        if !replaces && self.inner.scope.is_some() {
            let mut local = lock(&self.inner.local);
            if local.retained.is_empty() {
                local.retained_synced = true;
            }
        }
        Ok(replaces)
    }

    /// The deployment's quota of the GPU of `device`, and what the host admits of new host
    /// storage.
    pub fn usage(&self, device: DeviceId) -> Result<(Quota, HostStorage)> {
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("reading the quota", error))?;

        Ok((self.of_deployment(gpu, usage.quotas), usage.host))
    }

    /// The bytes the ledger counts on the GPU of `device`: every reservation of every quota of
    /// the GPU, each deployment's and the Transfer Server's, whichever epoch holds it.
    pub(crate) fn gpu_ledger(&self, device: DeviceId) -> Result<u64> {
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("reading the GPU's quotas", error))?;

        Ok(usage
            .quotas
            .iter()
            .filter(|quota| quota.gpu == gpu)
            .map(Quota::usage)
            .sum())
    }

    /// Reserves `items` of the rank on the GPU of `device` of `total` bytes, stating the
    /// epoch's limit `quota` there, and returns the deployment's quota of the GPU after it.
    pub(crate) fn reserve(
        &self,
        device: DeviceId,
        total: u64,
        quota: u64,
        items: Vec<(StorageTag, u64)>,
    ) -> Result<Quota> {
        let gpu = self.gpu(device)?;
        let quotas = self
            .inner
            .transport
            .reserve(gpu, total, Some(quota), None, items)
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "the device storage the rank holds on {device} does not fit its quota: \
                     {message}"
                )),
                error => storage_error("reserving device storage", error),
            })?;

        Ok(self.of_deployment(gpu, quotas))
    }

    /// Reserves `bytes` for the colocated sanitizer outside the deployment's quota on `device`.
    pub(crate) fn reserve_sanitizer(&self, device: DeviceId, bytes: u64, limit: u64) -> Result<()> {
        let total = device.total_memory()?;
        let gpu = self.gpu(device)?;
        self.inner
            .transport
            .reserve(
                gpu,
                total,
                None,
                Some(limit),
                vec![(StorageTag::Sanitizer, bytes)],
            )
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "sanitizer reservation of {bytes} bytes on {device} exceeds \
                     sanitizer_config.memory_limit ({limit} bytes) or whole-GPU calibrated room: \
                     {message}"
                )),
                error => storage_error("reserving sanitizer outside-quota storage", error),
            })?;
        Ok(())
    }

    /// Queries the authoritative `storage::StorageTag::Sanitizer` bytes currently reserved for this
    /// deployment on `device` in Storage Server's `DeviceStorage`.
    pub(crate) fn sanitizer_usage(&self, device: DeviceId) -> Result<u64> {
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("querying sanitizer outside-quota usage", error))?;
        let quota = self.of_deployment(gpu, usage.quotas);
        Ok(quota
            .reservations
            .iter()
            .find(|reservation| reservation.tag == StorageTag::Sanitizer)
            .map_or(0, |reservation| reservation.bytes))
    }

    /// The quota of the rank's deployment among `quotas` of `gpu`; an empty one when the
    /// server keeps none yet.
    fn of_deployment(&self, gpu: [u8; 16], quotas: Vec<Quota>) -> Quota {
        quotas
            .into_iter()
            .find(|quota| quota.deployment.as_ref() == Some(&self.inner.deployment))
            .unwrap_or(Quota {
                gpu,
                deployment: Some(self.inner.deployment.clone()),
                total: 0,
                limit: None,
                reservations: Vec::new(),
                host_link_bytes_per_second: None,
            })
    }

    /// Has the Storage Server create, then maps and publishes, `requests` (each
    /// `(plane_index, part_index, key)`) across `planes` in one atomic Storage Server `put`.
    fn create_and_publish_segments(
        &self,
        planes: &[(&SegmentedConfig<'_>, &Storage)],
        requests: &[(usize, usize, Key)],
    ) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }

        const ALLOCATE_BATCH_MAX: usize = 64;
        const IMPORT_SLICE_SEGMENTS: usize = 8;

        let mut mapped_by_plane: Vec<Vec<usize>> = vec![Vec::new(); planes.len()];
        let mut tensors = Vec::with_capacity(requests.len());
        let mut storages: Vec<u64> = Vec::with_capacity(requests.len());

        let result: Result<()> = (|| {
            let mut granted_by_plane: Vec<Vec<(usize, OwnedFd)>> =
                (0..planes.len()).map(|_| Vec::new()).collect();

            let batch_gpu = if requests.len() > 1
                && self.inner.transport.version() >= 53
                && requests.iter().all(|&(plane_idx, part_idx, _)| {
                    planes[plane_idx].0.parts[part_idx].column == 3
                }) {
                let first_gpu = self.gpu(planes[requests[0].0].0.device)?;
                let mut same_gpu = true;
                for &(plane_idx, _, _) in &requests[1..] {
                    if self.gpu(planes[plane_idx].0.device)? != first_gpu {
                        same_gpu = false;
                        break;
                    }
                }
                same_gpu.then_some(first_gpu)
            } else {
                None
            };

            if let Some(gpu) = batch_gpu {
                for chunk in requests.chunks(ALLOCATE_BATCH_MAX) {
                    let sizes: Vec<u64> = chunk
                        .iter()
                        .map(|&(plane_idx, part_idx, _)| {
                            planes[plane_idx].0.parts[part_idx].length as u64
                        })
                        .collect();
                    let allocated = self.allocate_batch(
                        "creating a cache plane's segment batch",
                        Location::Device { gpu },
                        sizes,
                    )?;
                    for (&(plane_idx, part_idx, key), (storage_id, _, descriptor)) in
                        chunk.iter().zip(allocated)
                    {
                        let (config, _) = planes[plane_idx];
                        let part = &config.parts[part_idx];
                        let bytes = part.length as u64;
                        let storage_idx = u32::try_from(storages.len()).map_err(|_| {
                            Error::Invalid("a cache plane has too many parts".into())
                        })?;
                        let mut tensor = byte_tensor(
                            key,
                            segment_name(config.name, part),
                            0,
                            bytes,
                            Sharing::Private,
                        );
                        tensor.storage = storage_idx;
                        tensors.push(tensor);
                        storages.push(storage_id);
                        granted_by_plane[plane_idx].push((part_idx, descriptor));
                    }
                }
            } else {
                for &(plane_idx, part_idx, key) in requests {
                    let (config, _) = planes[plane_idx];
                    let gpu = self.gpu(config.device)?;
                    let part = &config.parts[part_idx];
                    let bytes = part.length as u64;
                    let segment = Segment {
                        epoch: part.segment.epoch,
                        ordinal: part.segment.ordinal,
                    };
                    let (storage_id, _, descriptor) = self.allocate(
                        "creating a cache plane's segment",
                        Location::Device { gpu },
                        bytes,
                        Some(segment),
                    )?;

                    let storage_idx = u32::try_from(storages.len())
                        .map_err(|_| Error::Invalid("a cache plane has too many parts".into()))?;
                    let mut tensor = byte_tensor(
                        key,
                        segment_name(config.name, part),
                        0,
                        bytes,
                        Sharing::Private,
                    );
                    tensor.storage = storage_idx;
                    tensors.push(tensor);
                    storages.push(storage_id);
                    granted_by_plane[plane_idx].push((part_idx, descriptor));
                }
            }

            // Map imported descriptors in small `driver_gate` slices with `yield_now()` between
            // slices so a large `AllocateBatch` never holds the CUDA VMM gate long enough to stall
            // live decode batches.
            for (plane_idx, granted) in granted_by_plane.iter().enumerate() {
                if granted.is_empty() {
                    continue;
                }
                let slice_count = granted.len().div_ceil(IMPORT_SLICE_SEGMENTS);
                for (si, slice) in granted.chunks(IMPORT_SLICE_SEGMENTS).enumerate() {
                    let imports: Vec<(usize, &OwnedFd)> = slice
                        .iter()
                        .map(|(part_idx, descriptor)| (*part_idx, descriptor))
                        .collect();
                    planes[plane_idx].1.import_segments(&imports)?;
                    mapped_by_plane[plane_idx].extend(slice.iter().map(|(part_idx, _)| *part_idx));
                    if si + 1 < slice_count {
                        std::thread::yield_now();
                    }
                }
            }

            self.put(
                "publishing a cache plane's segments",
                std::mem::take(&mut storages),
                std::mem::take(&mut tensors),
            )
        })();

        if let Err(error) = result {
            for (plane_idx, undo_indices) in mapped_by_plane.iter().enumerate() {
                if undo_indices.is_empty() {
                    continue;
                }
                planes[plane_idx]
                    .1
                    .release_segments(undo_indices)
                    .map_err(|undo| {
                        Error::Invariant(format!(
                            "creating a cache plane's segments failed ({error}), and unmapping the \
                             {} part(s) it created failed too ({undo})",
                            undo_indices.len()
                        ))
                    })?;
            }
            // Release any storages allocated before the failure (`put-frees-named`) so a mid-batch
            // quota refusal leaves zero orphaned allocations in the Storage Server ledger.
            let unput = std::mem::take(&mut storages);
            if !unput.is_empty() {
                let _ = self.put_raw(unput, Vec::new());
            }
            return Err(error);
        }

        Ok(())
    }
}

/// The head's session with the deployment's buffer pool, and what the head states of the
/// memory spaces of its device regions.
impl StorageClient {
    /// Opens the epoch's session with the buffer pool of its deployment, stating `layout`.
    /// Returns the engine's end of each scheduler's queue pair, in the order of
    /// `layout.schedulers`; the layout and the response are kept ([`Self::session`]).
    ///
    /// The segments each device region of `layout` states were created by the engine's ranks before
    /// this call, on every rank that maps the region. A region an earlier session named keeps the
    /// numbering the buffer pool holds for it (`Opened::limits`), which may differ from the one
    /// `layout` states when the epochs measured their devices apart or state another capacity: the
    /// kept layout states each region with the numbering the response states, which the ranks lay
    /// their memory out by.
    ///
    /// The kept layout's units are those each region serves, which its schedulers resize it to
    /// once the engine is promoted (`crate::process::epoch::promote`); until then each region
    /// holds what the response states. A device region that asks for no unit at `Open`, the memory
    /// of the KV planes its ranks create once the session is open, serves its
    /// capacity: the units past its reserved ones of the numbering `layout` states, the epoch's
    /// own (`kv_cache_config.max_tokens`, or what its share holds), within the numbering the
    /// buffer pool holds. An epoch of the same layout that shares the region with an epoch of
    /// another capacity therefore resizes it to its own at its promotion, and not before.
    ///
    /// # Errors
    ///
    /// A session open already; the server's refusal of the layout; a response that does not state
    /// every region and scheduler of the layout, or a queue pair that cannot be mapped.
    pub fn open(&self, mut layout: Open) -> anyhow::Result<Vec<QueuePair>> {
        if self
            .inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
        {
            bail!(
                "the session of epoch {} with the buffer pool is open already",
                layout.epoch
            );
        }

        let schedulers = layout.schedulers.len();
        let offered = layout.versions();
        let (opened, descriptors) = match self
            .inner
            .transport
            .request(&Request::Open(layout.clone()))
            .with_context(|| format!("opening epoch {}'s session", layout.epoch))?
        {
            (Response::Opened(opened), descriptors) => {
                if let Some(offered) = offered {
                    opened
                        .agreed(offered)
                        .map_err(storage::Error::Protocol)
                        .with_context(|| format!("opening epoch {}'s session", layout.epoch))?;
                }
                let count = descriptors.len();
                if count != schedulers * QueueDescriptors::COUNT
                    || opened.registers.len() != schedulers
                {
                    bail!(
                        "{schedulers} schedulers were responded to with {count} descriptors of \
                         queue pairs"
                    );
                }
                let mut descriptors = descriptors.into_iter();
                let pairs: Vec<QueueDescriptors> =
                    std::iter::from_fn(|| QueueDescriptors::take(&mut descriptors)).collect();
                (opened, pairs)
            }
            (other, _) => {
                return Err(anyhow::Error::new(unexpected_response("open", &other))
                    .context(format!("opening epoch {}'s session", layout.epoch)));
            }
        };
        if opened.regions.len() != layout.regions.len()
            || opened.segments.len() != layout.regions.len()
            || opened.limits.len() != layout.regions.len()
        {
            bail!(
                "a layout of {} regions was responded to for {} regions, {} segment tables and {} \
                 numberings",
                layout.regions.len(),
                opened.regions.len(),
                opened.segments.len(),
                opened.limits.len()
            );
        }
        for (region, &limit) in layout.regions.iter_mut().zip(&opened.limits) {
            // The stated numbering is the epoch's capacity, and the response's may be another
            // epoch's: the region serves the smaller, past its reserved units.
            if region.tier == Medium::Device && region.units == 0 {
                region.units = region.limit.min(limit).saturating_sub(region.reserved);
            }
            region.limit = limit;
        }

        // The engine's end of each queue pair: the scheduler writes its submission queue and
        // reads its completion queue.
        let pairs = descriptors
            .into_iter()
            .map(|descriptors| {
                QueuePair::open(descriptors, true).context("mapping a scheduler's queue pair")
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        let mut session = self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if session.is_some() {
            bail!(
                "the session of epoch {} with the buffer pool is open already",
                layout.epoch
            );
        }
        *session = Some((layout, opened));
        Ok(pairs)
    }

    /// Snapshot of the layout the session was opened with, each region numbered as the buffer pool
    /// holds it and stating the units it serves ([`Self::open`]), and the buffer pool's response
    /// to it; `None` before the session is open and on a rank's connection.
    pub(crate) fn session(&self) -> Option<(Open, Opened)> {
        self.inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Updates the served unit count recorded in this head's session layout for region `index`,
    /// clamped to `limit - reserved` (used when same-epoch rollback or deferred shared-segment
    /// import maps more units than startup division initially stated).
    pub(crate) fn set_region_units(&self, index: usize, units: u32) -> anyhow::Result<()> {
        let mut guard = self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let (layout, _) = guard
            .as_mut()
            .context("the session with the buffer pool is not open")?;
        let region = layout
            .regions
            .get_mut(index)
            .with_context(|| format!("the session states no region at index {index}"))?;
        region.units = units.min(region.limit.saturating_sub(region.reserved));
        Ok(())
    }

    /// Where the `completed` word of `group` lies: the engine's mapping of the queue pair of the
    /// scheduler that lists the group, mapped again from `pairs`.
    pub(crate) fn completed_registers(
        &self,
        group: GroupId,
        pairs: &[QueuePair],
    ) -> anyhow::Result<Vec<(QueuePair, usize)>> {
        let (layout, opened) = self
            .session()
            .context("the session with the buffer pool is not open")?;

        let mut registers = Vec::new();
        for (scheduler, groups) in layout.schedulers.iter().enumerate() {
            let Some(place) = groups.iter().position(|listed| *listed == group) else {
                continue;
            };
            let index = opened
                .registers
                .get(scheduler)
                .and_then(|registers| registers.completed.get(place))
                .with_context(|| {
                    format!(
                        "the response states no completed word of group {} of scheduler \
                         {scheduler}",
                        group.0
                    )
                })?;
            let pair = pairs
                .get(scheduler)
                .with_context(|| format!("scheduler {scheduler} has no queue pair"))?;

            let descriptors = pair
                .duplicate()
                .context("duplicating a queue pair's descriptors")?;
            let mapping =
                QueuePair::open(descriptors, true).context("mapping a queue pair's registers")?;
            registers.push((mapping, *index as usize));
        }

        if registers.is_empty() {
            bail!("no scheduler of the session lists group {}", group.0);
        }
        Ok(registers)
    }

    /// Ends the session: the epoch's workers have stopped, and the buffer pool does what it does
    /// for an engine that is gone.
    pub(crate) fn close(&self) -> anyhow::Result<()> {
        if self
            .inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_none()
        {
            bail!("the session with the buffer pool is not open");
        }

        match self
            .inner
            .transport
            .request(&Request::Close)
            .context("closing the session with the buffer pool")?
            .0
        {
            Response::Closed => {}
            other => {
                return Err(anyhow::Error::new(unexpected_response("close", &other))
                    .context("closing the session with the buffer pool"));
            }
        }
        *self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner) = None;
        Ok(())
    }

    /// Opens a transfer session over every GPU of this host the deployment holds storage on, and
    /// returns it (`None` when it holds storage on none).
    pub(crate) fn open_transfers(&self) -> anyhow::Result<Option<u64>> {
        let usage = self
            .usage_raw(Vec::new())
            .map_err(|error| storage_error("reading the deployment's quotas", error))?;

        let gpus: Vec<[u8; 16]> = usage
            .quotas
            .iter()
            .filter(|quota| quota.deployment.as_deref() == Some(self.inner.deployment.as_str()))
            .filter(|quota| {
                quota
                    .reservations
                    .iter()
                    .any(|reservation| !reservation.epochs.is_empty())
            })
            .map(|quota| quota.gpu)
            .collect();
        if gpus.is_empty() {
            return Ok(None);
        }
        self.open_session_raw(gpus)
            .map(Some)
            .context("opening the deployment's transfer session")
    }

    /// Ends the transfer session [`Self::open_transfers`] opened: each GPU's context goes once
    /// no task holds it.
    pub(crate) fn close_transfers(&self, session: u64) -> anyhow::Result<()> {
        self.close_session_raw(session)
            .context("closing the deployment's transfer session")
    }

    /// Enables unsolicited server event delivery on this connection (clears any previous stop).
    pub(crate) fn enable_events(&self) {
        self.inner.transport.enable_events();
    }

    /// Blocks until the next unsolicited server event (`Event::Reclaim`, `Event::LiftReclaim`,
    /// `Event::LocalCopy`, etc.) arrives, [`Self::stop_events`] is called, or the connection
    /// closes. Never contends with concurrent RPCs on this connection.
    pub(crate) fn recv_event(&self) -> Option<Event> {
        self.inner.transport.recv_event()
    }

    /// Wakes any thread blocked in [`Self::recv_event`] promptly without closing the socket.
    pub(crate) fn stop_events(&self) {
        self.inner.transport.stop_events();
    }

    /// Queries `gpu`'s host-link rate, shared cache segments (`epochs.len() > 1`), and whether
    /// another epoch of this deployment holds reservations on `gpu` from this host's Storage
    /// Server in one `usage` round-trip.
    pub(crate) fn reclaim_gpu_info(&self, gpu: [u8; 16]) -> ReclaimGpuInfo {
        let Ok(usage) = self.usage_raw(vec![gpu]) else {
            return ReclaimGpuInfo::default();
        };
        let host_link_bytes_per_second = usage
            .quotas
            .iter()
            .find(|quota| quota.gpu == gpu && quota.host_link_bytes_per_second.is_some())
            .and_then(|quota| quota.host_link_bytes_per_second);
        let quota = self.of_deployment(gpu, usage.quotas);
        let has_other_epoch = quota
            .reservations
            .iter()
            .any(|r| r.epochs.iter().any(|&e| e != self.inner.epoch));
        let shared_cache_segments = quota
            .reservations
            .into_iter()
            .filter(|r| r.tag == StorageTag::CacheSegment && r.epochs.len() > 1)
            .filter_map(|r| r.segment)
            .collect();
        ReclaimGpuInfo {
            host_link_bytes_per_second,
            shared_cache_segments,
            has_other_epoch,
        }
    }

    /// Attaches a temporary switch-time host region to this head's open buffer pool session
    /// (Interface v19 `AttachHost`).
    pub(crate) fn attach_host(&self, attach: HostAttachment) -> anyhow::Result<(u8, u32)> {
        let version = self.inner.transport.version();
        if version < 51 {
            bail!(
                "the server speaks protocol version {version}, which does not serve attach_host \
                 (51 required)"
            );
        }
        match self
            .inner
            .transport
            .request(&Request::AttachHost(attach))
            .context("attaching a temporary switch-time host region")?
            .0
        {
            Response::HostAttached { region, units } => Ok((region, units)),
            other => Err(
                anyhow::Error::new(unexpected_response("attach_host", &other))
                    .context("attaching a temporary switch-time host region"),
            ),
        }
    }

    /// Detaches a temporary switch-time host region from this head's open buffer pool session
    /// (Interface v19 `DetachHost`).
    pub(crate) fn detach_host(&self, region: String) -> anyhow::Result<bool> {
        let version = self.inner.transport.version();
        if version < 51 {
            bail!(
                "the server speaks protocol version {version}, which does not serve detach_host \
                 (51 required)"
            );
        }
        match self
            .inner
            .transport
            .request(&Request::DetachHost { region })
            .context("detaching a temporary switch-time host region")?
            .0
        {
            Response::HostDetached { retired } => Ok(retired),
            other => Err(
                anyhow::Error::new(unexpected_response("detach_host", &other))
                    .context("detaching a temporary switch-time host region"),
            ),
        }
    }

    /// Reports reclaim progress or exhaustion for `gpu` on this head's Storage Server connection
    /// (Protocol v51 `Reclaimed`).
    pub(crate) fn reclaimed(&self, gpu: [u8; 16], exhausted: bool) -> anyhow::Result<()> {
        let version = self.inner.transport.version();
        if version < 51 {
            bail!(
                "the server speaks protocol version {version}, which does not serve reclaimed \
                 (51 required)"
            );
        }
        match self
            .inner
            .transport
            .request(&Request::Reclaimed { gpu, exhausted })
            .context("reporting GPU reclaim status to the Storage Server")?
            .0
        {
            Response::ReclaimNoted => Ok(()),
            other => Err(anyhow::Error::new(unexpected_response("reclaimed", &other))
                .context("reporting GPU reclaim status to the Storage Server")),
        }
    }

    /// States that every rank that maps the device region `region` created the storages of
    /// `segments`, each `(segment, first, units)` of the region's memory space.
    pub(crate) fn grant(
        &self,
        region: &str,
        segments: &[(Segment, u32, u32)],
    ) -> anyhow::Result<()> {
        let version = self.inner.transport.version();
        let mut rest = segments;
        while let Some(&(head, first, _)) = rest.first() {
            // The run: the segments that each start where the one before it ends.
            let mut end = first;
            let length = rest
                .iter()
                .take_while(|&&(_, from, units)| {
                    let next = from == end;
                    end = from.saturating_add(units);
                    next
                })
                .count();
            let (run, after) = rest.split_at(length);
            let units: Vec<(Segment, u32)> = run
                .iter()
                .map(|&(segment, _, units)| (segment, units))
                .collect();
            let send_grant = |from: u32,
                              (segment, count): (Segment, u32),
                              following: Vec<(Segment, u32)>|
             -> storage::Result<()> {
                match self
                    .inner
                    .transport
                    .request(&Request::Grant {
                        region: region.to_owned(),
                        segment,
                        first: from,
                        units: count,
                        following,
                    })?
                    .0
                {
                    Response::Granted => Ok(()),
                    other => Err(unexpected_response("grant", &other)),
                }
            };
            if let Some((&first_seg, following)) = units.split_first() {
                if version < 49 {
                    let mut from = first;
                    for &(segment, count) in &units {
                        send_grant(from, (segment, count), Vec::new()).with_context(|| {
                            format!(
                                "granting {} segments of region {region} from segment {}/{}",
                                run.len(),
                                head.epoch,
                                head.ordinal
                            )
                        })?;
                        from = from.saturating_add(count);
                    }
                } else {
                    send_grant(first, first_seg, following.to_vec()).with_context(|| {
                        format!(
                            "granting {} segments of region {region} from segment {}/{}",
                            run.len(),
                            head.epoch,
                            head.ordinal
                        )
                    })?;
                }
            }

            let run_end = end;
            self.change_table(region, |table| {
                table.retain(|&(held, from, count)| {
                    let overlaps = from < run_end && first < from.saturating_add(count);
                    let same_seg = run.iter().any(|&(seg, _, _)| seg == held);
                    !overlaps && !same_seg
                });
                let at = table.partition_point(|(_, from, _)| *from < first);
                table.splice(at..at, run.iter().copied());
            });
            rest = after;
        }
        Ok(())
    }

    /// Reads the authoritative segment table currently held by the Storage Server buffer pool for
    /// the memory space of device region `region` (Protocol v54 `Request::Segments`).
    pub(crate) fn server_segments(&self, region: &str) -> anyhow::Result<Segments> {
        Ok(self.server_region_state(region)?.0)
    }

    /// Reads the authoritative segment table, minimum mapped units of any other open session
    /// sharing `region`, and open session count currently held by the Storage Server buffer pool
    /// for device region `region` (Protocol v54 `Request::Segments`).
    pub(crate) fn server_region_state(
        &self,
        region: &str,
    ) -> anyhow::Result<(Segments, Option<u32>, Option<u32>)> {
        let version = self.inner.transport.version();
        if version < 54 {
            bail!(
                "the server speaks protocol version {version}, which does not serve segments \
                 (54 required)"
            );
        }
        match self
            .inner
            .transport
            .request(&Request::Segments {
                region: region.to_owned(),
            })
            .with_context(|| format!("reading the authoritative state of region {region}"))?
            .0
        {
            Response::Segments {
                segments,
                peer_mapped_units,
                sessions,
            } => Ok((segments, peer_mapped_units, sessions)),
            other => Err(
                anyhow::Error::new(unexpected_response("segments", &other)).context(format!(
                    "reading the authoritative state of region {region}"
                )),
            ),
        }
    }

    /// Reads the authoritative arena reach, pinned running reach, and unheld cached keys strictly
    /// past `bound_bytes` for device region `region` from the Storage Server buffer pool.
    pub(crate) fn region_tail(
        &self,
        region: &str,
        bound_bytes: u64,
    ) -> anyhow::Result<(u64, u64, Vec<storage::Key>)> {
        let version = self.inner.transport.version();
        if version < 55 {
            bail!(
                "the server speaks protocol version {version}, which does not serve tail state \
                 (55 required)"
            );
        }
        match self
            .inner
            .transport
            .request(&Request::Tail {
                region: region.to_owned(),
                bound_bytes,
            })
            .with_context(|| format!("reading authoritative tail state of region {region}"))?
            .0
        {
            Response::Tail {
                reach_bytes,
                running_reach_bytes,
                unheld_keys,
            } => Ok((reach_bytes, running_reach_bytes, unheld_keys)),
            other => Err(
                anyhow::Error::new(unexpected_response("tail", &other)).context(format!(
                    "reading authoritative tail state of region {region}"
                )),
            ),
        }
    }

    /// Replaces the local cached segment table for the memory space of `region` with `entries`
    /// without issuing a Storage Server RPC (used to sync the head's view to what its ranks map).
    pub(crate) fn set_local_table(&self, region: &str, entries: Segments) {
        self.change_table(region, |table| {
            *table = entries.clone();
        });
    }

    /// Removes `segment` from the local cached segment table of `region`'s memory space without
    /// issuing a Storage Server withdrawal.
    pub(crate) fn remove_local_segment(&self, region: &str, segment: Segment) {
        self.change_table(region, |table| {
            table.retain(|(held, _, _)| *held != segment);
        });
    }

    /// States that the ranks are about to release the storages of `segment` of the memory space
    /// of the device region `region`.
    pub(crate) fn withdraw(&self, region: &str, segment: Segment) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Withdraw {
                region: region.to_owned(),
                segment,
            })
            .with_context(|| {
                format!(
                    "withdrawing segment {}/{} of region {region}",
                    segment.epoch, segment.ordinal
                )
            })?
            .0
        {
            Response::Withdrawn => {}
            other => {
                return Err(
                    anyhow::Error::new(unexpected_response("withdraw", &other)).context(format!(
                        "withdrawing segment {}/{} of region {region}",
                        segment.epoch, segment.ordinal
                    )),
                );
            }
        }

        self.change_table(region, |table| {
            table.retain(|(held, _, _)| *held != segment);
        });
        Ok(())
    }

    /// Applies `change` to the segment table of the memory space of the region named `region`.
    fn change_table(&self, region: &str, change: impl Fn(&mut Segments)) {
        let mut guard = self
            .inner
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let Some((layout, opened)) = guard.as_mut() else {
            return;
        };
        let Some(space) = layout
            .regions
            .iter()
            .find(|stated| stated.name == region)
            .map(|stated| stated.space.clone())
        else {
            return;
        };

        let tables = layout.regions.iter().zip(opened.segments.iter_mut());
        for (_, table) in tables.filter(|(stated, _)| stated.space == space) {
            change(table);
        }
    }

    /// States where part `part` of the units of the device region `region` lies in the device
    /// memory `memory`, for its rank of the host whose Storage Server listens at `endpoint`.
    pub(crate) fn place_remote(
        &self,
        region: &str,
        memory: &str,
        part: u32,
        (endpoint, layout): (&str, Option<UnitLayout>),
        runs: &[UnitRun],
    ) -> anyhow::Result<()> {
        let layout = layout.filter(|_| self.inner.transport.version() >= 49);
        match self
            .inner
            .transport
            .request(&Request::PlaceRemote {
                region: region.to_owned(),
                memory: memory.to_owned(),
                part,
                endpoint: endpoint.to_owned(),
                runs: runs.to_vec(),
                layout,
            })
            .with_context(|| {
                format!("placing part {part} of {endpoint} in region {region} of memory {memory}")
            })?
            .0
        {
            Response::Placed => Ok(()),
            other => Err(
                anyhow::Error::new(unexpected_response("place remote", &other)).context(format!(
                    "placing part {part} of {endpoint} in region {region} of memory {memory}"
                )),
            ),
        }
    }

    /// Opens, on a peer's host, the session of the host regions of `layout`.
    pub(crate) fn open_hosts(&self, layout: &Open) -> anyhow::Result<()> {
        let mut host_regions = Vec::new();
        let mut host_indices: HashMap<u8, u8> = HashMap::new();
        for (idx, region) in layout.regions.iter().enumerate() {
            if region.tier == Medium::Host {
                let new_idx =
                    u8::try_from(host_regions.len()).context("host region count exceeds u8")?;
                let old_idx = u8::try_from(idx).context("region count exceeds u8")?;
                host_indices.insert(old_idx, new_idx);
                host_regions.push(region.clone());
            }
        }
        // Preserve the session's class table (remapping any pre-existing host-region index into
        // `host_regions`) so later switch-time `AttachHost` RPCs on this peer host can bind
        // temporary host regions to the exact classes required by `BufferPool::attach_host`.
        let classes: Vec<_> = layout
            .classes
            .iter()
            .map(|cls| {
                let mut remapped = cls.clone();
                remapped.host = cls
                    .host
                    .and_then(|(reg_idx, units)| host_indices.get(&reg_idx).map(|&i| (i, units)));
                remapped
            })
            .collect();
        let trajectory = if classes.is_empty() {
            0
        } else {
            layout.trajectory
        };
        let hosts = Open {
            regions: host_regions,
            classes,
            trajectory,
            groups: Vec::new(),
            schedulers: Vec::new(),
            ..layout.clone()
        };
        self.open(hosts).map(drop)
    }
}

/// A rank's parts of the buffer pool's regions.
impl StorageClient {
    /// States where the rank's part of the units of the device region `region` lies in the
    /// device memory `memory` its group addresses: `runs`, each field of a unit as the rank's
    /// cache planes hold it (`KvStorage::info`). A transfer or a store that touches the
    /// rank's units is turned into copies with it.
    ///
    /// # Errors
    ///
    /// The server's refusal or the connection's failure.
    pub(crate) fn place(
        &self,
        region: &str,
        memory: &str,
        part: u32,
        runs: &[UnitRun],
        layout: Option<UnitLayout>,
    ) -> Result<()> {
        let layout = layout.filter(|_| self.inner.transport.version() >= 49);
        match self
            .inner
            .transport
            .request(&Request::Place {
                region: region.to_owned(),
                memory: memory.to_owned(),
                part,
                runs: runs.to_vec(),
                layout,
            })
            .map_err(|error| storage_error("placing the rank's units", error))?
            .0
        {
            Response::Placed => Ok(()),
            other => Err(storage_error(
                "placing the rank's units",
                unexpected_response("place", &other),
            )),
        }
    }

    /// Takes part `part` of the host region `region`: `bytes` of every unit, on `numa_node` when
    /// the server creates it.
    pub(crate) fn host_part(
        &self,
        region: &str,
        part: u32,
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<(u32, OwnedFd)> {
        match self
            .inner
            .transport
            .request(&Request::HostPart {
                region: region.to_owned(),
                part,
                bytes,
                numa_node,
            })
            .map_err(|error| storage_error("taking the rank's part of a host region", error))?
        {
            (Response::HostPart { units }, descriptors) => {
                let descriptor = descriptors.into_iter().next().ok_or_else(|| {
                    storage_error(
                        "taking the rank's part of a host region",
                        storage::Error::Protocol(
                            "a host region's part arrived without its memfd".into(),
                        ),
                    )
                })?;
                Ok((units, descriptor))
            }
            (other, _) => Err(storage_error(
                "taking the rank's part of a host region",
                unexpected_response("host part", &other),
            )),
        }
    }
}

/// The buffer pool's statement of `runs`: each run of a field of the rank's units, with the GPU
/// that holds its storage as the location. What a rank places at its own server
/// ([`StorageClient::place`]) and a peer's rank has the scheduler node place for it
/// ([`StorageClient::place_remote`]).
pub(crate) fn unit_runs(runs: &[CachePlaneRun]) -> Vec<UnitRun> {
    runs.iter()
        .map(|run| UnitRun {
            field: run.field.clone(),
            key: run.key,
            location: Location::Device { gpu: run.gpu },
            first: run.first,
            count: run.count,
            offset: run.offset,
            bytes: run.bytes,
        })
        .collect()
}

/// The storages of a cache's planes are the memory of a buffer pool region: they are taken
/// with `Mode::Standby`, which maps them without making the rank their writer and shoots no
/// other process down, so every epoch that names the region maps them (writable, as the rank
/// maps them itself) at once; the buffer pool, not a writer, keeps their blocks apart. The rank
/// is recorded as a standby of each, so a new claim of the deployment fences it.
impl ExclusiveStorage for StorageClient {
    fn exclusive(&self, configs: &[ExclusiveConfig<'_>]) -> Result<Vec<(Arc<Storage>, bool)>> {
        let mut keyed = Vec::with_capacity(configs.len());
        for config in configs {
            let gpu = self.gpu(config.device)?;
            keyed.push((self.exclusive_key(config, &gpu)?, gpu));
        }
        let keys: Vec<Key> = keyed.iter().map(|(key, _)| *key).collect();

        let (got, descriptors) =
            self.get("taking exclusive storages", keys, Mode::Standby, Vec::new())?;
        if !got.missing.is_empty() {
            let taking = got.tensors.iter().map(|tensor| tensor.key).collect();
            self.release_untaken(&taking, None)?;
        }

        let mut storages: Vec<Option<(StorageRecord, OwnedFd)>> = got
            .storages
            .into_iter()
            .zip(descriptors)
            .map(Some)
            .collect();
        let mut found = BTreeMap::new();
        for tensor in &got.tensors {
            let storage = storages
                .get_mut(tensor.storage as usize)
                .and_then(Option::take)
                .ok_or_else(|| Error::Interface("a retained storage was named twice".into()))?;
            found.insert(tensor.key, storage);
        }

        let mut taken = Vec::with_capacity(configs.len());
        let mut newly_recorded = Vec::with_capacity(configs.len());
        for (config, (key, gpu)) in configs.iter().zip(&keyed) {
            let (storage, created) = match found.remove(key) {
                Some((record, descriptor)) => {
                    let storage = match record.location {
                        Location::Host { .. } => Storage::map_host(
                            descriptor,
                            record.bytes as usize,
                            config.device,
                            true,
                        )?,
                        Location::Device { .. } => Storage::map_device(
                            &descriptor,
                            record.bytes as usize,
                            config.device,
                            config.access,
                            Protection::ReadWrite,
                        )?,
                    };
                    (storage, false)
                }

                None => {
                    let (storage_id, record, descriptor) = self.allocate(
                        "creating an exclusive storage",
                        Location::Device { gpu: *gpu },
                        config.bytes as u64,
                        None,
                    )?;
                    let storage = Storage::map_device(
                        &descriptor,
                        record.bytes as usize,
                        config.device,
                        config.access,
                        Protection::ReadWrite,
                    )?;
                    let tensor = byte_tensor(
                        *key,
                        config.name.to_owned(),
                        0,
                        record.bytes,
                        Sharing::Private,
                    );

                    self.put(
                        "publishing an exclusive storage",
                        vec![storage_id],
                        vec![tensor],
                    )?;
                    (storage, true)
                }
            };

            newly_recorded.push(*key);
            taken.push((storage, created));
        }

        {
            let mut local = lock(&self.inner.local);
            local.taken.extend(newly_recorded.iter().copied());
            local.retained.extend(newly_recorded);
        }

        tracing::debug!(
            mapped = configs.len() - got.missing.len(),
            created = got.missing.len(),
            "took exclusive storages"
        );
        Ok(taken)
    }

    fn key(&self, config: &ExclusiveConfig<'_>) -> Result<Option<(Key, [u8; 16])>> {
        let gpu = self.gpu(config.device)?;

        Ok(Some((self.exclusive_key(config, &gpu)?, gpu)))
    }

    fn pre_reclaim(&self, device: DeviceId, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let gpu = self.gpu(device)?;
        if let Ok(usage) = self.usage_raw(vec![gpu]) {
            let quota = self.of_deployment(gpu, usage.quotas);
            if let Some(limit) = quota.limit {
                let free = limit.saturating_sub(quota.usage());
                let deficit = bytes.saturating_sub(free);
                if deficit > 0 {
                    let _ = self.inner.transport.request_reclaim(gpu, deficit);
                }
            }
        }
        Ok(())
    }

    fn segmented(&self, config: &SegmentedConfig<'_>) -> Result<(Arc<Storage>, Vec<bool>)> {
        let mut results = self.segmented_many(std::slice::from_ref(config))?;
        results
            .pop()
            .ok_or_else(|| Error::Invariant("segmented_many returned no storage".into()))
    }

    fn segmented_many(
        &self,
        configs: &[SegmentedConfig<'_>],
    ) -> Result<Vec<(Arc<Storage>, Vec<bool>)>> {
        if configs.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 1: fetch descriptors for all retained planes/parts from the Storage Server.
        let t_fetch = std::time::Instant::now();
        struct Fetched {
            keys: Vec<Option<Key>>,
            found: BTreeMap<Key, OwnedFd>,
        }
        let mut fetched = Vec::with_capacity(configs.len());
        let mut total_found = 0usize;
        for config in configs {
            let gpu = self.gpu(config.device)?;
            let keys: Vec<Option<Key>> = config
                .parts
                .iter()
                .map(|part| {
                    if part.is_retained() {
                        self.part_key(config.name, part, &gpu).map(Some)
                    } else {
                        Ok(None)
                    }
                })
                .collect::<Result<_>>()?;
            let indices: BTreeMap<Key, usize> = keys
                .iter()
                .enumerate()
                .filter_map(|(index, key)| key.map(|key| (key, index)))
                .collect();
            let (got, descriptors) = self.take_parts(config, &keys)?;
            let mut storages: Vec<Option<(StorageRecord, OwnedFd)>> = got
                .storages
                .into_iter()
                .zip(descriptors)
                .map(Some)
                .collect();
            let mut found = BTreeMap::new();
            for tensor in &got.tensors {
                let (record, descriptor) = storages
                    .get_mut(tensor.storage as usize)
                    .and_then(Option::take)
                    .ok_or_else(|| Error::Interface("a retained segment was named twice".into()))?;
                let index = *indices
                    .get(&tensor.key)
                    .ok_or_else(|| Error::Interface("an unasked segment was found".into()))?;
                let part_len = config.parts[index].length as u64;
                if tensor.offset != 0 || record.bytes != part_len {
                    return Err(Error::Interface(
                        "a retained segment does not match its storage".into(),
                    ));
                }
                found.insert(tensor.key, descriptor);
            }
            total_found += found.len();
            fetched.push(Fetched { keys, found });
        }
        let fetch_ms = t_fetch.elapsed().as_millis() as u64;

        // Phase 2: reserve VA ranges (`DualMapping` when `config.dual`, `SegmentedMapping`
        // otherwise) and import existing VMM segments in parallel across planes.
        let t_import = std::time::Instant::now();
        let reserve = |config: &SegmentedConfig<'_>| -> Result<Arc<Storage>> {
            if config.dual {
                Storage::dual_segmented(config.device, &config.dual_segments(), config.access)
            } else {
                Storage::segmented(config.device, &config.lengths(), config.access)
            }
        };
        let imported: Vec<(Arc<Storage>, Vec<bool>)> = if configs.len() == 1 {
            let config = &configs[0];
            let item = fetched
                .pop()
                .ok_or_else(|| Error::Invariant("segmented_many fetched no plane".into()))?;
            let keys = item.keys;
            let storage = reserve(config)?;
            let mapped = import_found(&storage, &keys, item.found)?;
            fetched.push(Fetched {
                keys,
                found: BTreeMap::new(),
            });
            vec![(storage, mapped)]
        } else {
            let mut results = Vec::with_capacity(configs.len());
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(configs.len());
                for (config, item) in configs.iter().zip(fetched.iter_mut()) {
                    let found = std::mem::take(&mut item.found);
                    let keys = &item.keys;
                    handles.push(scope.spawn(move || -> Result<(Arc<Storage>, Vec<bool>)> {
                        let storage = reserve(config)?;
                        let mapped = import_found(&storage, keys, found)?;
                        Ok((storage, mapped))
                    }));
                }
                for handle in handles {
                    results.push(handle.join().map_err(|_| {
                        Error::Invariant("a plane import thread panicked".into())
                    })??);
                }
                Ok::<(), Error>(())
            })?;
            results
        };

        let import_ms = t_import.elapsed().as_millis() as u64;

        // Phase 3: allocate any missing process-local parts, then allocate, map, and publish all
        // missing retained parts in one atomic `put` (zero lock held across RPCs or VMM calls).
        let t_create = std::time::Instant::now();
        let mut created_flags: Vec<Vec<bool>> = Vec::with_capacity(configs.len());
        let mut missing = Vec::new();
        for (plane_idx, ((config, item), (storage, mapped))) in
            configs.iter().zip(&fetched).zip(&imported).enumerate()
        {
            let mut flags = vec![false; item.keys.len()];
            for (part_idx, key) in item.keys.iter().enumerate() {
                let part = &config.parts[part_idx];
                if mapped[part_idx]
                    || !part.create
                    || part.kind == platform::SegmentKind::Guard
                    || (part.segment.epoch != self.inner.epoch && key.is_some())
                {
                    continue;
                }
                if let Some(key) = key {
                    missing.push((plane_idx, part_idx, *key));
                } else if config.dual {
                    storage.create_segment_local_pooled(part_idx, self.inner.epoch, part.length)?;
                } else {
                    storage.create_segment(part_idx)?;
                }
                flags[part_idx] = true;
            }
            created_flags.push(flags);
        }
        let missing_count = missing.len();
        let plane_refs: Vec<(&SegmentedConfig<'_>, &Storage)> = configs
            .iter()
            .zip(&imported)
            .map(|(config, (storage, _))| (config, storage.as_ref()))
            .collect();
        if missing.len() > 1 {
            let mut by_gpu: BTreeMap<[u8; 16], u64> = BTreeMap::new();
            for &(plane_idx, part_idx, _) in &missing {
                let gpu = self.gpu(configs[plane_idx].device)?;
                let bytes = configs[plane_idx].parts[part_idx].length as u64;
                let entry = by_gpu.entry(gpu).or_insert(0);
                *entry = entry.saturating_add(bytes);
            }
            let gpus: Vec<[u8; 16]> = by_gpu.keys().copied().collect();
            if let Ok(usage) = self.usage_raw(gpus) {
                for (gpu, batch_bytes) in by_gpu {
                    let quota = self.of_deployment(gpu, usage.quotas.clone());
                    if let Some(limit) = quota.limit {
                        let free = limit.saturating_sub(quota.usage());
                        let deficit = batch_bytes.saturating_sub(free);
                        if deficit > 0 {
                            let _ = self.inner.transport.request_reclaim(gpu, deficit);
                        }
                    }
                }
            }
        }
        self.create_and_publish_segments(&plane_refs, &missing)?;
        let create_ms = t_create.elapsed().as_millis() as u64;
        if total_found + missing_count >= 64 {
            tracing::info!(
                device = configs[0].device.0,
                planes = configs.len(),
                imported = total_found,
                created = missing_count,
                fetch_ms,
                import_ms,
                create_ms,
                "mapped segmented storage planes"
            );
        }

        let mut gpus_by_plane = Vec::with_capacity(configs.len());
        for config in configs {
            gpus_by_plane.push(self.gpu(config.device)?);
        }

        let mut out = Vec::with_capacity(configs.len());
        {
            let mut local = lock(&self.inner.local);
            for (((config, item), ((storage, _), created)), gpu) in configs
                .iter()
                .zip(fetched)
                .zip(imported.into_iter().zip(created_flags))
                .zip(gpus_by_plane)
            {
                local
                    .storages
                    .insert(storage.address(), Arc::downgrade(&storage));
                let mut part_offset = 0u64;
                for (index, key) in item.keys.iter().enumerate() {
                    let part = &config.parts[index];
                    let part_len = part.length as u64;
                    if let Some(key) = key
                        && storage.segment_mapped(index)?
                    {
                        local.taken.insert(*key);
                        local.retained.insert(*key);
                        Self::register_segment_buffer(
                            &mut local,
                            *key,
                            gpu,
                            config.device,
                            &storage,
                            part_offset,
                            part_len,
                            part.kind == platform::SegmentKind::DualReadOnly,
                        );
                    }
                    part_offset += part_len;
                }
                out.push((storage, created));
            }
        }

        Ok(out)
    }

    fn segment_key(
        &self,
        config: &SegmentedConfig<'_>,
        index: usize,
    ) -> Result<Option<(Key, [u8; 16])>> {
        let part = config
            .parts
            .get(index)
            .ok_or_else(|| Error::Invalid(format!("{} has no part {index}", config.name)))?;
        if !part.is_retained() {
            return Ok(None);
        }
        let gpu = self.gpu(config.device)?;

        Ok(Some((self.part_key(config.name, part, &gpu)?, gpu)))
    }

    fn release_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        self.release_many(&[(config, storage)], segments)
    }

    fn release_segments_with_keys(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
        key_parts: &[usize],
    ) -> Result<()> {
        if segments.is_empty() && key_parts.is_empty() {
            return Ok(());
        }
        let unmapped = std::time::Instant::now();
        if !segments.is_empty() {
            storage.release_segments(segments)?;
        }
        let unmapping = unmapped.elapsed();

        let gpu = self.gpu(config.device)?;
        let began = std::time::Instant::now();
        let mut given = BTreeSet::new();
        {
            let mut local = lock(&self.inner.local);
            for &index in key_parts {
                let Some(part) = config.parts.get(index) else {
                    continue;
                };
                if !part.is_retained() {
                    continue;
                }
                let key = self.part_key(config.name, part, &gpu)?;
                local.taken.remove(&key);
                if let Some(token) = local.buffer_tokens.remove(&(key, gpu)) {
                    host_buffers().unregister(key, gpu, token);
                }
                given.insert(key);
            }
        }
        let locked = began.elapsed();

        let retaining = std::time::Instant::now();
        let released = self.release_keys(&given, "giving back segments");
        tracing::info!(
            segments = segments.len(),
            parked_keys = key_parts.len(),
            planes = 1usize,
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            retain_ms = retaining.elapsed().as_millis() as u64,
            "the stages of a give-back of segments"
        );
        released
    }

    fn release_many(
        &self,
        releases: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        if releases.is_empty() || segments.is_empty() {
            return Ok(());
        }
        let mut unmapping = std::time::Duration::ZERO;
        for &(_, storage) in releases {
            let unmapped = std::time::Instant::now();
            storage.release_segments(segments)?;
            unmapping += unmapped.elapsed();
        }

        let mut gpus = Vec::with_capacity(releases.len());
        for &(config, _) in releases {
            gpus.push(self.gpu(config.device)?);
        }

        let began = std::time::Instant::now();
        let mut given = BTreeSet::new();
        {
            let mut local = lock(&self.inner.local);
            for (&(config, _), gpu) in releases.iter().zip(gpus) {
                for &index in segments {
                    let part = &config.parts[index];
                    if !part.is_retained() {
                        continue;
                    }
                    let key = self.part_key(config.name, part, &gpu)?;
                    local.taken.remove(&key);
                    if let Some(token) = local.buffer_tokens.remove(&(key, gpu)) {
                        host_buffers().unregister(key, gpu, token);
                    }
                    given.insert(key);
                }
            }
        }
        let locked = began.elapsed();

        let retaining = std::time::Instant::now();
        let released = self.release_keys(&given, "giving back segments");
        tracing::info!(
            segments = segments.len(),
            planes = releases.len(),
            lock_ms = locked.as_millis() as u64,
            unmap_ms = unmapping.as_millis() as u64,
            retain_ms = retaining.elapsed().as_millis() as u64,
            "the stages of a give-back of segments"
        );
        released
    }

    fn restore_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<()> {
        self.restore_many(&[(config, storage)], segments)
    }

    fn restore_many(
        &self,
        restores: &[(&SegmentedConfig<'_>, &Storage)],
        segments: &[usize],
    ) -> Result<()> {
        if restores.is_empty() || segments.is_empty() {
            return Ok(());
        }
        let mut created_local: Vec<(&Storage, Vec<usize>)> = Vec::new();
        let local_result: Result<()> = (|| {
            for &(config, storage) in restores {
                let mut local_parts = Vec::new();
                for &part_idx in segments {
                    let part = &config.parts[part_idx];
                    if part.kind == platform::SegmentKind::Guard || part.is_retained() {
                        continue;
                    }
                    if config.dual {
                        storage.create_segment_local_pooled(
                            part_idx,
                            self.inner.epoch,
                            part.length,
                        )?;
                    } else {
                        storage.create_segment(part_idx)?;
                    }
                    local_parts.push(part_idx);
                }
                if !local_parts.is_empty() {
                    created_local.push((storage, local_parts));
                }
            }
            Ok(())
        })();
        if let Err(error) = local_result {
            for (storage, parts) in created_local {
                let _ = storage.release_segments(&parts);
            }
            return Err(error);
        }

        let retained_result: Result<()> = (|| {
            let mut gpus = Vec::with_capacity(restores.len());
            let mut requests = Vec::with_capacity(restores.len() * segments.len());
            let mut keys = Vec::with_capacity(restores.len() * segments.len());
            for (plane_idx, &(config, _)) in restores.iter().enumerate() {
                let gpu = self.gpu(config.device)?;
                gpus.push(gpu);
                for &part_idx in segments {
                    let part = &config.parts[part_idx];
                    if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                        continue;
                    }
                    let key = self.part_key(config.name, part, &gpu)?;
                    requests.push((plane_idx, part_idx, key));
                    keys.push(key);
                }
            }
            self.create_and_publish_segments(restores, &requests)?;

            let mut local = lock(&self.inner.local);
            for &(plane_idx, part_idx, key) in &requests {
                let (config, storage) = restores[plane_idx];
                let gpu = gpus[plane_idx];
                if let Some(arc_storage) = local
                    .storages
                    .get(&storage.address())
                    .and_then(Weak::upgrade)
                {
                    let part_offset: u64 = config.parts[..part_idx]
                        .iter()
                        .map(|p| p.length as u64)
                        .sum();
                    let part = &config.parts[part_idx];
                    Self::register_segment_buffer(
                        &mut local,
                        key,
                        gpu,
                        config.device,
                        &arc_storage,
                        part_offset,
                        part.length as u64,
                        part.kind == platform::SegmentKind::DualReadOnly,
                    );
                }
            }
            local.taken.extend(keys.iter().copied());
            local.retained.extend(keys);
            Ok(())
        })();
        if let Err(error) = retained_result {
            for (storage, parts) in created_local {
                let _ = storage.release_segments(&parts);
            }
            return Err(error);
        }
        Ok(())
    }

    fn import_existing_segments(
        &self,
        config: &SegmentedConfig<'_>,
        storage: &Storage,
        segments: &[usize],
    ) -> Result<usize> {
        if segments.is_empty() {
            return Ok(0);
        }
        let gpu = self.gpu(config.device)?;
        let mut wanted_keys: Vec<(usize, Key)> = Vec::with_capacity(segments.len());
        let mut keys = Vec::with_capacity(segments.len());
        let mut by_key = BTreeMap::new();
        for &part_idx in segments {
            let Some(part) = config.parts.get(part_idx) else {
                return Err(Error::Invalid(format!(
                    "{} has no part {part_idx}",
                    config.name
                )));
            };
            if part.kind == platform::SegmentKind::Guard || !part.is_retained() {
                break;
            }
            let key = self.part_key(config.name, part, &gpu)?;
            wanted_keys.push((part_idx, key));
            keys.push(key);
            by_key.insert(key, part_idx);
        }
        if keys.is_empty() {
            return Ok(0);
        }
        let (got, descriptors) = self.get(
            "importing shared cache segments",
            keys,
            Mode::Standby,
            Vec::new(),
        )?;
        let mut storages: Vec<Option<(StorageRecord, OwnedFd)>> = got
            .storages
            .into_iter()
            .zip(descriptors)
            .map(Some)
            .collect();
        let mut found = BTreeMap::new();
        for tensor in &got.tensors {
            let (record, descriptor) = storages
                .get_mut(tensor.storage as usize)
                .and_then(Option::take)
                .ok_or_else(|| Error::Interface("a retained segment was named twice".into()))?;
            let Some(&part_idx) = by_key.get(&tensor.key) else {
                return Err(Error::Interface("an unasked segment was found".into()));
            };
            let part_len = config.parts[part_idx].length as u64;
            if tensor.offset != 0 || record.bytes != part_len {
                return Err(Error::Interface(
                    "a retained segment does not match its storage".into(),
                ));
            }
            found.insert(tensor.key, descriptor);
        }

        // Keep only the contiguous leading prefix so mapped segments never contain a gap.
        let mut imports: Vec<(usize, OwnedFd)> = Vec::new();
        let mut kept_keys: Vec<Key> = Vec::new();
        let mut skipped_keys: BTreeSet<Key> = BTreeSet::new();
        let mut hit_gap = false;
        for &(part_idx, key) in &wanted_keys {
            if let Some(fd) = found.remove(&key) {
                if hit_gap {
                    skipped_keys.insert(key);
                } else {
                    imports.push((part_idx, fd));
                    kept_keys.push(key);
                }
            } else {
                hit_gap = true;
            }
        }
        let mapped_count = imports.len();
        if mapped_count > 0 {
            let refs: Vec<(usize, &OwnedFd)> = imports.iter().map(|(idx, fd)| (*idx, fd)).collect();
            if let Err(error) = storage.import_segments(&refs) {
                let drop_keys: BTreeSet<Key> = kept_keys.into_iter().chain(skipped_keys).collect();
                let _ = self.release_keys(&drop_keys, "undoing failed shared import");
                return Err(error);
            }
        }
        {
            let mut local = lock(&self.inner.local);
            let arc_storage = local
                .storages
                .get(&storage.address())
                .and_then(Weak::upgrade);
            if let Some(arc_storage) = arc_storage {
                for &(part_idx, _) in &imports {
                    if let Some((_, key)) = wanted_keys.iter().find(|(idx, _)| *idx == part_idx) {
                        let part_offset: u64 = config.parts[..part_idx]
                            .iter()
                            .map(|p| p.length as u64)
                            .sum();
                        let part = &config.parts[part_idx];
                        Self::register_segment_buffer(
                            &mut local,
                            *key,
                            gpu,
                            config.device,
                            &arc_storage,
                            part_offset,
                            part.length as u64,
                            part.kind == platform::SegmentKind::DualReadOnly,
                        );
                    }
                }
            }
            local.taken.extend(kept_keys.iter().copied());
            local.retained.extend(kept_keys);
        }
        if !skipped_keys.is_empty() {
            let _ = self.release_keys(&skipped_keys, "releasing non-contiguous shared segments");
        }
        Ok(mapped_count)
    }
}

/// Maps into `storage`, a segmented storage whose retained part `index` is named by
/// `keys[index]`, every part `found` holds the descriptor of, all at once
/// (`Storage::import_segments`), and returns which parts were mapped.
///
/// # Errors
///
/// What the device refuses of a mapping.
fn import_found(
    storage: &Storage,
    keys: &[Option<Key>],
    mut found: BTreeMap<Key, OwnedFd>,
) -> Result<Vec<bool>> {
    let imports: Vec<(usize, OwnedFd)> = keys
        .iter()
        .enumerate()
        .filter_map(|(index, key)| {
            key.as_ref()
                .and_then(|key| found.remove(key))
                .map(|descriptor| (index, descriptor))
        })
        .collect();
    let lent: Vec<(usize, &OwnedFd)> = imports
        .iter()
        .map(|(index, descriptor)| (*index, descriptor))
        .collect();
    storage.import_segments(&lent)?;

    let mut imported = vec![false; keys.len()];
    for (index, _) in &imports {
        imported[*index] = true;
    }
    Ok(imported)
}

/// The record of the one-dimensional byte tensor of `bytes` bytes at byte `offset` of the first
/// storage a `put` names (the caller sets [`TensorRecord::storage`] for another). The server
/// never interprets a tensor's bytes, so every storage this crate publishes is stated as bytes;
/// its owner knows what they hold.
pub(super) fn byte_tensor(
    key: Key,
    name: String,
    offset: u64,
    bytes: u64,
    access: Sharing,
) -> TensorRecord {
    TensorRecord {
        key,
        name,
        storage: 0,
        offset,
        bytes,
        dtype: "uint8".into(),
        shape: vec![bytes],
        strides: vec![1],
        access,
    }
}

/// Bytes of exclusive tensors on `gpu` retained exclusively by `(scope, epoch)` that this rank
/// has not yet taken.
///
/// Uses each tensor's own byte span (`shape` product for `uint8` byte tensors) rather than
/// `tensor.storage_bytes`, because packed KV segments place multiple exclusive tensors inside one
/// shared physical VMM allocation; summing `storage_bytes` across them would overcount by the
/// number of parts per segment.
fn untaken_device_bytes(
    listing: &storage::Listing,
    scope: &Scope,
    epoch: u64,
    gpu: [u8; 16],
    taken: &BTreeSet<Key>,
) -> u64 {
    listing
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.access == Sharing::Private
                && tensor.location == Location::Device { gpu }
                && tensor
                    .retainers
                    .iter()
                    .any(|retainer| retainer.scope == *scope && retainer.epoch == epoch)
                && tensor
                    .retainers
                    .iter()
                    .all(|retainer| retainer.epoch == epoch)
                && !taken.contains(&tensor.key)
        })
        .map(|tensor| {
            if tensor.dtype == "uint8" && !tensor.shape.is_empty() {
                tensor
                    .shape
                    .iter()
                    .copied()
                    .fold(1_u64, u64::saturating_mul)
            } else {
                tensor.storage_bytes
            }
        })
        .sum()
}

/// The name a part of a segmented storage is retained under.
fn segment_name(name: &str, part: &SegmentPart) -> String {
    format!("{name}#{}/{}", part.column, part.segment.ordinal)
}

/// The storage a retained tensor named `name` belongs to: the segmented storage of a part
/// ([`segment_name`]), or the whole storage of that name.
fn storage_of(name: &str) -> &str {
    name.split_once('#').map_or(name, |(storage, _)| storage)
}

/// A Storage Server failure while the rank was doing `what`.
fn storage_error(what: &str, error: storage::Error) -> Error {
    Error::transport_source(what, error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lost rank's relaunch takes the parts of every segmented storage its predecessor left:
    /// the first of them that creates a part releases only what its own predecessor left under
    /// other keys, never the parts of the storages the rank takes after it, which those then map
    /// rather than create anew.
    #[test]
    fn a_relaunched_storage_that_creates_parts_leaves_the_next_storage_s_parts() {
        use crate::storage::exclusive::CacheSegment;
        use storage::Claimant;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        const EPOCH: u64 = 2;
        const KEYS: &str = "prefix_cache.key.values";
        const VALUES: &str = "prefix_cache.value.values";

        let server = StorageServer::start();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model-0".into(),
            rank: 0,
        };
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: EPOCH,
                generation: 6,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope.clone()], Vec::new())
            .unwrap();

        // The lost rank (launch generation 6) left its parts of segment 2/0 of the key and the
        // value planes, and a part of the key plane of another length that its relaunch does
        // not ask for. The server never interprets a storage, so host storage stands in for them.
        let (found, next, stale, created) =
            (Key([1; 32]), Key([2; 32]), Key([3; 32]), Key([4; 32]));
        let parts = [
            (found, format!("{KEYS}#0/0"), 4096),
            (next, format!("{VALUES}#0/0"), 4096),
            (stale, format!("{KEYS}#0/0"), 8192),
        ];
        let mut lost = Client::connect(
            &server.socket,
            Role::Worker {
                scope: scope.clone(),
                generation: 6,
                claim,
                epoch: EPOCH,
            },
        )
        .unwrap();
        let mut tensors = Vec::new();
        let mut storages = Vec::new();
        for (index, (key, name, bytes)) in parts.iter().enumerate() {
            let segment = Segment {
                epoch: EPOCH,
                ordinal: 0,
            };
            let (storage, _, _) = lost
                .allocate(Location::Host { numa_node: None }, *bytes, Some(segment))
                .unwrap();
            let mut tensor = byte_tensor(*key, name.clone(), 0, *bytes, Sharing::Private);
            tensor.storage = index as u32;
            tensors.push(tensor);
            storages.push(storage);
        }
        lost.put(storages, tensors).unwrap();
        drop(lost);

        // The relaunch (generation 7) takes its key plane of segments 2/0, which its predecessor
        // left, and 2/1, which it creates.
        let launch = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: EPOCH,
            standby: false,
            standby_storage: StandbyStorage::default(),
        };
        let relaunch = StorageClient::connect_rank(&launch, "model-0", 0, 7).unwrap();
        let part = |ordinal| SegmentPart {
            length: 4096,
            column: 0,
            segment: CacheSegment {
                epoch: EPOCH,
                ordinal,
                units: 1,
            },
            create: true,
            kind: platform::SegmentKind::ReadWrite,
            local: false,
        };
        let key_parts = [part(0), part(1)];
        let config = SegmentedConfig {
            name: KEYS,
            device: DeviceId(0),
            parts: &key_parts,
            access: &[],
            spares: &[],
            dual: false,
        };
        let (got, _descriptors) = relaunch
            .take_parts(&config, &[Some(found), Some(created)])
            .unwrap();
        assert_eq!(got.missing, [created]);
        let taken: Vec<Key> = got.tensors.iter().map(|tensor| tensor.key).collect();
        assert_eq!(taken, [found]);

        // Before creating 2/1 it released the stale part of its own plane; the value plane's part
        // stays for the value plane, which the rank takes next.
        let listing = relaunch.list("listing in test").unwrap();
        let retained: BTreeSet<Key> = listing
            .tensors
            .iter()
            .filter(|tensor| relaunch.retains(tensor))
            .map(|tensor| tensor.key)
            .collect();
        assert_eq!(retained, BTreeSet::from([found, next]));
    }

    /// A relaunch after a predecessor was killed mid-grow (having published ungranted segments of
    /// one plane before `grant`) takes only the buffer pool's granted segments (`create == true`)
    /// and releases the orphaned ungranted segments of that plane without touching the next plane.
    #[test]
    fn a_relaunch_releases_ungranted_orphan_segments_from_an_interrupted_grow() {
        use crate::storage::exclusive::CacheSegment;
        use storage::Claimant;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        const EPOCH: u64 = 2;
        const KEYS: &str = "prefix_cache.key.values";
        const VALUES: &str = "prefix_cache.value.values";

        let server = StorageServer::start();
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model-0".into(),
            rank: 0,
        };
        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: EPOCH,
                generation: 6,
                claim: None,
            },
        )
        .unwrap();
        let claim = head
            .claim(Claimant::Head, EPOCH, vec![scope.clone()], Vec::new())
            .unwrap();

        // Predecessor had segment 0 granted on both planes, then published segment 1 of the key
        // plane before being killed mid-grow (before publishing value segment 1 or calling grant).
        let (key0, key1_orphan, val0) = (Key([11; 32]), Key([12; 32]), Key([13; 32]));
        let parts = [
            (key0, format!("{KEYS}#0/0"), 0_u32),
            (key1_orphan, format!("{KEYS}#0/1"), 1_u32),
            (val0, format!("{VALUES}#0/0"), 0_u32),
        ];
        let mut lost = Client::connect(
            &server.socket,
            Role::Worker {
                scope: scope.clone(),
                generation: 6,
                claim,
                epoch: EPOCH,
            },
        )
        .unwrap();
        let mut tensors = Vec::new();
        let mut storages = Vec::new();
        for (index, (key, name, ordinal)) in parts.iter().enumerate() {
            let segment = Segment {
                epoch: EPOCH,
                ordinal: *ordinal,
            };
            let (storage, _, _) = lost
                .allocate(Location::Host { numa_node: None }, 4096, Some(segment))
                .unwrap();
            let mut tensor = byte_tensor(*key, name.clone(), 0, 4096, Sharing::Private);
            tensor.storage = index as u32;
            tensors.push(tensor);
            storages.push(storage);
        }
        lost.put(storages, tensors).unwrap();
        drop(lost);

        // Relaunch opens against the buffer pool's granted table: segment 0 granted (`create = true`),
        // segment 1 ungranted (`create = false`).
        let launch = StorageLaunch {
            socket: server.socket.to_string_lossy().into_owned(),
            deployment: DEPLOYMENT.into(),
            claim: claim.0,
            tcp: None,
            peers: Vec::new(),
            epoch: EPOCH,
            standby: false,
            standby_storage: StandbyStorage::default(),
        };
        let relaunch = StorageClient::connect_rank(&launch, "model-0", 0, 7).unwrap();
        let part = |ordinal, create| SegmentPart {
            length: 4096,
            column: 0,
            segment: CacheSegment {
                epoch: EPOCH,
                ordinal,
                units: 1,
            },
            create,
            kind: platform::SegmentKind::ReadWrite,
            local: false,
        };
        let key_parts = [part(0, true), part(1, false)];
        let config = SegmentedConfig {
            name: KEYS,
            device: DeviceId(0),
            parts: &key_parts,
            access: &[],
            spares: &[],
            dual: false,
        };
        let (got, _descriptors) = relaunch
            .take_parts(&config, &[Some(key0), Some(key1_orphan)])
            .unwrap();
        assert!(got.missing.is_empty());
        let taken: Vec<Key> = got.tensors.iter().map(|tensor| tensor.key).collect();
        assert_eq!(taken, [key0]);

        // The orphaned key segment 1 was dropped so subsequent grows can republish it cleanly,
        // while segment 0 of both planes stays retained.
        let listing = relaunch.list("listing in test").unwrap();
        let retained: BTreeSet<Key> = listing
            .tensors
            .iter()
            .filter(|tensor| relaunch.retains(tensor))
            .map(|tensor| tensor.key)
            .collect();
        assert_eq!(retained, BTreeSet::from([key0, val0]));
    }

    /// Packed KV segments publish multiple exclusive `uint8` tensors backed by one shared
    /// `StorageRecord`; `untaken_device_bytes` must count each tensor's own span rather than
    /// overcounting the shared storage's full byte length once per tensor.
    #[test]
    fn untaken_device_bytes_does_not_overcount_packed_shared_storage() {
        let gpu = [7_u8; 16];
        let scope = Scope {
            deployment: "dep".into(),
            group: "model-0".into(),
            rank: 0,
        };
        let retainer = storage::protocol::Retainer {
            scope: scope.clone(),
            epoch: 3,
        };
        let mut tensors = Vec::new();
        for i in 0_u8..4 {
            tensors.push(TensorListing {
                key: Key([i + 1; 32]),
                name: format!("prefix_cache.key.values#{i}/0"),
                scopes: vec![scope.clone()],
                retainers: vec![retainer.clone()],
                location: Location::Device { gpu },
                storage_bytes: 4 * 4096,
                dtype: "uint8".into(),
                shape: vec![4096],
                access: Sharing::Private,
                writer: None,
                publisher: 3,
                private: false,
            });
        }
        let listing = storage::Listing {
            tensors,
            device_bytes: Vec::new(),
            host_bytes: Vec::new(),
            deployments: Vec::new(),
            connector: false,
            children: Vec::new(),
            transfer: None,
            quotas: Vec::new(),
            buffer_pools: Vec::new(),
        };

        let all_untaken = untaken_device_bytes(&listing, &scope, 3, gpu, &BTreeSet::new());
        assert_eq!(all_untaken, 4 * 4096);

        let one_taken =
            untaken_device_bytes(&listing, &scope, 3, gpu, &BTreeSet::from([Key([1; 32])]));
        assert_eq!(one_taken, 3 * 4096);
    }

    /// `DeviceAccountingHub` must route `end_window` to the exact slot backend that called
    /// `begin_window`, even when a newer co-resident epoch slot registers while the window is
    /// still open; otherwise the Storage Server leaks the prior owner's exclusive device window.
    #[test]
    fn device_accounting_hub_pairs_window_owner_across_slot_registration() {
        struct RecordingSlot {
            id: u64,
            events: Arc<Mutex<Vec<(u64, &'static str)>>>,
        }

        impl StorageAccounting for RecordingSlot {
            fn charge(&self, _device: DeviceId, _total_bytes: u64) -> platform::Result<()> {
                self.events.lock().unwrap().push((self.id, "charge"));
                Ok(())
            }

            fn begin_window(&self, _device: DeviceId) -> platform::Result<()> {
                self.events.lock().unwrap().push((self.id, "begin"));
                Ok(())
            }

            fn end_window(
                &self,
                _device: DeviceId,
                _tag: StorageTag,
                _bytes: u64,
            ) -> platform::Result<()> {
                self.events.lock().unwrap().push((self.id, "end"));
                Ok(())
            }

            fn reclaim(&self, _device: DeviceId, _bytes: u64) -> platform::Result<bool> {
                Ok(false)
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let slot1 = Arc::new(RecordingSlot {
            id: 1,
            events: Arc::clone(&events),
        });
        let slot2 = Arc::new(RecordingSlot {
            id: 2,
            events: Arc::clone(&events),
        });
        let hub = DeviceAccountingHub {
            device: DeviceId(0),
            slots: Mutex::new(vec![(1, 1, Arc::clone(&slot1))]),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
        };

        hub.begin_window(DeviceId(0)).unwrap();
        // A newer co-resident slot registers before `end_window` runs.
        hub.slots.lock().unwrap().push((2, 2, Arc::clone(&slot2)));
        hub.end_window(DeviceId(0), StorageTag::Process, 1024)
            .unwrap();

        // Subsequent windows use the newer active slot end-to-end.
        hub.begin_window(DeviceId(0)).unwrap();
        hub.end_window(DeviceId(0), StorageTag::Process, 2048)
            .unwrap();

        assert_eq!(
            *events.lock().unwrap(),
            vec![(1, "begin"), (1, "end"), (2, "begin"), (2, "end")]
        );
    }

    /// Retiring an earlier co-resident `EpochSlot` must zero `StorageTag::Process` on its
    /// dedicated window connection (not just its main rank connection) so `DisconnectProc` leaves
    /// `0` `lost` bytes, and syncing the surviving slot must keep `StorageTag::Process` exclusively
    /// on the surviving window connection so subsequent `WindowEnd` reductions actually lower the
    /// GPU ledger instead of being masked by a stale peak on the surviving main rank connection.
    #[test]
    fn slot_retirement_clears_window_connection_and_keeps_process_off_survivor_main() {
        use storage::Claimant;
        use testkit::serving::{DEPLOYMENT, StorageServer};

        let server = StorageServer::start();
        let gpu = [0x99_u8; 16];
        let total = 32_u64 << 30;
        let limit = 24_u64 << 30;
        let scope = Scope {
            deployment: DEPLOYMENT.into(),
            group: "model".into(),
            rank: 0,
        };
        // Use a high fake device ordinal isolated from any real CUDA device.
        let device = DeviceId(917);

        let mut head = Client::connect(
            &server.socket,
            Role::Head {
                deployment: DEPLOYMENT.into(),
                epoch: 1,
                generation: 1,
                claim: None,
            },
        )
        .unwrap();
        let claim1 = head
            .claim(Claimant::Head, 1, vec![scope.clone()], Vec::new())
            .unwrap();
        let claim2 = head
            .claim(Claimant::Head, 2, vec![scope.clone()], Vec::new())
            .unwrap();

        let connect_slot = |epoch: u64, claim: Claim| -> Arc<ServingAccounting> {
            let role = Role::Worker {
                scope: scope.clone(),
                generation: epoch,
                claim,
                epoch,
            };
            let mut main = Client::connect(&server.socket, role.clone()).unwrap();
            main.reserve(gpu, total, Some(limit), Vec::new()).unwrap();
            let dedicated =
                FullDuplex::from_client(Client::connect(&server.socket, role).unwrap(), false)
                    .unwrap();
            let storage_client = Arc::new(
                StorageClient::over(
                    main,
                    DEPLOYMENT.into(),
                    Some(scope.clone()),
                    epoch,
                    None,
                    false,
                )
                .unwrap(),
            );
            lock(&storage_client.inner.local).gpus.insert(device.0, gpu);
            Arc::new(ServingAccounting {
                this: storage_client,
                tag: StorageTag::Private,
                gpu,
                total,
                client: dedicated,
            })
        };

        let slot1 = connect_slot(1, claim1);
        let slot2 = connect_slot(2, claim2);

        // Register a DeviceAccountingHub with both co-resident slots (epoch 1 retiring, epoch 2
        // surviving) on `device`.
        let hub = Arc::new(DeviceAccountingHub {
            device,
            slots: Mutex::new(vec![(1, 1, Arc::clone(&slot1)), (2, 2, Arc::clone(&slot2))]),
            window_holder: Mutex::new(None),
            platform_guard: Mutex::new(None),
        });
        let pguard =
            platform::private::register(device, Arc::clone(&hub) as Arc<dyn StorageAccounting>)
                .unwrap();
        *lock(&hub.platform_guard) = Some(pguard);

        // Epoch 1 books 2 GiB Private on `slot1.this` and 6 GiB Process on `slot1.client`.
        slot1.charge(device, 2 << 30).unwrap();
        slot1.begin_window(device).unwrap();
        slot1
            .end_window(device, StorageTag::Process, 6 << 30)
            .unwrap();

        // Epoch 2 books 4 GiB Private on `slot2.this` and 6 GiB Process on `slot2.client`.
        slot2.charge(device, 4 << 30).unwrap();
        let w =
            platform::private::MeasuredWindow::enter(device, StorageTag::Process, 6 << 30).unwrap();
        w.settle_total(6 << 30).unwrap();

        // Drop epoch 1's SlotAccountingGuard while epoch 2 survives.
        drop(SlotAccountingGuard(SlotAccountingKind::Multiplexed {
            hub: Arc::clone(&hub),
            token: 1,
        }));
        drop(slot1);

        // Verify epoch 1 left ZERO bytes (no leaked Process/Private in `lost`), even before
        // `claim(retire=[1])`.
        let quota_after_retire = slot2
            .this
            .usage_raw(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        let ep1_bytes: u64 = quota_after_retire
            .reservations
            .iter()
            .filter(|item| item.epochs.contains(&1))
            .map(|item| item.bytes)
            .sum();
        assert_eq!(ep1_bytes, 0, "retiring slot must leave 0 bytes in ledger");

        // Now settle epoch 2's Process DOWN from 6 GiB to 3 GiB via its MeasurementWindow:
        // because `sync_survivor` never wrote Process onto `slot2.this`, the Storage Server
        // ledger must reflect the exact reduced 3 GiB (no 6 GiB stale peak).
        let w2 =
            platform::private::MeasuredWindow::enter(device, StorageTag::Process, 6 << 30).unwrap();
        w2.settle_total(3 << 30).unwrap();

        let quota_after_settle = slot2
            .this
            .usage_raw(vec![gpu])
            .unwrap()
            .quotas
            .into_iter()
            .next()
            .unwrap();
        let ep2_process: u64 = quota_after_settle
            .reservations
            .iter()
            .filter(|item| item.epochs.contains(&2) && item.tag == StorageTag::Process)
            .map(|item| item.bytes)
            .sum();
        assert_eq!(
            ep2_process,
            3 << 30,
            "surviving epoch Process must lower cleanly with no stale peak on main connection"
        );

        // Clean up the final slot on `device`.
        drop(SlotAccountingGuard(SlotAccountingKind::Multiplexed {
            hub,
            token: 2,
        }));
        drop(slot2);
    }

    /// Verifies that a single [`StorageClient`] connection runs concurrent RPCs and unsolicited
    /// server events (`Event::Reclaim`, `Event::LocalCopy`) in full duplex without lock
    /// inversion or head-of-line blocking: while RPC #1 (`Request::List`) is held unanswered on
    /// the server, unsolicited events still wake `recv_event()` and RPC #2 (`LocalCopyDone`) on a
    /// cloned handle completes immediately before RPC #1 is answered.
    #[test]
    fn full_duplex_concurrent_rpcs_and_unsolicited_events_do_not_block_each_other() {
        use std::os::unix::net::UnixListener;
        use storage::protocol::{
            ClientMessage, Event, Listing, Request, Response, ServerMessage, Welcome,
        };

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("mock-storage.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let gpu = [0xAB_u8; 16];
        let server_thread = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = Connection::new(stream).unwrap();

            let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Hello");
            };
            conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
                &hello,
                storage::protocol::LOCAL_COPY_VERSION,
            )))
            .unwrap();

            // Receive RPC #1 (`List`) and hold it unanswered until RPC #2 completes.
            let (
                ClientMessage::Request {
                    id: list_id,
                    request: Request::List,
                },
                _,
            ) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Request::List");
            };

            // Push unsolicited `Event::Reclaim` and `Event::LocalCopy` while RPC #1 is in flight.
            conn.deliver(&ServerMessage::Event(Event::Reclaim {
                gpu,
                bytes: 64 << 20,
            }))
            .unwrap();
            conn.deliver(&ServerMessage::Event(Event::LocalCopy {
                number: 42,
                spans: Vec::new(),
            }))
            .unwrap();

            // Receive RPC #2 (`LocalCopyDone`) from a second caller on the same `StorageClient`
            // and reply out-of-order BEFORE answering RPC #1.
            let (
                ClientMessage::Request {
                    id: done_id,
                    request:
                        Request::LocalCopyDone {
                            number: 42,
                            ok: true,
                            fallback: false,
                        },
                },
                _,
            ) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Request::LocalCopyDone");
            };
            conn.deliver(&ServerMessage::Response {
                id: done_id,
                response: Response::LocalCopyNoted,
            })
            .unwrap();

            // Now answer RPC #1.
            conn.deliver(&ServerMessage::Response {
                id: list_id,
                response: Response::Listing(Box::new(Listing {
                    tensors: Vec::new(),
                    device_bytes: Vec::new(),
                    host_bytes: Vec::new(),
                    deployments: Vec::new(),
                    connector: false,
                    children: Vec::new(),
                    transfer: None,
                    quotas: Vec::new(),
                    buffer_pools: Vec::new(),
                })),
            })
            .unwrap();
        });

        let head = StorageClient::connect_head(&sock, "dep", 1, 1, [1_u8; 16]).unwrap();

        // Thread 1 blocks on RPC #1 (`List`) while thread 2 consumes events and completes RPC #2.
        let head_rpc1 = head.clone();
        let rpc1_thread = std::thread::spawn(move || head_rpc1.list("in-flight list"));

        match head.recv_event() {
            Some(Event::Reclaim {
                gpu: got_gpu,
                bytes: got_bytes,
            }) => {
                assert_eq!(got_gpu, gpu);
                assert_eq!(got_bytes, 64 << 20);
            }
            other => panic!("expected Event::Reclaim while RPC #1 is in flight, got {other:?}"),
        }
        match head.recv_event() {
            Some(Event::LocalCopy { number: 42, .. }) => {}
            other => panic!("expected Event::LocalCopy while RPC #1 is in flight, got {other:?}"),
        }

        // Complete RPC #2 on the same `StorageClient` while RPC #1 is still unanswered.
        head.local_copy_done(42, true, false).unwrap();

        // Now RPC #1 completes cleanly.
        let listing = rpc1_thread.join().unwrap().unwrap();
        assert!(listing.tensors.is_empty());
        server_thread.join().unwrap();
    }

    /// Verifies that server disconnect immediately fails all in-flight RPCs and wakes any thread
    /// blocked in `recv_event()` without hanging.
    #[test]
    fn full_duplex_disconnect_fails_inflight_rpcs_and_wakes_event_waiters() {
        use std::os::unix::net::UnixListener;
        use storage::protocol::{ClientMessage, Request, ServerMessage, Welcome};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("mock-disconnect.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let server_thread = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut conn = Connection::new(stream).unwrap();
            let (ClientMessage::Hello(hello), _) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Hello");
            };
            conn.deliver(&ServerMessage::Welcome(Welcome::of_version(
                &hello,
                storage::protocol::LOCAL_COPY_VERSION,
            )))
            .unwrap();
            let (
                ClientMessage::Request {
                    request: Request::List,
                    ..
                },
                _,
            ) = conn.recv_next_with::<ClientMessage>().unwrap()
            else {
                panic!("expected Request::List");
            };
            // Drop socket without replying.
            drop(conn);
        });

        let head = StorageClient::connect_head(&sock, "dep", 1, 1, [2_u8; 16]).unwrap();
        let head_events = head.clone();
        let event_thread = std::thread::spawn(move || head_events.recv_event());

        let result = head.list("disconnecting list");
        assert!(result.is_err(), "disconnect must fail in-flight RPC");
        assert!(
            event_thread.join().unwrap().is_none(),
            "disconnect must wake recv_event() with None"
        );
        server_thread.join().unwrap();
    }
}
