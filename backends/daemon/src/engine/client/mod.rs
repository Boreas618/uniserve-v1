//! The daemon's client of the request interface: one engine process, the
//! requests submitted to it and their events.
//!
//! An [`EngineClient`] holds the connection to an engine process that has
//! reported itself ready. Its reader thread files every frame the engine
//! sends: a request's acceptance and events go to the request's
//! [`EventStream`], the events of one frame as one unit (a step's tokens
//! with their scores and the terminal after them), an artifact's descriptor
//! is mapped into its event, and the engine's state changes to the
//! client's state. The engine's reports of itself (each scheduler's
//! statistics, its memory and weights) go to the link's statistics thread,
//! which records them through the client's statistics sink: recording a
//! report writes thousands of series (a mixture-of-experts model's per-expert
//! token counts), and the reader, which every request's events pass, never
//! waits on it.
//!
//! The link ending proves nothing of the engine: an engine whose link closed, failed or broke
//! the request interface may still run, computing its requests. Its client then stops the
//! engine's process through the daemon's supervision, and the requests still in flight migrate
//! only once the stop reported the process gone, or once the engine itself reported that it
//! stopped before its link closed.

use std::collections::{HashMap, HashSet, VecDeque};
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use proto::report::SchedulerStats;
use proto::request::wire::{self, from_engine, to_engine};
use proto::request::{ArtifactMedia as _, Event, RejectionKind, Request, RequestId};
use proto::{MappedMedia, MediaReceiver};
use service::{Connection, lock};
use tokio::sync::{mpsc, oneshot, watch};

use super::{ENGINE_GROUP, ProcessSocket};
use crate::observation::{Cursor, Store};

pub use super::protocol::*;

/// The seeds of the state the requests migrating out of epoch `epoch` continue with,
/// although the epoch that serves next computes other numerics: an epoch
/// change's `in_flight = keep`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StateSeeds {
    pub epoch: u64,
    /// The prefix seeds of the pages a request continues with
    /// (`CachePolicy::state_seeds`), when the epochs' pages differ.
    pub prefix_seeds: Option<Vec<[u8; 32]>>,
}

impl StateSeeds {
    /// What the requests leaving `previous`'s engine keep when `next`'s
    /// engine serves them on: the state they reached, keyed by what
    /// `previous` computes wherever `next` computes otherwise. `None` when the
    /// two compute the same pages, whose state `next` reads as its own.
    pub fn between(previous: &EngineClient, next: &EngineClient) -> Option<Self> {
        let kept = previous.prefix_seeds();
        let prefix_seeds = (kept != next.prefix_seeds()).then_some(kept);
        prefix_seeds.map(|seeds| Self {
            epoch: previous.epoch(),
            prefix_seeds: Some(seeds),
        })
    }
}

/// A request in flight, as the reader files its frames.
struct Pending {
    /// The request's events, each item the events of one engine frame: one unit, which its
    /// consumer takes together ([`EventStream::same_step`]). Bounded by [`EVENT_CHANNEL_CAPACITY`]
    /// so a peer that ignores [`EVENT_WINDOW`] flow control cannot exhaust daemon memory.
    events: mpsc::Sender<Vec<Event>>,
    /// Sent the request's admission once the engine accepts it, or `None`
    /// when the request ends first.
    accepted: Option<oneshot::Sender<Option<Admission>>>,
    /// The scheduler that serves it, once the engine accepted it.
    scheduler: Option<u32>,
    /// Buffered lender coordinates from `FromEngine::FollowReady` (or `Accepted`) when they
    /// arrive before [`EventStream::arm_follow`] registers its callback.
    follow_ready: Option<AcceptedLender>,
    /// Fire-once callback armed by [`EventStream::arm_follow`], invoked when
    /// `FromEngine::FollowReady` arrives after prefill's `BufferPool::attach` completes.
    on_follow_ready: Option<Box<dyn FnOnce(AcceptedLender) + Send>>,
}

/// Storage lender metadata returned on `wire::FollowReady` (or legacy `wire::Accepted`) once a
/// prefill request's owner is attached in its Storage Server, allowing the daemon to notify the
/// decode replica to start streaming KV follow without racing `Attach`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AcceptedLender {
    pub(crate) endpoint: Option<String>,
    pub(crate) session: u32,
    pub(crate) owner: u64,
}

/// How an engine admitted a request: the scheduler that serves it and the engine's own identity of
/// it (`wire::Accepted::engine_request`).
type Admission = (u32, RequestId);

/// The requests in flight on the engine's request link, and whether the link takes more.
#[derive(Default)]
struct Requests {
    /// Each request in flight, by the identity this connection gave it.
    pending: HashMap<RequestId, Pending>,
    /// Why the link takes no request any more, once its reader ended. The reader's end sets it
    /// under the lock every registration takes ([`EngineClient::register`]), so a request either
    /// registers before the end, which then answers it, or is refused: none lands in the table
    /// after the end took the requests it answers.
    closed: Option<String>,
    /// The requests that left the engine with a lend of their positions while their stream was
    /// still consumed, whose continuation the daemon has not yet seen land where it continues.
    /// That engine may still read what this engine lent them, so the engine stays of use to them
    /// until each one's [`Landing`] is dropped ([`EngineClient::handed_back`]).
    left: HashSet<RequestId>,
}

/// Delivery notification for an outbound frame processed by the dedicated `engine-writer` thread.
enum WriteReply {
    /// Async Tokio caller awaiting the frame write without blocking any Tokio worker thread.
    Async(oneshot::Sender<std::io::Result<()>>),
    /// Synchronous caller (e.g. `attach_to` during live daemon exec) awaiting socket delivery.
    Sync(std::sync::mpsc::SyncSender<std::io::Result<()>>),
}

impl WriteReply {
    fn send(self, result: std::io::Result<()>) {
        match self {
            Self::Async(tx) => {
                let _ = tx.send(result);
            }
            Self::Sync(tx) => {
                let _ = tx.send(result);
            }
        }
    }
}

/// Bounded outbound capacity for async priority-lane frames (4× [`EVENT_WINDOW`]) so a stalled
/// engine socket applies async backpressure instead of growing the write queue unboundedly.
const PRIORITY_WRITE_CAPACITY: usize = EVENT_WINDOW as usize * 4;

/// Bounded outbound capacity for bulk payloads (media conditions, SQL fetch chunks, program
/// bundles) so large frames apply async backpressure on Tokio callers.
const BULK_WRITE_CAPACITY: usize = 64;

/// Bounded capacity of the periodic statistics channel between `engine-reader` and `engine-stats`.
const STATS_QUEUE_CAPACITY: usize = 128;

/// Bounded per-request event channel capacity derived from [`EVENT_WINDOW`] plus headroom for a
/// terminal or link-loss migration event.
const EVENT_CHANNEL_CAPACITY: usize = EVENT_WINDOW as usize + 4;

/// One outbound engine frame queued for the dedicated `engine-writer` thread; with no frame, a
/// barrier whose reply says that every frame queued before it on its lane was written
/// ([`EngineClient::flush`]).
struct Outbound {
    frame: Option<wire::ToEngine>,
    media: Vec<Arc<MappedMedia>>,
    reply: Option<WriteReply>,
    /// Async backpressure permit released automatically once the writer finishes or aborts this
    /// frame; `None` for non-blocking control commands (`Cancel`, `Consumed`, `Shutdown`).
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

/// Two-lane outbound queue feeding the dedicated `engine-writer` thread so control commands,
/// cancellations, and non-media submissions never block behind bulk `ConditionPart` streaming
/// and no Tokio worker thread ever performs blocking socket I/O inside a `std::sync::Mutex`.
#[derive(Default)]
struct PendingWrites {
    /// Control commands, cancellations, and non-media requests (always drained first).
    priority: VecDeque<Outbound>,
    /// Media-bearing submissions / `MediaFetched` payloads carrying multi-chunk `ConditionPart`s.
    bulk: VecDeque<Outbound>,
    /// Set on graceful close: refuse new enqueues, drain already-queued frames, then exit.
    closing: bool,
    /// Set on forced termination/abort: drop queued frames immediately and exit.
    aborted: bool,
}

/// Shared handle to the engine connection's dedicated OS writer thread with bounded async
/// backpressure on both priority and bulk lanes.
struct WriteQueue {
    state: Mutex<PendingWrites>,
    wake: Condvar,
    priority_permits: Arc<tokio::sync::Semaphore>,
    bulk_permits: Arc<tokio::sync::Semaphore>,
}

/// Returns whether a frame of `kind` carrying `media` belongs on the bulk lane.
fn is_bulk_kind(kind: &to_engine::Kind, media: &[Arc<MappedMedia>]) -> bool {
    if !media.is_empty() {
        return true;
    }
    matches!(
        kind,
        to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(
                wire::engine_command::Kind::FetchResponse(_)
                    | wire::engine_command::Kind::MediaFetched(_)
                    | wire::engine_command::Kind::Series(_)
                    | wire::engine_command::Kind::Notify(_)
                    | wire::engine_command::Kind::TuneControllers(_)
                    | wire::engine_command::Kind::ApplyProgram(_)
                    | wire::engine_command::Kind::HoldSanitizer(_)
            ),
        })
    )
}

/// Returns whether `outbound` carries bulk payloads (media conditions, SQL fetch chunks,
/// observation series pushes, subscription notifications, controller/program payloads) that
/// must yield to latency-sensitive hot-path traffic (`Submit`, `Cancel`, `FormatEvents`, `Route`,
/// `Shutdown`, `Attach`).
fn is_bulk_outbound(outbound: &Outbound) -> bool {
    if !outbound.media.is_empty() {
        return true;
    }
    outbound
        .frame
        .as_ref()
        .and_then(|frame| frame.kind.as_ref())
        .is_some_and(|kind| is_bulk_kind(kind, &[]))
}

impl WriteQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(PendingWrites::default()),
            wake: Condvar::new(),
            priority_permits: Arc::new(tokio::sync::Semaphore::new(PRIORITY_WRITE_CAPACITY)),
            bulk_permits: Arc::new(tokio::sync::Semaphore::new(BULK_WRITE_CAPACITY)),
        }
    }

    /// Acquires one bounded backpressure permit asynchronously without blocking any Tokio worker
    /// thread; fails with `BrokenPipe` immediately once the write queue closes or aborts.
    async fn acquire_async(
        &self,
        bulk: bool,
    ) -> std::io::Result<tokio::sync::OwnedSemaphorePermit> {
        let sem = if bulk {
            Arc::clone(&self.bulk_permits)
        } else {
            Arc::clone(&self.priority_permits)
        };
        sem.acquire_owned().await.map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the engine's write queue closed",
            )
        })
    }

    fn enqueue(&self, outbound: Outbound) -> bool {
        let mut state = lock(&self.state);
        if state.closing || state.aborted {
            return false;
        }
        if is_bulk_outbound(&outbound) {
            state.bulk.push_back(outbound);
        } else {
            state.priority.push_back(outbound);
        }
        drop(state);
        self.wake.notify_one();
        true
    }

    /// Gracefully stops accepting new frames while letting the writer thread flush any frames
    /// already queued (such as trailing `Consumed`/`Cancel` reports before `detach`).
    fn finish(&self) {
        let mut state = lock(&self.state);
        state.closing = true;
        drop(state);
        self.priority_permits.close();
        self.bulk_permits.close();
        self.wake.notify_all();
    }

    /// Aborts the queue immediately, failing all pending writers without waiting for socket flush.
    fn abort(&self) {
        let mut state = lock(&self.state);
        state.closing = true;
        state.aborted = true;
        let mut dropped = Vec::with_capacity(state.priority.len() + state.bulk.len());
        dropped.extend(state.priority.drain(..));
        dropped.extend(state.bulk.drain(..));
        drop(state);
        self.priority_permits.close();
        self.bulk_permits.close();
        self.wake.notify_all();
        for outbound in dropped {
            if let Some(reply) = outbound.reply {
                reply.send(Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "the engine's write queue closed",
                )));
            }
        }
    }

    fn next(&self) -> Option<Outbound> {
        let mut state = lock(&self.state);
        loop {
            if state.aborted {
                return None;
            }
            if let Some(outbound) = state.priority.pop_front() {
                return Some(outbound);
            }
            if let Some(outbound) = state.bulk.pop_front() {
                return Some(outbound);
            }
            if state.closing {
                return None;
            }
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Runs on the dedicated `engine-writer` thread, performing all blocking socket framing/flushing
/// off Tokio worker threads.
fn write_frames(mut writer: Connection, queue: Arc<WriteQueue>) {
    while let Some(outbound) = queue.next() {
        let result = match &outbound.frame {
            Some(frame) => write_outbound(&mut writer, frame, &outbound.media),
            None => Ok(()),
        };
        if let Some(reply) = outbound.reply {
            reply.send(result);
        } else if let Err(error) = result {
            tracing::debug!(%error, "the engine's connection refused a frame");
        }
    }
}

/// Writes one frame with `media` directly onto `writer` on the dedicated writer thread.
fn write_outbound(
    writer: &mut Connection,
    frame: &wire::ToEngine,
    media: &[Arc<MappedMedia>],
) -> std::io::Result<()> {
    let sent = if writer.peer_addr().is_none() {
        let descriptors: Vec<BorrowedFd<'_>> = media
            .iter()
            .filter_map(|medium| medium.descriptor())
            .collect();
        writer.send_with(frame, &descriptors)
    } else {
        media
            .iter()
            .try_for_each(|medium| {
                let bytes = medium.bytes();
                bytes.chunks(proto::media::PART_BYTES).try_for_each(|data| {
                    writer.deliver(&wire::ToEngine {
                        kind: Some(to_engine::Kind::ConditionPart(wire::MediaPart {
                            size: bytes.len() as u64,
                            data: data.to_vec(),
                        })),
                    })
                })
            })
            .and_then(|()| writer.send(frame))
    };
    sent.and_then(|()| writer.flush())
}

/// The connection's state shared between the client, its streams and its
/// reader/writer threads.
struct Shared {
    writer: Arc<WriteQueue>,
    /// Duplicated socket descriptor used solely by [`EngineClient::detach`] to call
    /// `shutdown(SHUT_RDWR)` without acquiring a lock held across blocking socket writes.
    socket_fd: OwnedFd,
    requests: Mutex<Requests>,
    /// Notified whenever the last request in flight ends ([`EngineClient::drained`]), and
    /// whenever the last request that left the engine with a lend lands where it continues
    /// ([`EngineClient::handed_back`]).
    drained: tokio::sync::Notify,
    /// Monotonic counter incremented whenever any request completes or aborts, waking waiters
    /// blocked on scheduler admission capacity without fixed-interval polling.
    completions: watch::Sender<u64>,
    state: watch::Sender<EngineState>,
    next_id: AtomicU64,
    /// The engine commands awaiting their response, by identity.
    responses: Mutex<HashMap<u64, Responder>>,
    /// The epoch the engine executes, which its statistics are recorded
    /// under.
    epoch: u64,
    /// What the engine serves, as it last stated it: at its start, and again whenever a state it
    /// announces describes it (a generation's switch or rollback that changes its numerics, its
    /// page seeds with them, or its graphs' bounds).
    info: Mutex<EngineInfo>,
    /// Latest protocol-owned `HostResponses` exported by this engine's registered `Handler`
    /// packages; updated on attach, program swap, and fault fallback without per-request locks.
    host_responses: watch::Sender<Option<Arc<hlse::handler::HostResponses>>>,
    /// Set once the client let go of the link without shutting the engine down
    /// ([`EngineClient::detach`]): the link's close is then the client's, not the engine's.
    detached: std::sync::atomic::AtomicBool,
    /// Whether the engine's end is proven, once its link ended ([`end_link`]): `Ok` once the
    /// engine reported that it stopped or the daemon's supervision reaped its process, `Err` with
    /// why the end is not proven. `None` while the link is read.
    ended: watch::Sender<Option<Ended>>,
    /// Structured fault reported alongside `wire::EngineState::Failed`, written before `state`
    /// transitions so waiters observing `EngineState::Failed` always see it without racing.
    fault: Mutex<Option<proto::process::Fault>>,
    /// Leader `CacheView` sink receiving per-step `FromEngine::CacheDelta` frames.
    cache_deltas: Mutex<CacheDeltaReceiver>,
}

/// Callback registered by the leader's `CacheView` to receive scheduler `CacheDelta` frames.
pub(crate) type CacheDeltaSink = Arc<dyn Fn(wire::CacheDelta) + Send + Sync>;

/// Buffers early `CacheDelta` frames (for example, right after daemon `exec` adoption) until the
/// leader attaches its `CacheView` sink, bounded so detached test clients never grow unboundedly.
enum CacheDeltaReceiver {
    Buffering(VecDeque<wire::CacheDelta>),
    Attached(CacheDeltaSink),
}

impl Default for CacheDeltaReceiver {
    fn default() -> Self {
        Self::Buffering(VecDeque::new())
    }
}

const MAX_BUFFERED_CACHE_DELTAS: usize = 256;

/// Where an engine command's response goes: each worker's result, or why the
/// command failed.
type Responder = oneshot::Sender<Result<Response, String>>;

/// What the engine responded to a command with: the reports of an `Operated` response, `None` for
/// a command that reports nothing.
pub(super) type Response = Option<wire::operated::Reports>;

impl Shared {
    /// The continuation of `id`, a request that left the engine with a lend, landed where it
    /// continues, or the request ended: the engine is no longer of use to it
    /// ([`EngineClient::handed_back`]).
    fn landed(&self, id: RequestId) {
        let mut requests = lock(&self.requests);
        if requests.left.remove(&id) && requests.left.is_empty() && requests.pending.is_empty() {
            self.drained.notify_waiters();
        }
    }

    /// Enqueues one frame synchronously on the dedicated `engine-writer` thread and waits for its
    /// write result (used by synchronous live-exec `attach_to`).
    fn write_blocking(&self, kind: to_engine::Kind) -> std::io::Result<()> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let outbound = Outbound {
            frame: Some(wire::ToEngine { kind: Some(kind) }),
            media: Vec::new(),
            reply: Some(WriteReply::Sync(tx)),
            _permit: None,
        };
        if !self.writer.enqueue(outbound) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the engine's write queue closed",
            ));
        }
        rx.recv().unwrap_or_else(|_| {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the engine's writer thread ended",
            ))
        })
    }

    /// Enqueues one frame with `media` onto the dedicated `engine-writer` thread and awaits
    /// completion without blocking any Tokio worker thread.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the connection refused the frame whole and goes on carrying the next
    /// one (a frame longer than a message of the interface takes, `Connection::send`); any other
    /// error is the connection's failure, which its reader reports to every request in flight.
    async fn write_with(
        &self,
        kind: to_engine::Kind,
        media: &[Arc<MappedMedia>],
    ) -> std::io::Result<()> {
        let permit = self
            .writer
            .acquire_async(is_bulk_kind(&kind, media))
            .await?;
        let (tx, rx) = oneshot::channel();
        let outbound = Outbound {
            frame: Some(wire::ToEngine { kind: Some(kind) }),
            media: media.to_vec(),
            reply: Some(WriteReply::Async(tx)),
            _permit: Some(permit),
        };
        if !self.writer.enqueue(outbound) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the engine's write queue closed",
            ));
        }
        rx.await.unwrap_or_else(|_| {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "the engine's writer thread ended",
            ))
        })
    }

    /// Waits until the writer wrote every frame queued before this call on the priority lane:
    /// the commands of requests (`Cancel`, `Consumed`, `Takeover`) and control commands.
    fn flush(&self) {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let barrier = Outbound {
            frame: None,
            media: Vec::new(),
            reply: Some(WriteReply::Sync(tx)),
            _permit: None,
        };
        // A closed queue or an ended writer writes nothing more: the connection is gone, and with
        // it every request the engine streamed on it.
        if self.writer.enqueue(barrier) {
            let _ = rx.recv();
        }
    }

    /// Enqueues one fire-and-forget frame to the engine's priority lane without blocking; a closed
    /// connection is the reader's to report.
    fn send(&self, kind: to_engine::Kind) {
        let outbound = Outbound {
            frame: Some(wire::ToEngine { kind: Some(kind) }),
            media: Vec::new(),
            reply: None,
            _permit: None,
        };
        if !self.writer.enqueue(outbound) {
            tracing::debug!("the engine's write queue closed before sending a frame");
        }
    }

    /// Submits `request` with the containers of its conditions (a media request's
    /// `MediaRequest::containers`, in condition order), awaiting completion on the dedicated
    /// writer thread without blocking Tokio workers. `scheduler` is the engine's scheduler the
    /// request names, the one the leader's routing program chose.
    ///
    /// # Errors
    ///
    /// As [`Self::write_with`].
    async fn submit(&self, request: &Request, scheduler: Option<u32>) -> std::io::Result<()> {
        let media: &[Arc<MappedMedia>] = match request {
            Request::Media(media) => &media.containers,
            Request::Generation(_) => &[],
        };
        let submit = to_engine::Kind::Submit(wire::Submit {
            requests: vec![wire::Request {
                scheduler,
                ..request.to_wire()
            }],
        });
        self.write_with(submit, media).await
    }

    /// Sends `command`, built with the identity its response matches, and awaits the response.
    ///
    /// # Errors
    ///
    /// Fails at once when the connection refuses the command's frame: a command longer than a
    /// message of the interface takes is refused whole while the connection goes on (the
    /// connection's `InvalidInput`), so the engine never receives it and nothing would ever
    /// respond to it. Fails when the engine ends before it responds.
    pub(super) async fn ask(
        &self,
        command: impl FnOnce(u64) -> wire::engine_command::Kind,
    ) -> Result<Response, String> {
        self.ask_with(command, &[]).await
    }

    /// [`Self::ask`], with `media` beside the command's frame ([`Self::write_with`]).
    async fn ask_with(
        &self,
        command: impl FnOnce(u64) -> wire::engine_command::Kind,
        media: &[Arc<MappedMedia>],
    ) -> Result<Response, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (responder, response) = oneshot::channel();
        // Registered before the frame is written, so a response that arrives at once finds it.
        lock(&self.responses).insert(id, responder);
        let sent = self
            .write_with(
                to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(command(id)),
                }),
                media,
            )
            .await;
        if let Err(error) = sent {
            lock(&self.responses).remove(&id);
            return Err(format!(
                "the engine's connection refused the command: {error}"
            ));
        }
        // The reader marks the engine closed before it drains `self.responses`. Only fail early if
        // our entry is still sitting unclaimed in `self.responses`; if the reader already removed
        // it (either to deliver `Operated` or to drop it on EOF), `response.await` carries the
        // authoritative result without discarding an already-received reply.
        if matches!(
            *self.state.borrow(),
            EngineState::Stopped | EngineState::Failed(_)
        ) && lock(&self.responses).remove(&id).is_some()
        {
            return Err("the engine ended before it responded".to_owned());
        }
        response
            .await
            .unwrap_or_else(|_| Err("the engine ended before it responded".to_owned()))
    }

    /// Aborts the outbound queue and shuts the underlying socket down both ways without acquiring
    /// any lock held across blocking socket writes.
    fn shutdown_link(&self) {
        self.writer.abort();
        let _ = rustix::net::shutdown(&self.socket_fd, rustix::net::Shutdown::Both);
    }

    /// Sends a command for one request.
    fn command(&self, request: RequestId, kind: wire::command::Kind) {
        self.send(to_engine::Kind::Command(wire::Command {
            request: request.0,
            kind: Some(kind),
        }));
    }
}

/// The client of one engine process that serves requests.
pub struct EngineClient {
    shared: Arc<Shared>,
    reader: Mutex<Option<std::thread::JoinHandle<()>>>,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// The daemon connection the engine's process lives under, which reports
    /// its exit; `None` for an engine whose process another connection
    /// supervises (an update's target), or once passed to a daemon's next image
    /// ([`Self::take_control`]).
    control: Mutex<Option<Connection>>,
    /// The launch number the engine's process is supervised under.
    engine: u64,
    /// The host the engine runs on, when this daemon's engine
    /// control started it.
    host: Option<String>,
    /// The engines on the other hosts, when the worker group has ranks on
    /// other hosts: one client per peer, which this client holds so that they
    /// end with it.
    peers: Vec<EngineClient>,
    /// The version of the engine interface the engine's request link agreed on, which the
    /// engine speaks on every link; `None` for a client made without a hello.
    interface: Option<u32>,
    /// The build the engine runs, as its hello stated it, when this daemon adopted it: an engine
    /// a daemon of another image started runs that image's build.
    build: Option<String>,
    /// The SDK ABI identity (`hlse::abi::IDENTITY`) the engine process reported in its request
    /// hello; `None` for an earlier engine build that did not state it.
    abi_identity: Option<String>,
}

/// The initial state and any local shared-memory [`service::AtomicPage`]s carried beside an
/// engine's first ready announcement (`Serving` on cold start or daemon adoption, `Parked` on an
/// epoch update), handed into [`EngineClient::with_initial`] so live `/metrics` counters attach
/// from step 1 without waiting for a later `State` announcement.
pub(crate) struct ReadyEngine {
    pub(crate) info: EngineInfo,
    pub(crate) state: EngineState,
    pub(crate) live_pages: Vec<Arc<service::AtomicPage>>,
}

impl EngineClient {
    /// A client of the engine of epoch `epoch` that runs as `process`, read through `reader` and
    /// written through `writer`, two ends of one connection, over which the engine reported
    /// itself in `state` (ready or standing by) with `info`; frames `reader` already holds are
    /// filed first. `stats` receives the schedulers' statistics. The client keeps the control
    /// connection the process lives under, if it has one; the process ends with it.
    ///
    /// # Errors
    ///
    /// Fails when the reader thread cannot start.
    pub fn new(
        reader: Connection,
        writer: Connection,
        epoch: u64,
        info: EngineInfo,
        state: EngineState,
        stats: StatsSink,
        process: EngineProcess,
    ) -> anyhow::Result<Self> {
        Self::with_initial(
            reader,
            writer,
            epoch,
            ReadyEngine {
                info,
                state,
                live_pages: Vec::new(),
            },
            stats,
            process,
        )
    }

    /// Like [`Self::new`], additionally seeding any [`service::AtomicPage`] descriptors carried
    /// beside the engine's initial `State` frame onto the statistics channel ahead of the first
    /// periodic `Output::Stats`.
    ///
    /// # Errors
    ///
    /// Fails when the reader or writer thread cannot start.
    pub(crate) fn with_initial(
        reader: Connection,
        writer: Connection,
        epoch: u64,
        ready: ReadyEngine,
        stats: StatsSink,
        process: EngineProcess,
    ) -> anyhow::Result<Self> {
        let ReadyEngine {
            info,
            state,
            live_pages,
        } = ready;
        let EngineProcess {
            engine,
            processes,
            control,
        } = process;
        let socket_fd = writer.as_fd().try_clone_to_owned()?;
        let write_queue = Arc::new(WriteQueue::new());
        let (state, _) = watch::channel(state);
        let initial_host_responses = info.host_responses.clone();
        let shared = Arc::new(Shared {
            writer: Arc::clone(&write_queue),
            socket_fd,
            requests: Mutex::default(),
            drained: tokio::sync::Notify::new(),
            completions: watch::Sender::new(0),
            state,
            next_id: AtomicU64::new(1),
            responses: Mutex::default(),
            epoch,
            info: Mutex::new(info),
            host_responses: watch::Sender::new(initial_host_responses),
            detached: std::sync::atomic::AtomicBool::new(false),
            ended: watch::channel(None).0,
            fault: Mutex::new(None),
            cache_deltas: Mutex::default(),
        });
        let writer_thread = std::thread::Builder::new()
            .name("engine-writer".into())
            .spawn(move || write_frames(writer, write_queue))?;
        let (reports, reported) = std::sync::mpsc::sync_channel::<Report>(STATS_QUEUE_CAPACITY);
        let live_pages_queue: Arc<Mutex<VecDeque<Vec<Arc<service::AtomicPage>>>>> =
            Arc::new(Mutex::new(VecDeque::new()));
        if !live_pages.is_empty() {
            lock(&live_pages_queue).push_back(live_pages);
            let _ = reports.try_send(Report::LivePagesWake);
        }
        let recorder_pages = Arc::clone(&live_pages_queue);
        let recorder = std::thread::Builder::new()
            .name("engine-stats".into())
            .spawn(move || record_reports(&reported, &recorder_pages, &stats, epoch))?;
        let thread = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("engine-reader".into())
                .spawn(move || {
                    read_frames(
                        reader,
                        &shared,
                        &reports,
                        &live_pages_queue,
                        &processes,
                        engine,
                    );
                    // The link's last report is filed: the statistics thread records what it
                    // holds, then the link's end, and the reader ends after it, so joining the
                    // reader joins both.
                    drop(reports);
                    let _ = recorder.join();
                })?
        };
        Ok(Self {
            shared,
            reader: Mutex::new(Some(thread)),
            writer: Mutex::new(Some(writer_thread)),
            control: Mutex::new(control),
            engine,
            host: None,
            peers: Vec::new(),
            interface: None,
            build: None,
            abi_identity: None,
        })
    }

    /// The client of an engine that runs on `host`.
    #[must_use]
    pub(crate) fn on_host(mut self, host: &str) -> Self {
        self.host = Some(host.to_owned());
        self
    }

    /// The client of an engine whose request link agreed on version `version` of the engine
    /// interface.
    #[must_use]
    pub(super) fn speaking(mut self, version: u32) -> Self {
        self.interface = Some(version);
        self
    }

    /// The version of the engine interface the engine speaks, when its hello was responded to here.
    pub fn interface(&self) -> Option<u32> {
        self.interface
    }

    /// The client of an engine whose hello stated that it runs build `build`.
    #[must_use]
    pub(super) fn built(mut self, build: &str) -> Self {
        self.build = Some(build.to_owned());
        self
    }

    /// The build the engine runs, when this daemon adopted it.
    pub fn build(&self) -> Option<&str> {
        self.build.as_deref()
    }

    /// Records the SDK ABI identity stated by the engine's request hello, when non-empty.
    #[must_use]
    pub(super) fn with_abi_identity(mut self, abi_identity: &str) -> Self {
        if !abi_identity.is_empty() {
            self.abi_identity = Some(abi_identity.to_owned());
        }
        self
    }

    /// The SDK ABI identity (`hlse::abi::IDENTITY`) the engine reported, when stated.
    pub fn abi_identity(&self) -> Option<&str> {
        self.abi_identity.as_deref()
    }

    /// The versions of the engine interface this engine and its peers speak: what a hot
    /// exec's next image must speak to go on with them.
    pub fn interfaces(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self)
            .chain(&self.peers)
            .filter_map(|client| client.interface)
    }

    /// The scheduler node's client of a deployment whose other engines `peers` are: they end
    /// with it, and a promotion promotes them with it.
    #[must_use]
    pub(crate) fn with_peers(mut self, peers: Vec<EngineClient>) -> Self {
        self.peers = peers;
        self
    }

    /// The clients of the engines on the other hosts, in the order of [`Self::processes`] after
    /// the scheduler node's.
    pub fn peers(&self) -> &[EngineClient] {
        &self.peers
    }

    /// The host this engine runs on, if known.
    pub fn host(&self) -> Option<&str> {
        self.host.as_deref()
    }

    /// Structured fault announced by this engine when it entered `EngineState::Failed`, if any.
    pub fn fault(&self) -> Option<proto::process::Fault> {
        lock(&self.shared.fault).clone()
    }

    /// Structured fault observed on `host` (if named and present), or the first structured fault
    /// observed on either this engine or any multi-host peer, paired with that engine's host.
    pub(crate) fn observed_fault(
        &self,
        preferred_host: Option<&str>,
    ) -> Option<(Option<String>, proto::process::Fault)> {
        if let Some(target) = preferred_host
            && let Some(found) = std::iter::once(self)
                .chain(&self.peers)
                .find(|client| client.host.as_deref() == Some(target))
                .and_then(|client| client.fault().map(|fault| (client.host.clone(), fault)))
        {
            return Some(found);
        }
        std::iter::once(self)
            .chain(&self.peers)
            .find_map(|client| client.fault().map(|fault| (client.host.clone(), fault)))
    }

    /// State watch receivers for this engine and every multi-host peer engine, each paired with
    /// its host identity when known.
    pub(crate) fn state_watches(&self) -> Vec<(Option<String>, watch::Receiver<EngineState>)> {
        std::iter::once(self)
            .chain(&self.peers)
            .map(|client| (client.host.clone(), client.states()))
            .collect()
    }

    /// Every engine process as the updater commands it, the scheduler node's
    /// first: its host and launch number. Empty for an engine whose host this client was not told.
    pub fn processes(&self) -> Vec<EpochProcess> {
        std::iter::once(self)
            .chain(&self.peers)
            .filter_map(|client| {
                Some(EpochProcess {
                    host: client.host.clone()?,
                    launch: client.engine,
                })
            })
            .collect()
    }

    /// The launch number the engine's process is supervised under.
    pub fn engine(&self) -> Option<u64> {
        Some(self.engine)
    }

    /// The epoch the engine executes.
    pub fn epoch(&self) -> u64 {
        self.shared.epoch
    }

    /// Summarizes what this engine serves for callers outside `daemon::engine`.
    pub fn capabilities(&self) -> EngineCapabilities {
        let info = lock(&self.shared.info);
        EngineCapabilities {
            limits: info.limits.clone(),
            schedulers: info.schedulers,
            max_segment_units: info.segments.iter().map(|group| group.units).max(),
        }
    }

    /// The page seeds of the page chains the engine computes, as it last stated them
    /// ([`EngineInfo::prefix_seeds`]).
    pub fn prefix_seeds(&self) -> Vec<[u8; 32]> {
        lock(&self.shared.info).prefix_seeds.clone()
    }

    /// A session and owner identify a source only within the lending storage server.
    pub fn holds_precopy(&self, lend: &proto::request::Lend, ordinal: u32) -> bool {
        lock(&self.shared.info)
            .precopied
            .as_ref()
            .is_some_and(|copy| {
                copy.endpoint == lend.endpoint
                    && copy.owners.get(&(lend.session, lend.owner)) == Some(&ordinal)
            })
    }

    /// Protocol-owned host-response wire templates exported by this engine's registered
    /// `Handler::declare()` packages, when reported. Cheap `Arc` clone with zero info-mutex lock.
    pub fn host_responses(&self) -> Option<Arc<hlse::handler::HostResponses>> {
        self.shared.host_responses.borrow().clone()
    }

    /// Watches updates to this engine's declared [`hlse::handler::HostResponses`] across program
    /// swaps and fault fallbacks.
    pub fn host_responses_changes(
        &self,
    ) -> watch::Receiver<Option<Arc<hlse::handler::HostResponses>>> {
        self.shared.host_responses.subscribe()
    }

    /// The engine's state as of now.
    pub fn state(&self) -> EngineState {
        self.shared.state.borrow().clone()
    }

    /// Whether the engine is currently in [`EngineState::Serving`].
    pub fn is_serving(&self) -> bool {
        self.state() == EngineState::Serving
    }

    /// Whether the engine process is still connected and able to service protocol/control
    /// operations (including while parked/asleep or draining).
    pub fn is_alive(&self) -> bool {
        !matches!(self.state(), EngineState::Stopped | EngineState::Failed(_))
    }

    /// Monotonic request-completion counter, changing whenever any pending request finishes.
    pub fn completions(&self) -> watch::Receiver<u64> {
        self.shared.completions.subscribe()
    }

    /// The engine's state, observed as it changes.
    pub fn states(&self) -> watch::Receiver<EngineState> {
        self.shared.state.subscribe()
    }

    /// Whether the engine's end is proven, observed as it changes: `None` while its link is read,
    /// then what the link's end established ([`Ended`]). A state of `Failed` or `Stopped` says
    /// only that the engine serves no more; this says whether it still computes.
    pub fn ends(&self) -> watch::Receiver<Option<Ended>> {
        self.shared.ended.subscribe()
    }

    /// Ends the engine and returns once its end is established: shuts its request link down, so
    /// its reader ends the link as for any other end ([`end_link`]), which stops the engine's
    /// process through the daemon's supervision unless the engine reported that it stopped. An
    /// engine whose link ended already is not stopped again; its established end returns.
    ///
    /// # Errors
    ///
    /// Fails, with why, when the engine's end is not proven: its process was not stopped, or this
    /// client let go of the link ([`Self::detach`]) and another connection supervises the engine.
    /// Ends this engine and every multi-host peer engine of its world, returning once every
    /// process's end is proven (its own `Stopped` report or supervision reap).
    pub async fn terminate(&self) -> Ended {
        let clients: Vec<&Self> = std::iter::once(self).chain(&self.peers).collect();
        for client in &clients {
            if client.shared.ended.borrow().is_none() {
                client.shared.shutdown_link();
            }
        }
        let mut first_error: Option<String> = None;
        for client in clients {
            let mut ends = client.ends();
            let outcome = loop {
                if let Some(ended) = ends.borrow_and_update().clone() {
                    break ended;
                }
                if ends.changed().await.is_err() {
                    break Err(
                        "the engine's client closed before its end was established".to_owned()
                    );
                }
            };
            if let Err(error) = outcome
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Submits `request` under an identity of the client's choosing, which
    /// this connection's requests alone are numbered in, to the engine's
    /// scheduler `scheduler` (the one the leader's routing program chose; the
    /// engine's least loaded when `None` or when it has no such scheduler),
    /// and returns its events and the scheduler serving it; the scheduler is
    /// `None` when the request ended at submission, whose terminal event the
    /// stream holds: the engine ended it, or the connection refused its frame
    /// (a request longer than a message of the interface takes), which ends it
    /// at once as `Rejected` (`Invalid`) with the refusal.
    ///
    /// # Errors
    ///
    /// Fails when the engine serves no requests.
    pub async fn submit(
        &self,
        mut request: Request,
        scheduler: Option<u32>,
    ) -> Result<(EventStream, Option<u32>), SubmitError> {
        let id = RequestId(self.shared.next_id.fetch_add(1, Ordering::Relaxed));
        request.set_request_id(id);
        let (events, receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
        let (accepted, acceptance) = oneshot::channel();
        self.register(
            id,
            Pending {
                events,
                accepted: Some(accepted),
                scheduler: None,
                follow_ready: None,
                on_follow_ready: None,
            },
        )?;
        // The stream exists before the acceptance arrives, so that dropping
        // the submission while it waits cancels the request.
        let mut stream = EventStream {
            id,
            engine: None,
            events: receiver,
            step: std::collections::VecDeque::new(),
            shared: Arc::clone(&self.shared),
            consumed: 0,
            reported: 0,
            open: true,
            lent: false,
            handed: false,
        };
        match self.shared.submit(&request, scheduler).await {
            Ok(()) => {}
            // The connection refused the frame whole and goes on: the engine never receives the
            // request, so nothing would ever accept or end it. It ends here, at its submission,
            // with the refusal, which also answers its acceptance with none.
            Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => {
                file(
                    &self.shared,
                    id,
                    vec![Event::Rejected {
                        kind: RejectionKind::Invalid,
                        message: format!("the engine's connection refused the request: {error}"),
                    }],
                );
            }
            // A failed connection is its reader's to report: it ends every request in flight,
            // this one included, as the link's end decides (`end_link`).
            Err(error) => {
                tracing::debug!(%error, "the engine's connection failed during a submission");
            }
        }
        // A closed connection drops the acceptance with the request, whose
        // stream then holds the connection's error event.
        let admission = match acceptance.await {
            Ok(admission) => admission,
            Err(_) => {
                // Nothing took the sender out of `Pending`, so no event of this
                // request ever arrived and no scheduler was named: the engine
                // forgot the request before admitting it. Named here because a
                // response otherwise cannot tell this from a request that was
                // admitted and then abandoned - both end the event stream.
                tracing::warn!(
                    request = id.0,
                    "an engine dropped a request before accepting it"
                );
                None
            }
        };
        let (scheduler, engine) = match admission {
            Some((scheduler, engine)) => (Some(scheduler), Some(engine)),
            None => (None, None),
        };
        stream.engine = engine;
        Ok((stream, scheduler))
    }

    /// Asks this decode engine to begin streaming KV follow for a prefill request running on
    /// another replica. Fire-and-forget over the priority write lane.
    pub(crate) fn follow(&self, follow: wire::Follow) {
        if !self.shared.detached.load(Ordering::Acquire) {
            self.shared.send(to_engine::Kind::Follow(follow));
        }
    }

    /// Asks this decode engine to cancel an in-flight streaming KV follow (e.g. when the prefill
    /// request is cancelled, retargeted, or faulted before handoff). Fire-and-forget over the
    /// priority write lane.
    pub(crate) fn cancel_follow(&self, cancel: wire::CancelFollow) {
        if !self.shared.detached.load(Ordering::Acquire) {
            self.shared.send(to_engine::Kind::CancelFollow(cancel));
        }
    }

    /// Pushes one leader-daemon `CacheSync` update to this engine's router mirror and scheduler
    /// reporting toggle over the ordered priority write lane (strictly ahead of subsequent
    /// `HandleBytes` / `Route` / `Submit` frames).
    pub(crate) fn send_cache_sync(&self, sync: wire::CacheSync) {
        if !self.shared.detached.load(Ordering::Acquire) {
            self.shared.send(to_engine::Kind::CacheSync(sync));
        }
    }

    /// Attaches `sink` to receive every `FromEngine::CacheDelta` frame from this engine, draining
    /// any early deltas buffered before attachment outside the internal lock.
    pub(crate) fn set_cache_delta_sink(&self, sink: CacheDeltaSink) {
        let buffered = {
            let mut receiver = lock(&self.shared.cache_deltas);
            match std::mem::replace(
                &mut *receiver,
                CacheDeltaReceiver::Attached(Arc::clone(&sink)),
            ) {
                CacheDeltaReceiver::Buffering(deltas) => deltas,
                CacheDeltaReceiver::Attached(_) => VecDeque::new(),
            }
        };
        for delta in buffered {
            sink(delta);
        }
    }

    /// Takes the event stream of the request the engine knows as `engine`
    /// over from the connection that consumed it, going on after the
    /// `consumed` events that response took: the daemon's next image
    /// attaches to a request the engine kept running, which is neither
    /// cancelled nor submitted again. This connection gives the request an
    /// identity of its own, which the stream's events and commands carry.
    ///
    /// `acknowledgement` is where the previous consumer's stop-string
    /// acknowledgements stood, for a request whose tokens await the decoder
    /// ([`EventStream`]): the stream counts its text tokens on
    /// from what that consumer received, and states what it acknowledged on
    /// this connection right after the takeover. The previous consumer's own
    /// last acknowledgement travels on its connection, which the engine reads
    /// in no order with this one, and one that arrives after the takeover
    /// names an identity the stream no longer carries; the engine keeps the
    /// highest count it is told, so stating it again is harmless.
    ///
    /// The local receiver is registered before the command is sent, so the
    /// engine's replay of the events after `consumed` reaches the returned
    /// stream even if it arrives first. The engine sends no acceptance for a
    /// takeover: the request is already admitted.
    ///
    /// # Errors
    ///
    /// Fails when the engine serves no requests.
    pub fn take_over(&self, engine: RequestId, consumed: u64) -> Result<EventStream, SubmitError> {
        let request = RequestId(self.shared.next_id.fetch_add(1, Ordering::Relaxed));
        let (events, receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
        self.register(
            request,
            Pending {
                events,
                accepted: None,
                scheduler: None,
                follow_ready: None,
                on_follow_ready: None,
            },
        )?;
        let stream = EventStream {
            id: request,
            engine: Some(engine),
            events: receiver,
            step: std::collections::VecDeque::new(),
            shared: Arc::clone(&self.shared),
            consumed,
            reported: consumed,
            open: true,
            lent: false,
            handed: false,
        };
        self.shared.command(
            request,
            wire::command::Kind::Takeover(wire::Takeover {
                events: consumed,
                engine_request: engine.0,
            }),
        );
        Ok(stream)
    }

    /// Files request `id` among the requests in flight, so the reader routes its frames to it,
    /// unless the engine takes no request: its link ended, or it stated that it failed or
    /// stopped.
    ///
    /// The check and the insertion hold the lock the reader's end takes to close the table and
    /// take its requests, so the reader answers every request this files, and none it refuses.
    ///
    /// # Errors
    ///
    /// Fails when the engine takes no request, with the reason.
    fn register(&self, id: RequestId, pending: Pending) -> Result<(), SubmitError> {
        let mut requests = lock(&self.shared.requests);
        if let Some(reason) = &requests.closed {
            return Err(SubmitError::Unavailable(reason.clone()));
        }
        match self.state() {
            EngineState::Failed(reason) => return Err(SubmitError::Unavailable(reason)),
            EngineState::Stopped => {
                return Err(SubmitError::Unavailable("its process ended".to_owned()));
            }
            EngineState::Starting
            | EngineState::Parked
            | EngineState::Serving
            | EngineState::Draining => {}
        }
        requests.pending.insert(id, pending);
        Ok(())
    }

    /// Waits until this parked engine, and every peer of its world, serves:
    /// its promotion travels on its process link, and it announces here that
    /// it took effect.
    ///
    /// # Errors
    ///
    /// Fails when an engine reports that it failed, as when its cache cannot
    /// hold the requests passed to it, or its connection closes first.
    pub async fn await_serving(&self) -> Result<(), SubmitError> {
        for peer in &self.peers {
            Box::pin(peer.await_serving()).await?;
        }
        let mut states = self.states();
        loop {
            match states.borrow_and_update().clone() {
                EngineState::Serving => return Ok(()),
                EngineState::Failed(reason) => return Err(SubmitError::Unavailable(reason)),
                EngineState::Stopped | EngineState::Draining => {
                    return Err(SubmitError::Unavailable(
                        "the engine ended before it served".to_owned(),
                    ));
                }
                EngineState::Starting | EngineState::Parked => {}
            }
            if states.changed().await.is_err() {
                return Err(SubmitError::Unavailable(
                    "the engine's client closed".to_owned(),
                ));
            }
        }
    }

    /// Waits for the engine's process to exit, as the daemon that started it reports on the
    /// control connection the process lives under, and returns its exit status; `None` for an
    /// engine whose process this client did not start. The daemon reports every exit of a
    /// process it supervises, so the wait ends with the report or with the connection's end.
    ///
    /// # Errors
    ///
    /// Fails when the control connection ends before the exit's report.
    pub fn await_exit(&self) -> anyhow::Result<Option<String>> {
        use proto::process::{Downstream, Event as ProcessEvent, downstream, event};

        let mut control = lock(&self.control);
        let Some(control) = control.as_mut() else {
            return Ok(None);
        };
        loop {
            let message: Downstream = control.recv_next()?;
            if let Some(downstream::Kind::Event(ProcessEvent {
                kind: Some(event::Kind::Exit(exit)),
            })) = message.kind
            {
                return Ok(Some(exit.status));
            }
        }
    }

    /// Number of data-parallel schedulers announced by this engine.
    pub(crate) fn schedulers(&self) -> u32 {
        lock(&self.shared.info).schedulers
    }

    /// The requests in flight on each of the engine's schedulers, by its index: those the engine
    /// accepted and that have not ended.
    pub fn in_flight_by_scheduler(&self) -> Vec<u32> {
        let mut counts = vec![0_u32; lock(&self.shared.info).schedulers as usize];
        for pending in lock(&self.shared.requests).pending.values() {
            if let Some(count) = pending
                .scheduler
                .and_then(|scheduler| counts.get_mut(scheduler as usize))
            {
                *count = count.saturating_add(1);
            }
        }
        counts
    }

    /// The requests submitted to the engine that have not ended.
    pub fn in_flight(&self) -> usize {
        lock(&self.shared.requests).pending.len()
    }

    /// Resolves once no request submitted to the engine is in flight: at once when none is, else
    /// when the last one ends, by its terminal event or the engine's loss.
    pub async fn drained(&self) {
        loop {
            // Registered before the count is read, so an end between the two is not missed.
            let ended = self.shared.drained.notified();
            tokio::pin!(ended);
            ended.as_mut().enable();
            if self.in_flight() == 0 {
                return;
            }
            ended.await;
        }
    }

    /// Resolves once the engine is of no use to any request the daemon gave it: none is in flight
    /// there, and each one that left it with a lend ended or landed on the engine that serves it
    /// next (its [`Landing`] was dropped). A rollback's target that resolves this can be
    /// stopped without losing a request or a lend another engine still reads.
    ///
    /// The caller must have stopped routing new requests to the engine: a request submitted
    /// after this resolved is not awaited.
    pub async fn handed_back(&self) {
        loop {
            // Registered before the table is read, so a change between the two is not missed.
            let changed = self.shared.drained.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            {
                let requests = lock(&self.shared.requests);
                if requests.pending.is_empty() && requests.left.is_empty() {
                    return;
                }
            }
            changed.await;
        }
    }

    /// Sends `command`, built with the identity its response matches, and awaits the response
    /// ([`Shared::ask`]).
    pub(super) async fn ask(
        &self,
        command: impl FnOnce(u64) -> wire::engine_command::Kind,
    ) -> Result<Response, String> {
        self.shared.ask(command).await
    }

    /// Hands `handle` (its `id` the command's own) to the engine's handler and returns what the
    /// handler made of the bytes, answering each `Fetch` the handler reports on the way with the
    /// next rows of its cursor over `store` ([`fetch_session`]).
    ///
    /// The handler of an admin request may fetch, and a handler that fetched waits in the engine
    /// until its fetch is answered: such an exchange runs to its end on a task of its own,
    /// whether or not the caller still waits for it, so the handler always resumes and the
    /// engine's handler thread is never left waiting.
    pub(super) async fn handle_bytes(
        &self,
        handle: wire::HandleBytes,
        store: Option<Store>,
        media: Option<Arc<crate::media::Connector>>,
    ) -> Result<EngineReply, String> {
        // Every handler may fetch: the exchange runs to the handler's response on a task of its
        // own, so a caller that stops waiting never leaves the handler waiting for a fetch.
        let exchange = fetch_session(Arc::clone(&self.shared), handle, store, media);
        let response = tokio::spawn(exchange)
            .await
            .map_err(|error| format!("the request's exchange with its handler ended: {error}"))??;
        match response {
            Some(wire::operated::Reports::HandledBytes(handled)) => Ok(EngineReply::HandledBytes {
                need_more: handled.need_more,
                need_bytes: usize::try_from(handled.need_bytes).unwrap_or(usize::MAX),
                consumed: usize::try_from(handled.consumed).unwrap_or(0),
                response: handled.response,
                close_after: handled.close_after,
                compute: handled.compute,
                subscription: handled.subscription,
                job: handled.job.map(Box::new),
            }),
            other => Err(unexpected("handle_bytes", other)),
        }
    }

    /// Commands the engine to revoke every cached prefix page; requests in
    /// flight keep their pages.
    pub fn flush_cache(&self) {
        self.shared
            .send(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::FlushCache(wire::FlushCache {})),
            }));
    }

    /// Waits until every request command queued on this engine's connection (and on its peers')
    /// was written: a daemon's exec ends the streams it does not hand over with commands that must
    /// reach the engines before the process exits, which it does without running destructors.
    /// Blocks the calling thread.
    pub fn flush(&self) {
        self.shared.flush();
        for peer in &self.peers {
            peer.flush();
        }
    }

    /// Commands the engine to dial the request socket `requests` again, which it then serves as
    /// well: the socket an exec of the daemon keeps listening for its next image.
    ///
    /// The next image has no front on this engine until the dial arrives, so whether the engine
    /// was told is the difference between an exec whose engines go on and one whose engines are
    /// never adopted. Everywhere else a refused frame is the reader's to report, and at an exec
    /// the reader may already be gone — so the write states its own result, at the level an
    /// exec's failure deserves.
    pub fn attach(&self, requests: &str) {
        self.attach_to(requests, None);
    }

    /// Asks this engine (and any peer engines of its multi-host world) to attach to `requests`,
    /// and when `process` is `Some`, also re-attach its process link to the new leader's process
    /// socket before attaching its request front.
    pub fn attach_to(&self, requests: &str, process: Option<&str>) {
        let command = to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(wire::engine_command::Kind::Attach(wire::Attach {
                requests: requests.to_owned(),
                process: process.unwrap_or_default().to_owned(),
            })),
        });
        match self.shared.write_blocking(command) {
            Ok(()) => tracing::info!(
                engine = self.engine,
                daemon = requests,
                process = process.unwrap_or(""),
                "asked the engine to dial the attaching daemon"
            ),
            Err(error) => tracing::warn!(
                engine = self.engine,
                daemon = requests,
                %error,
                "the engine was not asked to dial the attaching daemon: the request \
                 connection refused the command, so the successor waits for a front that will \
                 not come"
            ),
        }
        for peer in &self.peers {
            peer.attach_to(requests, process);
        }
    }

    /// Async counterpart to [`Self::attach_to`] for Tokio callers so sending `Attach` frames to
    /// the engine and its peers never blocks a Tokio worker thread.
    pub async fn attach_to_async(&self, requests: &str, process: Option<&str>) {
        let command = to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(wire::engine_command::Kind::Attach(wire::Attach {
                requests: requests.to_owned(),
                process: process.unwrap_or_default().to_owned(),
            })),
        });
        match self.shared.write_with(command, &[]).await {
            Ok(()) => tracing::info!(
                engine = self.engine,
                daemon = requests,
                process = process.unwrap_or(""),
                "asked the engine to dial the attaching daemon"
            ),
            Err(error) => tracing::warn!(
                engine = self.engine,
                daemon = requests,
                %error,
                "the engine was not asked to dial the attaching daemon: the request \
                 connection refused the command, so the successor waits for a front that will \
                 not come"
            ),
        }
        for peer in &self.peers {
            Box::pin(peer.attach_to_async(requests, process)).await;
        }
    }

    /// The daemon connection the engine's process lives under, for the daemon's next image to
    /// keep across an exec; this client reports no exit afterwards.
    pub fn take_control(&self) -> Option<Connection> {
        lock(&self.control).take()
    }

    /// Drops control ownership of this engine and all its multi-host peers without terminating
    /// them, then closes their request links (used after a planned leader handover).
    pub fn detach_world(&self) {
        let _ = lock(&self.control).take();
        for peer in &self.peers {
            peer.detach_world();
        }
        self.detach();
    }

    /// Gives back the connection [`Self::take_control`] took for an exec that did not replace
    /// the daemon: the engine's process lives under it again.
    pub fn restore_control(&self, control: Connection) {
        *lock(&self.control) = Some(control);
    }

    /// Closes the connection without shutting the engine down, as a client of an engine whose
    /// process another connection supervises does when it is dropped. Waits until the reader
    /// ended.
    pub fn detach(&self) {
        self.shared.detached.store(true, Ordering::Release);
        // Drain already-queued frames (such as final `Consumed` / `Cancel` notices) before
        // shutting down the socket so the peer observes them cleanly.
        self.shared.writer.finish();
        if let Some(writer) = lock(&self.writer).take()
            && writer.join().is_err()
        {
            tracing::warn!("the engine's writer panicked");
        }
        let _ = rustix::net::shutdown(&self.shared.socket_fd, rustix::net::Shutdown::Both);
        let reader = lock(&self.reader).take();
        if let Some(reader) = reader
            && reader.join().is_err()
        {
            tracing::warn!("the engine's reader panicked");
        }
    }

    /// Commands the engine to shut down, finishing every request in flight
    /// as aborted, and waits until its connection closes.
    pub fn shutdown(&self) {
        if self.shared.detached.load(Ordering::Acquire) {
            return;
        }
        self.shared
            .send(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            }));
        let reader = lock(&self.reader).take();
        if let Some(reader) = reader
            && reader.join().is_err()
        {
            tracing::warn!("the engine's reader panicked");
        }
        self.shared.writer.abort();
        if let Some(writer) = lock(&self.writer).take()
            && writer.join().is_err()
        {
            tracing::warn!("the engine's writer panicked");
        }
    }

    /// Commands this engine (and any peer engines in its world) to shut down gracefully and waits
    /// up to `timeout` for their links to close. Any engine still running past `timeout` is
    /// force-terminated via [`Self::terminate`] (bounded so a stalled process socket cannot hang
    /// daemon exit indefinitely).
    ///
    /// # Errors
    ///
    /// Returns the first forced-termination reason or failure after tearing down every engine in
    /// the world.
    pub async fn shutdown_within(&self, timeout: std::time::Duration) -> Result<(), String> {
        let clients: Vec<&Self> = std::iter::once(self).chain(&self.peers).collect();
        for client in &clients {
            if !client.shared.detached.load(Ordering::Acquire) {
                client
                    .shared
                    .send(to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
                    }));
            }
        }

        let deadline = tokio::time::Instant::now() + timeout;
        // Post-timeout supervision stop budget unified with `supervisor::STOP_BOUND`.
        let terminate_bound = timeout.max(crate::supervision::STOP_BOUND);
        let mut first_error: Option<String> = None;

        for client in clients {
            if client.shared.detached.load(Ordering::Acquire) {
                continue;
            }
            let mut ends = client.ends();
            let settled = tokio::time::timeout_at(deadline, async {
                loop {
                    if ends.borrow_and_update().is_some() {
                        return;
                    }
                    if ends.changed().await.is_err() {
                        return;
                    }
                }
            })
            .await;

            let join_reader = if settled.is_ok() {
                true
            } else {
                tracing::warn!(
                    engine = client.engine,
                    ?timeout,
                    "the engine did not stop within shutdown timeout; forcing termination"
                );
                let terminated = tokio::time::timeout(terminate_bound, client.terminate()).await;
                let (reason, ended) = match terminated {
                    Ok(Ok(())) => (
                        format!(
                            "engine {} did not stop within {:?} and was terminated",
                            client.engine, timeout
                        ),
                        true,
                    ),
                    Ok(Err(detail)) => (
                        format!(
                            "engine {} did not stop within {:?} and forced termination failed: {detail}",
                            client.engine, timeout
                        ),
                        true,
                    ),
                    Err(_) => {
                        // Detach before abandoning the reader so `Drop` never re-blocks on join.
                        client.shared.detached.store(true, Ordering::Release);
                        client.shared.shutdown_link();
                        (
                            format!(
                                "engine {} did not stop within {:?} and termination timed out after {:?}",
                                client.engine, timeout, terminate_bound
                            ),
                            false,
                        )
                    }
                };
                if first_error.is_none() {
                    first_error = Some(reason);
                }
                ended
            };

            if join_reader {
                let reader = lock(&client.reader).take();
                if let Some(reader) = reader {
                    let joined = tokio::task::spawn_blocking(move || reader.join()).await;
                    if matches!(joined, Ok(Err(_)) | Err(_)) {
                        tracing::warn!("the engine's reader panicked");
                    }
                }
            }
        }

        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

impl Drop for EngineClient {
    fn drop(&mut self) {
        // A front of a handoff or a borrowed front owns only its requests. Closing
        // it must not terminate the engine another daemon controls.
        if lock(&self.control).is_some() {
            self.shutdown();
        } else {
            self.detach();
        }
    }
}

/// Why a response to `command` that carries `reports` of another kind is refused: the engine
/// responded another command under its identity.
/// Hands `handle` to the engine's handler and answers each ask the handler reports on the way,
/// until the handler responds otherwise, and returns that response:
///
/// - a `Fetch` with the next rows of its cursor over `store` (declared at its first fetch), a
///   batch of at most `proto::FETCH_MAX_BYTES`. A fetch of a table the request's listener does
///   not admit ([`readable`]), and each fetch without a store, is answered with why it reads
///   nothing. A batch is read on a blocking thread: a cursor takes the store's lock for each
///   series it reads, and writes as many rows as the batch holds.
/// - a `FetchMedia` with the media its URLs name, which `media` resolves under the deployment's
///   `media_config` ([`crate::media`]) and which ride the `MediaFetched` frame, or with the
///   refusal of the first URL it could not resolve.
///
/// # Errors
///
/// As [`Shared::ask`], and when a blocking read could not run.
async fn fetch_session(
    shared: Arc<Shared>,
    handle: wire::HandleBytes,
    store: Option<Store>,
    media: Option<Arc<crate::media::Connector>>,
) -> Result<Response, String> {
    use wire::operated::Reports;

    // The command whose response the handler's next ask is: the `HandleBytes`, then each answer.
    let mut correlation_id = 0;
    let admin = handle.is_admin;
    let mut response = shared
        .ask(|id| {
            correlation_id = id;
            wire::engine_command::Kind::HandleBytes(wire::HandleBytes { id, ..handle })
        })
        .await?;
    // The handler's cursors, by the numbers it gave them; they end with the exchange.
    let mut cursors: HashMap<u32, Cursor> = HashMap::new();
    loop {
        let answered = correlation_id;
        response = match response {
            Some(Reports::Fetch(fetch)) => {
                let (rows, error) = rows(&store, &mut cursors, &fetch, admin).await?;
                shared
                    .ask(|id| {
                        correlation_id = id;
                        wire::engine_command::Kind::FetchResponse(wire::FetchResponse {
                            id,
                            correlation_id: answered,
                            rows,
                            error,
                        })
                    })
                    .await?
            }
            Some(Reports::FetchMedia(fetch)) => {
                let resolved = match &media {
                    Some(media) => media.resolve(&fetch.urls, fetch.inline_bytes).await,
                    None => Err(crate::media::Refusal {
                        position: 0,
                        message: "this daemon resolves no media by URL".to_owned(),
                    }),
                };
                let (fetched, error, refused) = match resolved {
                    Ok(fetched) => (fetched, String::new(), 0),
                    Err(refusal) => (
                        Vec::new(),
                        refusal.message,
                        u32::try_from(refusal.position).unwrap_or(u32::MAX),
                    ),
                };
                shared
                    .ask_with(
                        |id| {
                            correlation_id = id;
                            wire::engine_command::Kind::MediaFetched(wire::MediaFetched {
                                id,
                                correlation_id: answered,
                                error,
                                refused,
                            })
                        },
                        &fetched,
                    )
                    .await?
            }
            other => return Ok(other),
        };
    }
}

/// The next rows of the cursor `fetch` reads, declared over `store` at its first fetch, and why
/// none could be read when none could.
///
/// # Errors
///
/// When the blocking read could not run.
async fn rows(
    store: &Option<Store>,
    cursors: &mut HashMap<u32, Cursor>,
    fetch: &wire::Fetch,
    admin: bool,
) -> Result<(Vec<u8>, String), String> {
    let declared = match (store, cursors.remove(&fetch.cursor)) {
        (_, Some(cursor)) => Ok(cursor),
        _ if !readable(&fetch.table, admin) => Err(format!(
            "a request on this listener reads no table `{}`",
            fetch.table
        )),
        (Some(store), None) => store.cursor(&fetch.table, &fetch.names).await,
        (None, None) => Err("this request reads no observation store".to_owned()),
    };
    Ok(match declared {
        Ok(mut cursor) => {
            // Keep each `FetchResponse` bounded to 1 MiB so bulk `/admin/query` transfers do not
            // monopolize the shared front socket or block live `Submit` / `FormatEvents` frames.
            const FETCH_STREAM_BYTES: usize = 1 << 20;
            let (cursor, rows) = tokio::task::spawn_blocking(move || {
                let rows = cursor.fetch(
                    FETCH_STREAM_BYTES.min(proto::FETCH_MAX_BYTES),
                    proto::FETCH_MAX_ROWS,
                );
                (cursor, rows)
            })
            .await
            .map_err(|error| format!("a read of the observation store failed: {error}"))?;
            cursors.insert(fetch.cursor, cursor);
            (rows, String::new())
        }
        Err(error) => (Vec::new(), error),
    })
}

/// Whether a request's handler reads `table` of the observation store: the series the deployment
/// exports at `/metrics` (`metrics`) on every listener, and every table on the admin socket
/// (`admin`), which only the deployment's operator reaches.
fn readable(table: &str, admin: bool) -> bool {
    admin || table == "metrics"
}

pub(super) fn unexpected(command: &str, reports: Response) -> String {
    format!("the engine responded {command} with {reports:?}")
}

/// A report of the engine of itself, which the reader hands the link's statistics thread
/// ([`record_reports`]) as it arrived.
enum Report {
    /// One scheduler's statistics of the last interval.
    Scheduler(Box<wire::Stats>),
    /// Wake notification for lossless shared-memory live-page batches queued alongside `reports`.
    LivePagesWake,
    /// The main process's allocators, weights, refused routing answers and device-interface
    /// conformance.
    Process(wire::Metrics),
}

/// Records the engine's reports through `stats` in the order the reader filed them, until the
/// reader ends (`reports` closes), then the link's end ([`Stats::Ended`]), the last report the
/// sink receives. `epoch` is the epoch the engine serves.
fn record_reports(
    reports: &std::sync::mpsc::Receiver<Report>,
    live_pages: &Mutex<VecDeque<Vec<Arc<service::AtomicPage>>>>,
    stats: &StatsSink,
    epoch: u64,
) {
    let drain_pages = || {
        let mut drained = VecDeque::new();
        std::mem::swap(&mut drained, &mut *lock(live_pages));
        for pages in drained {
            stats(Stats::LivePages { epoch, pages });
        }
    };
    for report in reports {
        drain_pages();
        match report {
            Report::Scheduler(report) => forward_scheduler_stats(epoch, stats, *report),
            Report::LivePagesWake => {}
            Report::Process(metrics) => {
                stats(Stats::Memory {
                    epoch,
                    host: String::new(),
                    devices: metrics.memory,
                });
                stats(Stats::Weights {
                    epoch,
                    host: String::new(),
                    ranks: metrics.weights,
                });
                if metrics.schedule_refusals > 0 {
                    stats(Stats::RoutingRefusals {
                        epoch,
                        refusals: metrics.schedule_refusals,
                    });
                }
                if !metrics.conformance.is_empty() {
                    stats(Stats::Conformance {
                        epoch,
                        host: String::new(),
                        checked: metrics.conformance,
                    });
                }
            }
        }
    }
    drain_pages();
    stats(Stats::Ended { epoch });
}

/// Files the engine's frames until its request link ends, then ends what the link carried
/// ([`end_link`]): `processes` stops the engine's process `engine` when the link ended without
/// the engine's report that it stopped. The engine's reports of itself go to `reports`.
///
/// The read blocks: it ends with the link, when the engine closes it, when it breaks the request
/// interface, or when the client shuts its socket down ([`EngineClient::detach`]).
fn read_frames(
    mut reader: Connection,
    shared: &Shared,
    reports: &std::sync::mpsc::SyncSender<Report>,
    live_pages: &Mutex<VecDeque<Vec<Arc<service::AtomicPage>>>>,
    processes: &ProcessSocket,
    engine: u64,
) {
    let mut artifact_transfer: Option<MediaReceiver> = None;
    // The leading parts of each response that arrives in parts, by the command it answers.
    let mut response_parts: HashMap<u64, Vec<u8>> = HashMap::new();
    let ended = loop {
        let (message, descriptors) = match reader.recv_next_with::<wire::FromEngine>() {
            Ok(received) => received,
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                break "the engine's request link closed".to_owned();
            }
            Err(error) => break format!("the engine's request link failed: {error}"),
        };
        if let Err(refused) = handle_frame(
            message.kind,
            descriptors,
            &mut artifact_transfer,
            &mut response_parts,
            shared,
            reports,
            live_pages,
        ) {
            break format!("the engine broke the request interface: {refused}");
        }
    };
    // The link is read no more, whatever ended it: shut both of its directions, so an engine
    // that still runs reads its front closed and its writes fail rather than wait on a link
    // nobody reads, and a write of this client's that waits on a full socket returns.
    reader.shutdown();
    end_link(shared, &ended, processes, engine);
}

/// Processes one frame from the engine.
///
/// # Errors
///
/// Fails, with what the frame broke, when the frame breaks the request interface: the link then
/// ends, and the engine with it.
fn handle_frame(
    kind: Option<from_engine::Kind>,
    descriptors: Vec<std::os::fd::OwnedFd>,
    artifact_transfer: &mut Option<MediaReceiver>,
    response_parts: &mut HashMap<u64, Vec<u8>>,
    shared: &Shared,
    reports: &std::sync::mpsc::SyncSender<Report>,
    live_pages: &Mutex<VecDeque<Vec<Arc<service::AtomicPage>>>>,
) -> Result<(), String> {
    match kind {
        Some(from_engine::Kind::ResponsePart(part)) => {
            response_parts
                .entry(part.id)
                .or_default()
                .extend_from_slice(&part.data);
            Ok(())
        }
        Some(from_engine::Kind::ArtifactPart(part)) => {
            append_artifact_part(artifact_transfer, &part)
        }
        Some(from_engine::Kind::Event(event)) => {
            file_events_frame(shared, vec![event], descriptors, artifact_transfer)
        }
        Some(from_engine::Kind::Events(wire::Events { events })) => {
            file_events_frame(shared, events, descriptors, artifact_transfer)
        }
        Some(from_engine::Kind::Accepted(accepted)) => {
            file_accepted(shared, accepted);
            Ok(())
        }
        Some(from_engine::Kind::FollowReady(ready)) => {
            file_follow_ready(shared, ready);
            Ok(())
        }
        Some(from_engine::Kind::CacheDelta(delta)) => {
            let delivery = {
                let mut receiver = lock(&shared.cache_deltas);
                match &mut *receiver {
                    CacheDeltaReceiver::Attached(sink) => Some((Arc::clone(sink), delta)),
                    CacheDeltaReceiver::Buffering(queue) => {
                        if delta.reset {
                            queue.retain(|queued| queued.scheduler != delta.scheduler);
                        }
                        if queue.len() >= MAX_BUFFERED_CACHE_DELTAS {
                            queue.pop_front();
                        }
                        queue.push_back(delta);
                        None
                    }
                }
            };
            if let Some((sink, delta)) = delivery {
                sink(delta);
            }
            Ok(())
        }
        // The statistics thread drains a bounded channel; periodic snapshots drop on backpressure
        // rather than stalling `engine-reader` or growing daemon memory unboundedly.
        Some(from_engine::Kind::Metrics(metrics)) => {
            if let Err(std::sync::mpsc::TrySendError::Full(_)) =
                reports.try_send(Report::Process(metrics))
            {
                tracing::debug!("dropped periodic process metrics snapshot: stats queue full");
            }
            Ok(())
        }
        Some(from_engine::Kind::Stats(report)) => {
            if let Err(std::sync::mpsc::TrySendError::Full(_)) =
                reports.try_send(Report::Scheduler(Box::new(report)))
            {
                tracing::debug!("dropped periodic scheduler stats snapshot: stats queue full");
            }
            Ok(())
        }
        Some(from_engine::Kind::State(state)) => {
            let pages = open_live_pages(&state, &descriptors);
            apply_announced_state(shared, state)?;
            if !pages.is_empty() {
                lock(live_pages).push_back(pages);
                let _ = reports.try_send(Report::LivePagesWake);
            }
            Ok(())
        }
        Some(from_engine::Kind::Operated(mut operated)) => {
            // A response that arrived in parts is its parts, then the rest the `Operated` holds.
            if let Some(mut response) = response_parts.remove(&operated.id)
                && let Some(wire::operated::Reports::HandledBytes(handled)) = &mut operated.reports
            {
                response.append(&mut handled.response);
                handled.response = response;
            }
            deliver_operated(shared, operated);
            Ok(())
        }
        None => Ok(()),
    }
}

/// Appends one chunk of a remote artifact transfer.
///
/// # Errors
///
/// Fails when the chunk cannot be received.
fn append_artifact_part(
    artifact_transfer: &mut Option<MediaReceiver>,
    part: &wire::MediaPart,
) -> Result<(), String> {
    let received = (|| -> std::io::Result<()> {
        let transfer = match artifact_transfer.as_mut() {
            Some(transfer) => transfer,
            None => artifact_transfer.insert(MediaReceiver::new(part.size)?),
        };
        transfer.append(part.size, &part.data)
    })();
    received.map_err(|error| format!("receiving an artifact failed: {error}"))
}

/// Resolves the local or remote artifact media attached to the frame of `events`, the events of
/// one request's unit, into the frame's `Artifact` event, and files the events as one unit.
///
/// # Errors
///
/// Fails when the parts of a remote artifact do not make it or are not followed by their event,
/// when the frame carries more than one artifact, and when its events name more than one request.
fn file_events_frame(
    shared: &Shared,
    events: Vec<wire::Event>,
    mut descriptors: Vec<std::os::fd::OwnedFd>,
    artifact_transfer: &mut Option<MediaReceiver>,
) -> Result<(), String> {
    let artifacts = events
        .iter()
        .filter(|event| matches!(event.kind, Some(wire::event::Kind::Artifact(_))))
        .count();
    if artifacts > 1 {
        return Err(format!("a frame carried {artifacts} artifacts"));
    }
    let mut transfer = artifact_transfer.take();
    if transfer.is_some() && artifacts == 0 {
        return Err("artifact parts were not followed by their event".to_owned());
    }

    let mut unit: Option<(RequestId, Vec<Event>)> = None;
    for event in events {
        let media = match &event.kind {
            Some(wire::event::Kind::Artifact(artifact)) => match transfer.take() {
                Some(transfer) => match transfer.finish(artifact.bytes) {
                    Ok(media) => Some(Arc::new(media) as Arc<dyn proto::request::ArtifactMedia>),
                    Err(error) => return Err(format!("receiving an artifact failed: {error}")),
                },
                None => descriptors
                    .pop()
                    .and_then(|descriptor| {
                        MappedMedia::map(descriptor, artifact.bytes)
                            .inspect_err(|error| {
                                tracing::error!(%error, "an artifact does not map");
                            })
                            .ok()
                    })
                    .map(|media| Arc::new(media) as Arc<dyn proto::request::ArtifactMedia>),
            },
            _ => None,
        };
        let (id, event) = match Event::from_wire(event, media) {
            Ok(decoded) => decoded,
            Err(error) => {
                tracing::error!(%error, "the engine sent an unreadable event");
                continue;
            }
        };
        match &mut unit {
            Some((named, events)) if *named == id => events.push(event),
            Some((named, _)) => {
                return Err(format!(
                    "a frame's events named requests {} and {}",
                    named.0, id.0
                ));
            }
            None => unit = Some((id, vec![event])),
        }
    }
    if let Some((id, events)) = unit {
        file(shared, id, events);
    }
    Ok(())
}

/// Records the engine's acceptance of a submitted request.
fn file_accepted(shared: &Shared, accepted: wire::Accepted) {
    let hook = {
        let mut requests = lock(&shared.requests);
        let Some(pending) = requests.pending.get_mut(&RequestId(accepted.request)) else {
            return;
        };
        pending.scheduler = Some(accepted.scheduler);
        let lender = accepted
            .session
            .zip(accepted.owner)
            .map(|(session, owner)| AcceptedLender {
                endpoint: accepted.endpoint.filter(|ep| !ep.is_empty()),
                session,
                owner,
            });
        let hook = lender.and_then(|lender| {
            if let Some(hook) = pending.on_follow_ready.take() {
                Some((hook, lender))
            } else {
                pending.follow_ready = Some(lender);
                None
            }
        });
        if let Some(responder) = pending.accepted.take() {
            let engine = RequestId(accepted.engine_request);
            let _ = responder.send(Some((accepted.scheduler, engine)));
        }
        hook
    };
    if let Some((hook, lender)) = hook {
        hook(lender);
    }
}

/// Delivers `FromEngine::FollowReady` (emitted strictly after prefill's `BufferPool::attach`
/// completes) to an armed follow callback, or buffers it until [`EventStream::arm_follow`].
fn file_follow_ready(shared: &Shared, ready: wire::FollowReady) {
    let lender = AcceptedLender {
        endpoint: ready.endpoint.filter(|ep| !ep.is_empty()),
        session: ready.session,
        owner: ready.owner,
    };
    let hook = {
        let mut requests = lock(&shared.requests);
        requests
            .pending
            .get_mut(&RequestId(ready.request))
            .and_then(|pending| {
                if let Some(hook) = pending.on_follow_ready.take() {
                    Some(hook)
                } else {
                    pending.follow_ready = Some(lender.clone());
                    None
                }
            })
    };
    if let Some(hook) = hook {
        hook(lender);
    }
}

/// Forwards a scheduler's interval statistics snapshot to `stats`.
fn forward_scheduler_stats(epoch: u64, stats: &StatsSink, report: wire::Stats) {
    match report.snapshot {
        Some(snapshot) => stats(Stats::Scheduler {
            epoch,
            scheduler: report.scheduler,
            stats: Box::new(SchedulerStats::from(snapshot)),
        }),
        None => tracing::warn!(
            scheduler = report.scheduler,
            "the engine sent statistics without a snapshot"
        ),
    }
}

/// Maps any scheduler [`service::AtomicPage`] descriptors carried beside a local engine's `State`
/// announcement; returns an empty vector on remote engines, peers without schedulers, or invalid
/// descriptors without disrupting the engine link.
pub(crate) fn open_live_pages(
    state: &wire::State,
    descriptors: &[std::os::fd::OwnedFd],
) -> Vec<Arc<service::AtomicPage>> {
    let Some(info) = &state.info else {
        return Vec::new();
    };
    let expected = info.schedulers as usize;
    if expected == 0 || descriptors.len() != expected {
        return Vec::new();
    }
    let mut pages = Vec::with_capacity(expected);
    for (index, fd) in descriptors.iter().enumerate() {
        match service::AtomicPage::open(fd, proto::report::live::SLOTS) {
            Ok(page) => pages.push(Arc::new(page)),
            Err(error) => {
                tracing::warn!(
                    scheduler = index,
                    %error,
                    "opening scheduler live atomic counter page failed; using periodic stats"
                );
                return Vec::new();
            }
        }
    }
    pages
}

/// Applies an engine lifecycle announcement, and what it serves when the announcement describes
/// it: the engine states its page seeds again whenever a generation's switch or rollback changes
/// the numerics its pages are keyed by, so the recorded seeds follow the generation it serves.
/// The engine states no cache segments after its start, so the ones it started with are kept.
///
/// # Errors
///
/// Fails on a state value the request interface does not define, and on a description that
/// leaves out what the interface requires.
fn apply_announced_state(shared: &Shared, state: wire::State) -> Result<(), String> {
    if let Some(info) = state.info.clone() {
        let mut stated = EngineInfo::try_from(info)
            .map_err(|error| format!("the engine stated what it serves wrongly: {error}"))?;
        let next_responses = stated.host_responses.clone();
        let mut recorded = lock(&shared.info);
        if stated.segments.is_empty() {
            stated.segments = std::mem::take(&mut recorded.segments);
        }
        *recorded = stated;
        drop(recorded);
        shared.host_responses.send_if_modified(|current| {
            let changed = current.as_deref() != next_responses.as_deref();
            if changed {
                *current = next_responses;
            }
            changed
        });
    }
    let announced = match wire::EngineState::try_from(state.state) {
        Ok(wire::EngineState::Starting) => EngineState::Starting,
        Ok(wire::EngineState::Parked) => EngineState::Parked,
        Ok(wire::EngineState::Serving) => EngineState::Serving,
        Ok(wire::EngineState::Draining) => EngineState::Draining,
        Ok(wire::EngineState::Stopped) => EngineState::Stopped,
        Ok(wire::EngineState::Failed) => {
            if let Some(fault) = state.fault {
                *lock(&shared.fault) = Some(fault);
            }
            tracing::error!(error = %state.error, "the engine failed");
            EngineState::Failed(state.error)
        }
        Ok(wire::EngineState::Unspecified) | Err(_) => {
            return Err(format!(
                "the engine announced the state {}, which the request interface does not define",
                state.state
            ));
        }
    };
    shared.state.send_if_modified(|current| {
        let changes = *current != announced;
        if changes {
            *current = announced;
        }
        changes
    });
    Ok(())
}

/// Completes the waiter for a command-response operation.
fn deliver_operated(shared: &Shared, operated: wire::Operated) {
    // When the reader takes a program's reply, which the updater's `program` phase then ends
    // with: the engine logs when it left (`replied`).
    if matches!(
        operated.reports,
        Some(wire::operated::Reports::ProgramApplied(_))
    ) {
        service::logging::phase("delivered", std::time::Instant::now());
    }
    if let Some(responder) = lock(&shared.responses).remove(&operated.id) {
        let _ = responder.send(if operated.error.is_empty() {
            Ok(operated.reports)
        } else {
            Err(operated.error)
        });
    }
}

/// Ends what the engine's request link carried once the link ended for the reason `ended`.
///
/// A link's end says only that the link went: an engine whose link closed, failed or broke the
/// request interface may still run and compute its requests. Two facts prove that it computes
/// nothing more: its own report that it stopped, stated before its link closed, and the end of
/// its process, which the daemon's supervision reports as it responds to the stop this asks for
/// through `processes` ([`ProcessSocket::stop`]). Only on one of them do the requests still in
/// flight migrate, as lost (`MigrationCause::Loss`); a stop that fails leaves the end unproven,
/// and each request ends with an error instead, answered once and computed nowhere else. A
/// client that let go of the link itself ([`EngineClient::detach`]) leaves the engine running
/// under the connection that supervises it, and its requests end with an error too.
///
/// The engine's state reads its end before the stop, so the hold sends the engine nothing more
/// and whoever watches it begins to replace it meanwhile; the requests stay in flight until
/// they are answered, so [`EngineClient::drained`] waits for their answer.
fn end_link(shared: &Shared, ended: &str, processes: &ProcessSocket, engine: u64) {
    let reported = *shared.state.borrow() == EngineState::Stopped;
    let detached = shared.detached.load(Ordering::Acquire);
    if !reported {
        let state = if detached {
            EngineState::Stopped
        } else {
            EngineState::Failed(ended.to_owned())
        };
        shared.state.send_if_modified(|current| {
            // An engine that stated its failure keeps the reason it stated.
            if matches!(current, EngineState::Failed(_)) {
                return false;
            }
            *current = state;
            true
        });
    }

    // The table closes under the lock every registration takes: a request registered before
    // this is answered below, and a later one is refused. A submission still awaiting its
    // acceptance has it answered at once, with none.
    {
        let mut requests = lock(&shared.requests);
        requests.closed = Some(ended.to_owned());
        for pending in requests.pending.values_mut() {
            if let Some(responder) = pending.accepted.take() {
                let _ = responder.send(None);
            }
        }
    }
    // The state reads the end already, so a command registering its responder after this
    // finds it there ([`EngineClient::ask`]).
    lock(&shared.responses).clear();

    let gone = if reported {
        Ok(())
    } else if detached {
        Err(
            "this daemon let go of the engine's link, and the engine runs on under the connection \
             that supervises it"
                .to_owned(),
        )
    } else {
        stop_process(processes, engine, ended)
    };

    let pending: Vec<Pending> = lock(&shared.requests)
        .pending
        .drain()
        .map(|(_, pending)| pending)
        .collect();
    shared.drained.notify_waiters();
    shared
        .completions
        .send_modify(|count| *count = count.wrapping_add(1));
    for request in pending {
        let event = match &gone {
            Ok(()) => Event::Migratable {
                cause: proto::request::MigrationCause::Loss,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: None,
            },
            Err(unproven) => Event::Error {
                message: format!(
                    "the request's engine faulted and its end is not proven, so the request does \
                     not migrate: {unproven}"
                ),
            },
        };
        let _ = request.events.try_send(vec![event]);
    }
    shared.ended.send_replace(Some(gone));
}

/// Stops engine process `engine`, whose request link ended for the reason `ended` without the
/// engine's report that it stopped, through the daemon's supervision at `processes`, and returns
/// once the supervision reported it gone.
///
/// # Errors
///
/// Fails, with why, when the stop does not report the process gone.
fn stop_process(processes: &ProcessSocket, engine: u64, ended: &str) -> Result<(), String> {
    tracing::warn!(
        engine,
        reason = ended,
        "the engine's request link ended without its report that it stopped; stopping its process"
    );
    match processes.stop(ENGINE_GROUP, engine) {
        Ok(()) => {
            tracing::info!(
                engine,
                "the daemon stopped the engine's process; its requests migrate"
            );
            Ok(())
        }
        Err(error) => {
            let error = format!("{error:#}");
            tracing::error!(
                engine,
                %error,
                "the engine's process was not stopped; its requests end without migrating"
            );
            Err(format!(
                "its request link ended ({ended}) and its process was not stopped: {error}"
            ))
        }
    }
}

/// Removes a finished request from `requests.pending`, recording any standing lend and waking
/// drained/completion observers.
fn finish_pending(
    shared: &Shared,
    requests: &mut Requests,
    id: RequestId,
    migrates: bool,
    consumed: bool,
) {
    if migrates && consumed {
        requests.left.insert(id);
    }
    requests.pending.remove(&id);
    shared
        .completions
        .send_modify(|count| *count = count.wrapping_add(1));
    if requests.pending.is_empty() {
        shared.drained.notify_waiters();
    }
}

/// Hands `events`, one unit of the request's events, to its request's stream
/// as one item; a terminal event ends the request.
///
/// The channel is bounded by [`EVENT_CHANNEL_CAPACITY`]. Compliant engines stay within
/// [`EVENT_WINDOW`] and always take the non-blocking `try_send` fast path; if a peer bursts past
/// the bound without waiting for `Consumed`, the lock is released and `engine-reader` applies
/// backpressure via `blocking_send` until the consumer drains or drops the stream.
fn file(shared: &Shared, id: RequestId, events: Vec<Event>) {
    let terminal = events.iter().any(Event::is_terminal);
    let migrates = events
        .last()
        .is_some_and(|event| matches!(event, Event::Migratable { lend: Some(_), .. }));
    let backpressure = {
        let mut requests = lock(&shared.requests);
        let Some(pending) = requests.pending.get_mut(&id) else {
            return;
        };
        // The engine accepts a request before any of its scheduler's events; an
        // event before the acceptance ended the request at submission.
        if let Some(responder) = pending.accepted.take() {
            let _ = responder.send(None);
        }
        // A request that leaves with a lend of its positions stays the engine's concern until its
        // continuation lands where it continues ([`Landing`]): that engine reads the lent
        // positions from this one. One that leaves without a lend needs nothing more of this
        // engine, and one whose consumer is gone has no continuation. The send and the record
        // happen under one lock with the stream's own release ([`Shared::landed`]).
        match pending.events.try_send(events) {
            Ok(()) => {
                if terminal {
                    finish_pending(shared, &mut requests, id, migrates, true);
                }
                return;
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                if terminal {
                    finish_pending(shared, &mut requests, id, migrates, false);
                }
                return;
            }
            Err(mpsc::error::TrySendError::Full(events)) => (pending.events.clone(), events),
        }
    };
    let (tx, events) = backpressure;
    let consumed = tx.blocking_send(events).is_ok();
    if terminal {
        let mut requests = lock(&shared.requests);
        if requests.pending.contains_key(&id) {
            finish_pending(shared, &mut requests, id, migrates, consumed);
        }
    }
}

/// The events of one request this daemon takes ahead of its `Consumed` reports, which it states
/// to every engine in its welcome (`wire::Welcome::event_window`): a request's events queue in its
/// stream unboundedly, so the window bounds what a slow consumer leaves queued while giving
/// speculative decoding enough credit headroom to never stall the scheduler on bursts.
pub(crate) const EVENT_WINDOW: u32 = 256;

/// The events a consumer takes between two `Consumed` reports while its request streams: half the
/// window, so the engine always holds at least half a window of credit for a consumer that keeps
/// up and never waits on a report. The end of a stream reports what was taken since the last
/// report ([`EventStream::report_consumed`]). The window and this cadence are the request
/// interface's flow control as this daemon runs it.
const REPORT_EVERY: u64 = EVENT_WINDOW as u64 / 2;

/// One request's events, as the engine sends them.
///
/// The engine sends a request's events in units: the events one scheduler
/// output produced for it, a decode step's tokens with their scores and a
/// terminal that follows them. The stream hands its
/// consumer one event at a time ([`Self::recv`]) and says which events came
/// with the last one it handed out ([`Self::same_step`]), so a consumer
/// formats each step as it came, never splitting it and never joining two.
///
/// The stream reports to the engine how many events its consumer took, which
/// lets the engine send more ([`EVENT_WINDOW`]). Dropping the stream before
/// its terminal event cancels the request.
pub struct EventStream {
    /// The identity this connection gave the request, which its events and
    /// commands carry here.
    id: RequestId,
    /// The engine's own identity of the request, which a takeover names and
    /// its private cache pages are kept under; `None` for a request the
    /// engine did not admit.
    engine: Option<RequestId>,
    events: mpsc::Receiver<Vec<Event>>,
    /// The events of the unit the last received event came with that the consumer has not taken
    /// yet.
    step: std::collections::VecDeque<Event>,
    /// The engine's connection.
    shared: Arc<Shared>,
    /// Events received, and the count last reported to the engine.
    consumed: u64,
    reported: u64,
    /// Whether the request may still be cancelled: neither ended nor
    /// cancelled.
    open: bool,
    /// Whether this stream observed `Event::Migratable { lend: Some(_), .. }` whose standing lend
    /// has not yet been handed off via [`Self::landing`] or detached for daemon takeover.
    /// Dropping or cancelling the stream while `lent && !handed` sends `Cancel` so the lender
    /// engine detaches the orphaned lend instead of pinning GPU KV pages forever under
    /// `lease == None`.
    lent: bool,
    /// Whether the stream handed the release of its request, should it have left with a lend, to
    /// a [`Landing`]; a stream that did not releases it as it drops.
    handed: bool,
}

/// The engine's interest in a request that left it with a lend, held by whatever carries the
/// request's continuation until the engine that serves it next sends its first event or the
/// request ends: dropping it tells the engine's client the request landed
/// ([`EngineClient::handed_back`]).
pub struct Landing {
    shared: Arc<Shared>,
    id: RequestId,
}

impl Drop for Landing {
    fn drop(&mut self) {
        self.shared.landed(self.id);
    }
}

impl EventStream {
    /// Moves the release of this stream's request, should it have left the engine with a lend,
    /// to the returned [`Landing`], which its continuation holds until it lands.
    pub fn landing(&mut self) -> Landing {
        self.handed = true;
        self.lent = false;
        Landing {
            shared: Arc::clone(&self.shared),
            id: self.id,
        }
    }

    /// Provenance of private cache pages when this request resumes elsewhere:
    /// the epoch and the engine's identity of the request; `None` for a
    /// request the engine did not admit, which computed no page.
    pub fn cache_resume(&self) -> Option<proto::request::CacheResume> {
        self.engine.map(|engine| proto::request::CacheResume {
            epoch: self.epoch(),
            request_id: engine.0,
            num_computed_tokens: 0,
        })
    }

    /// The epoch of the engine that feeds the stream.
    pub fn epoch(&self) -> u64 {
        self.shared.epoch
    }

    /// The identity this connection gave the request.
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The engine's own identity of the request, which the next image takes its
    /// stream over by; `None` for a request the engine did not admit.
    pub fn engine_id(&self) -> Option<RequestId> {
        self.engine
    }

    /// Whether `client`'s engine feeds the stream. Engines number their requests each on its own,
    /// so the request identity ([`Self::engine_id`]) names the request only on this engine: a
    /// daemon's exec hands the stream to its next image on the replica whose client this is.
    pub fn is_from(&self, client: &EngineClient) -> bool {
        Arc::ptr_eq(&self.shared, &client.shared)
    }

    /// Registers a fire-once callback invoked as soon as the prefill engine reports
    /// `FromEngine::FollowReady` (strictly after `BufferPool::attach`), or immediately if lender
    /// coordinates already arrived. Drops `shared.requests` before invoking `hook`.
    pub(crate) fn arm_follow(&self, hook: impl FnOnce(AcceptedLender) + Send + 'static) {
        let ready = {
            let mut requests = lock(&self.shared.requests);
            let Some(pending) = requests.pending.get_mut(&self.id) else {
                return;
            };
            if let Some(lender) = pending.follow_ready.take() {
                lender
            } else {
                pending.on_follow_ready = Some(Box::new(hook));
                return;
            }
        };
        hook(ready);
    }

    /// The events its consumer took in all, as the engine counts them.
    pub fn consumed(&self) -> u64 {
        self.consumed
    }

    /// Detaches the request's event stream without cancelling the request:
    /// the engine's next consumer takes it over from the position this one
    /// reached.
    pub fn detach(&mut self) {
        self.open = false;
        self.lent = false;
    }

    /// Receives the next event: the next of the unit the last one came with, else the first of
    /// the next unit; `None` once the request ended.
    pub async fn recv(&mut self) -> Option<Event> {
        std::future::poll_fn(|cx| self.poll_recv(cx)).await
    }

    /// The next event of the unit the last received event came with, without waiting; `None`
    /// once the unit was taken whole, whatever units arrived after it.
    pub fn same_step(&mut self) -> Option<Event> {
        let event = self.step.pop_front()?;
        self.observe(&event);
        Some(event)
    }

    /// Polls the next event, registering `cx`'s waker; the same stream
    /// [`Self::recv`] offers.
    ///
    /// A response driven from a poll loop reads its request's events one at a
    /// time this way: it must not hold a future across a pause.
    pub fn poll_recv(&mut self, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<Event>> {
        loop {
            if let Some(event) = self.same_step() {
                return std::task::Poll::Ready(Some(event));
            }
            match std::task::ready!(self.events.poll_recv(cx)) {
                Some(unit) => self.step = unit.into(),
                None => {
                    self.finish();
                    return std::task::Poll::Ready(None);
                }
            }
        }
    }

    /// Counts a received event, reports consumption to the engine, and
    /// finishes the stream on a terminal event.
    ///
    /// The terminal event is one the consumer took, and the engine counts it
    /// in the position a takeover replays from. Positions are reported
    /// whether or not the request is still open: the engine owns the
    /// request's retirement, and a position for a request it retired is a
    /// command it ignores.
    fn observe(&mut self, event: &Event) {
        self.consumed += 1;
        if matches!(event, Event::Migratable { lend: Some(_), .. }) {
            self.lent = true;
        }
        if event.is_terminal() {
            self.finish();
            return;
        }
        if self.consumed - self.reported >= REPORT_EVERY {
            self.report_consumed();
        }
    }

    /// Reports the position the consumer has reached, when it moved since the
    /// last report.
    ///
    /// The window's turnover is the ordinary reason to report; the end of the
    /// stream is the other one. A short request never turns the window over, and
    /// an engine that keeps a request until its consumer has taken every event —
    /// the forwarder whose join holds an epoch's shutdown, and a takeover's
    /// replay — would wait for a report that only a long request ever sends.
    fn report_consumed(&mut self) {
        if self.consumed > self.reported {
            self.shared.command(
                self.id,
                wire::command::Kind::Consumed(wire::Consumed {
                    events: self.consumed,
                }),
            );
            self.reported = self.consumed;
        }
    }

    /// Cancels the request.
    pub fn cancel(&mut self) {
        self.cancel_at_consumed_prefix(StreamCancelCause::DroppedStream);
    }

    /// Closes generation after the tokens received: `DroppedStream` cancels
    /// the request, `StopStringMatched` finishes it with `Stop`. Only the
    /// first cancellation of an open request sends a command.
    pub fn cancel_at_consumed_prefix(&mut self, cause: StreamCancelCause) {
        let was_open = std::mem::replace(&mut self.open, false);
        let abandon_lend = std::mem::replace(&mut self.lent, false) && !self.handed;
        if !was_open && !abandon_lend {
            return;
        }
        let command = match cause {
            StreamCancelCause::DroppedStream => wire::command::Kind::Cancel(wire::Cancel {}),
            StreamCancelCause::StopStringMatched => wire::command::Kind::Stop(wire::StopRequest {}),
        };
        self.shared.command(self.id, command);
    }

    /// Ends the stream's request on its side.
    fn finish(&mut self) {
        self.open = false;
        self.report_consumed();
    }
}

impl Drop for EventStream {
    /// Reports the position the consumer reached and cancels a request that has
    /// not ended.
    ///
    /// The report goes out on the way out even though the request is about to be
    /// cancelled: the engine's forwarder holds a request until its consumer has
    /// taken what it sent, and a dropped stream is exactly the case where the
    /// last position would otherwise never be stated.
    fn drop(&mut self) {
        self.report_consumed();
        self.cancel();
        if !self.handed {
            self.shared.landed(self.id);
        }
    }
}

#[cfg(test)]
mod tests;
