//! The peer channel: what a scheduler node's engine process exchanges with the other engine
//! processes of its epoch.
//!
//! An epoch whose worker group has ranks on several hosts runs one engine process per host. The
//! scheduler node's process holds the schedulers; every other process (a peer) holds only ranks.
//! A peer connects once to the scheduler node's peer listener, which its daemon reserved before
//! any process of the epoch started, and registers ([`PeerRegistration`]); the scheduler node
//! accepts every peer its launch counts before its ranks load ([`accept`]), so a peer that never
//! arrives fails the start by name once the epoch's join bound passes
//! (`worker_config.join_timeout`).
//!
//! **The start.** Once its session with its host's buffer pool is open, the scheduler node
//! relays it to every peer ([`Remote::session`]), which reads it on the registered connection
//! before any thread owns it ([`session`]); the peer's ranks open over it, and the peer responds
//! with what the scheduler node grants, places and schedules them by
//! ([`MainProcessResponse::Placed`]).
//!
//! **The jobs.** From then on each connection carries the jobs of the groups whose ranks the
//! peer holds, as [`Route`] hands them to every rank: [`MainProcessRequest::Submit`] with a batch
//! and the number the scheduler node gave it, `Map` with a completion of
//! the buffer pool for the ranks' device block tables, `Stamp` with requests to apply and stamp,
//! and a generation's `Switch`, `Commit` and `Rollback`, which reach every rank of the peer in
//! the order of every group's jobs. The peer hands each to its own ranks and responds with
//! [`MainProcessResponse::Result`] (the batch's output and the requests its ranks returned, each
//! stamped with the largest stamp among them) or with `Error`, under the number of the frame that
//! carried the request ([`ToPeer`], [`FromPeer`]). Every response to a group's job states the last
//! number the peer's ranks of the group have ended, which the scheduler node takes into the
//! group's [`Watermark`] before it completes the submission, so the group's `completed` is the
//! smallest over all of its ranks. A batch that failed on the peer after copies started with it
//! returns their starts, which the scheduler node's submission fails with as a local rank's
//! would ([`Error::Copies`]).
//!
//! **The data plane.** A `Data` frame runs one operation of the data plane on the peer's ranks
//! ([`DataOperation`]); the peer runs them one at a time in the order they arrived, on a thread
//! of its own, and responds to each with its value in the link's encoding
//! ([`MainProcessResponse::Operated`]).
//!
//! Each end's connection is owned by one link thread, which sends what other threads queued
//! (they fire the connection's wake, which is never lost), reads what arrived and settles it, and
//! otherwise sleeps on the connection; nothing else touches the socket. A connection's close is
//! the only death signal of the process at its other end: the link marks the process's
//! [`Liveness`] lost and calls the control thread's callback, which ends the process, and the
//! daemon, which owns every process's lifetime, replaces the epoch's failure domain and ends what
//! is left of it. The scheduler node's orderly end closes its links with a `Close` frame first,
//! which a peer reads as the end of the epoch: its control thread ends in order too.
//!
//! **The orderly end.** The scheduler node's process ending is what ends the epoch's processes
//! on every host: its daemon then releases what the epoch's engines asked for, and every other
//! node's daemon ends the peers. So after its `Close` the scheduler node waits for each peer to
//! close its connection ([`Remote::end_epoch`]), bounded by `worker_config.join_timeout`, and a
//! peer keeps its connection until the last step of its own orderly close ([`Upstream::close`]
//! keeps it, its drop closes it): a peer that ends in order has destroyed its communicators,
//! released its storage and reset its devices' contexts before the scheduler node's process can
//! end.

use std::collections::{BTreeMap, HashMap};
use std::os::fd::AsRawFd as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use service::{Connection, Listener};

use super::messages::{
    DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, MainProcessResponseError,
    OperatedReply, PeerAccepted, PeerReclaim, PeerRegistration, ToPeer,
};
use storage::runtime::{GroupId, Open, Opened};

use crate::process::control::host::CancelSignal;
use crate::worker::Watermark;
use crate::worker::capture::{ColdNotify, Key};
use crate::worker::completion::{
    ColdAck, ColdAckState, ColdInstallAck, Fault, Status, Submission, SubmissionId,
    SubmissionState, Waker,
};
use crate::worker::{Error, Result};
use service::lock;

/// Lifecycle state of an engine process's peer links, protected by one mutex so abrupt `lose()`
/// always overrides `peer_closing()` atomically and no duplicate atomic flags can drift.
#[derive(Default)]
enum LivenessState {
    #[default]
    Serving,
    /// The scheduler node closed this peer's link in order.
    ClosedByHead,
    /// A peer host closed its link in order after sending [`MainProcessResponse::Closing`].
    PeerOrderlyClose(String),
    /// A peer link was lost abruptly (overrides any prior orderly peer close).
    Lost(String),
}

/// Whether the processes at the far ends of an engine process's peer links still serve, and the
/// first reason one stopped.
///
/// A link that closes sets it and calls the control thread's callback, which tells the control
/// thread, and the control thread ends the process: a group missing a rank cannot run a batch,
/// and the daemon replaces the whole failure domain, not one process of it. A peer's link that
/// the scheduler node closed in order ([`MainProcessRequest::Close`]) is no loss: it records the
/// epoch's end and calls the same callback, and the peer's control thread ends in order.
pub struct Liveness {
    state: Mutex<LivenessState>,
    /// Shared epoch cancellation primitive triggered synchronously on `StopEpoch` / `SIGTERM` /
    /// `Shutdown` so simultaneous peer disconnects during orderly teardown are never classified as
    /// abrupt peer loss.
    cancel: Arc<CancelSignal>,
    /// Configured bound (`worker_config.join_timeout`) for waiting on peers to close their
    /// connections after `MainProcessRequest::Close`.
    close_timeout: Duration,
    /// Called once, on the link thread that lost or closed its link, after the reason is
    /// recorded: it only signals the control thread.
    callback: Waker,
}

impl Liveness {
    /// Liveness that calls `callback` when a link is first lost or closed.
    pub fn new(callback: Waker) -> Arc<Self> {
        Self::with_cancel(callback, Arc::new(CancelSignal::default()), Duration::ZERO)
    }

    /// Liveness sharing the epoch's [`CancelSignal`] and configured peer close timeout
    /// (`worker_config.join_timeout`).
    pub(crate) fn with_cancel(
        callback: Waker,
        cancel: Arc<CancelSignal>,
        close_timeout: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(LivenessState::Serving),
            cancel,
            close_timeout,
            callback,
        })
    }

    /// Shared epoch cancellation primitive for interrupting startup and rendezvous waits.
    pub(crate) fn cancel(&self) -> &Arc<CancelSignal> {
        &self.cancel
    }

    /// Configured bound for waiting on peers during orderly `PeerLinks::close_links`.
    pub(crate) fn close_timeout(&self) -> Duration {
        self.close_timeout
    }

    /// Marks that this epoch began orderly shutdown so simultaneous peer socket closes during
    /// multi-host epoch retirement are logged as orderly teardown rather than a peer loss error.
    pub(crate) fn begin_shutdown(&self) {
        self.cancel.trigger();
    }

    /// Whether this epoch has already entered orderly shutdown.
    pub(crate) fn is_shutting_down(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// The first reason a link was lost, once one was.
    pub(crate) fn lost(&self) -> Option<String> {
        match &*lock(&self.state) {
            LivenessState::PeerOrderlyClose(reason) | LivenessState::Lost(reason) => {
                Some(reason.clone())
            }
            LivenessState::Serving | LivenessState::ClosedByHead => None,
        }
    }

    /// Whether the scheduler node closed this peer's link in order: the epoch ends, and the peer
    /// with it.
    pub(crate) fn closed(&self) -> bool {
        matches!(&*lock(&self.state), LivenessState::ClosedByHead)
    }

    /// Whether the peer disconnection recorded on the scheduler node came strictly from an
    /// explicit [`MainProcessResponse::Closing`] orderly-close frame (never from an abrupt crash
    /// or `SIGKILL`).
    pub(crate) fn peer_closed_in_order(&self) -> bool {
        matches!(&*lock(&self.state), LivenessState::PeerOrderlyClose(_))
    }

    /// Records that the scheduler node closed this peer's link in order, and calls the control
    /// thread's callback the first time.
    pub(super) fn close(&self) {
        let notify = {
            let mut state = lock(&self.state);
            if matches!(*state, LivenessState::ClosedByHead) {
                false
            } else {
                tracing::info!("the scheduler node closed this peer's link: the epoch ends");
                *state = LivenessState::ClosedByHead;
                true
            }
        };
        if notify {
            (self.callback)();
        }
    }

    /// Records that a peer closed its link after sending [`MainProcessResponse::Closing`] during
    /// orderly shutdown (`Upstream::close`). Logs at `INFO` rather than `ERROR` on the reader
    /// thread and still notifies the control thread so an unexpected lone peer `SIGTERM` during
    /// active serving fails the epoch cleanly.
    pub(super) fn peer_closing(&self, reason: String) {
        if self.cancel.is_cancelled() {
            tracing::info!(
                %reason,
                "a peer link closed in order while this engine was already shutting down"
            );
            return;
        }
        let first = {
            let mut state = lock(&self.state);
            if matches!(*state, LivenessState::Serving) {
                tracing::info!(
                    %reason,
                    "a peer engine process closed its link in order"
                );
                *state = LivenessState::PeerOrderlyClose(reason);
                true
            } else {
                false
            }
        };
        if first {
            (self.callback)();
        }
    }

    /// Records that a link was lost for `reason`, keeping the first reason, and calls the
    /// control thread's callback the first time.
    ///
    /// The control thread ends the process on its next pass. A pass that does not come (a call of
    /// the control thread that waits on a device whose collective waits for the lost process's
    /// ranks) leaves the process to its daemon, which ends the failure domain it replaces.
    pub(super) fn lose(&self, reason: String) {
        if self.cancel.is_cancelled() {
            tracing::info!(
                %reason,
                "a peer link closed while this engine was already shutting down in order"
            );
            return;
        }
        // An abrupt peer loss always overrides any earlier orderly peer close so a real crash on
        // another peer host is never classified as orderly retirement.
        let notify = {
            let mut state = lock(&self.state);
            match &*state {
                LivenessState::Serving => {
                    tracing::error!(%reason, "a peer link of this engine process was lost");
                    *state = LivenessState::Lost(reason);
                    true
                }
                LivenessState::PeerOrderlyClose(_) => {
                    tracing::error!(%reason, "a peer link of this engine process was lost");
                    *state = LivenessState::Lost(reason);
                    false
                }
                LivenessState::ClosedByHead | LivenessState::Lost(_) => false,
            }
        };
        if notify {
            (self.callback)();
        }
    }
}

/// Sends `message` on `channel` and flushes it before `deadline` (or until `cancel` fires) so
/// handshake frames are never left stranded in the user-space outbox while the caller blocks
/// waiting on another socket.
fn deliver_until<M: service::Message>(
    channel: &mut Connection,
    message: &M,
    deadline: Instant,
    cancel: Option<&CancelSignal>,
    context: &str,
) -> Result<()> {
    channel
        .send(message)
        .map_err(|error| Error::transport_source(context, error))?;
    while !channel
        .try_flush()
        .map_err(|error| Error::transport_source(context, error))?
    {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::transport(format!(
                "{context}: cancelled while flushing handshake frame"
            )));
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Error::transport(format!(
                "{context}: timed out flushing handshake frame"
            )));
        }
        let mut sockets = vec![service::poll_fd(channel.as_raw_fd(), libc::POLLOUT)];
        if let Some(fd) = cancel.and_then(CancelSignal::wake_fd) {
            sockets.push(service::readable_fd(fd));
        }
        let _ = service::wait_ready(&mut sockets, Some(left));
    }
    Ok(())
}

/// Best-effort notification sent to already-accepted peers when the scheduler node's accept
/// handshake fails before every peer registered, so waiting peers unwind immediately with the
/// scheduler node's reason rather than waiting on an ambiguous EOF.
fn notify_aborted_accept(accepted: &mut [(u32, Connection)], reason: &str) {
    let frame = ToPeer {
        id: 0,
        request: MainProcessRequest::cancel_start(reason),
    };
    for (_, channel) in accepted.iter_mut() {
        let _ = channel.send(&frame);
        let _ = channel.try_flush();
        channel.shutdown();
    }
}

/// Accepts on `listener` the registrations of `expected` peers, each of the epoch whose scheduler
/// node runs under engine number `engine`, and returns each channel with the first rank its
/// process serves, in rank order. The registrations are read as they arrive, so a connection that
/// stays silent holds up none; one that closes or sends no registration is not a peer and is
/// dropped.
///
/// Observes the active [`EpochContext`](crate::process::control::host::EpochContext)'s
/// [`CancelSignal`] so shutdown or cancellation interrupts waiting immediately and sends
/// [`MainProcessRequest::CancelStart`] to any peers that already registered.
///
/// # Errors
///
/// When cancelled, when the peers have not all registered within `timeout`, when a registration
/// names another epoch or another build (the two ends would decode each other's frames into other
/// meanings), or when two peers register for one rank.
pub fn accept(
    listener: &Listener,
    expected: usize,
    engine: u64,
    timeout: Duration,
) -> Result<Vec<(u32, Connection)>> {
    let cancel = crate::process::control::host::current_cancel();
    let deadline = Instant::now() + timeout;
    let mut accepted: Vec<(u32, Connection)> = Vec::with_capacity(expected);
    let mut connecting: Vec<Connection> = Vec::new();

    let abort_with =
        |accepted: &mut [(u32, Connection)], error: Error| -> Result<Vec<(u32, Connection)>> {
            notify_aborted_accept(accepted, &error.to_string());
            Err(error)
        };

    while accepted.len() < expected {
        if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
            return abort_with(
                &mut accepted,
                Error::transport(
                    "epoch startup cancelled while awaiting peer engine registrations",
                ),
            );
        }

        while let Some(channel) = listener
            .try_accept()
            .map_err(|error| Error::transport_source("accepting a peer engine process", error))?
        {
            connecting.push(channel);
        }

        let mut index = 0;
        while index < connecting.len() {
            let registration = match connecting[index].try_recv::<PeerRegistration>() {
                Ok(Some(registration)) => registration,
                Ok(None) => {
                    index += 1;
                    continue;
                }
                Err(error) => {
                    tracing::warn!(%error, "a connection to the peer listener sent no registration");
                    connecting.swap_remove(index);
                    continue;
                }
            };
            let mut channel = connecting.swap_remove(index);

            if !registration.accepted_by(engine) {
                return abort_with(
                    &mut accepted,
                    Error::Invalid(format!(
                        "rank {} registered for engine {} of build {} with engine {engine} of \
                         build {}",
                        registration.rank,
                        registration.engine,
                        registration.version,
                        proto::ENGINE_BUILD
                    )),
                );
            }
            if accepted.iter().any(|(rank, _)| *rank == registration.rank) {
                return abort_with(
                    &mut accepted,
                    Error::Invalid(format!(
                        "two peer engine processes registered for rank {}",
                        registration.rank
                    )),
                );
            }

            let rank = registration.rank;
            if let Err(error) = deliver_until(
                &mut channel,
                &PeerAccepted { rank },
                deadline,
                cancel.as_deref(),
                "accepting a peer's registration",
            ) {
                return abort_with(&mut accepted, error);
            }
            tracing::info!(rank, "a peer engine process registered");
            accepted.push((rank, channel));
        }
        if accepted.len() == expected {
            break;
        }

        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            let registered = accepted.len();
            return abort_with(
                &mut accepted,
                Error::transport(format!(
                    "{registered} of the epoch's {expected} peer engine processes registered within {} s",
                    timeout.as_secs()
                )),
            );
        }

        // The listener becomes readable when a peer connects, a connection when its registration
        // arrives, and `cancel` when this epoch shuts down.
        let mut sockets: Vec<libc::pollfd> = std::iter::once(listener.as_raw_fd())
            .chain(connecting.iter().map(|channel| channel.as_raw_fd()))
            .chain(cancel.as_deref().and_then(CancelSignal::wake_fd))
            .map(service::readable_fd)
            .collect();
        let _ = service::wait_ready(&mut sockets, Some(left));
    }

    accepted.sort_by_key(|(rank, _)| *rank);
    Ok(accepted)
}

/// Connects once to the scheduler node's peer listener at `address`, which its daemon reserved
/// before the epoch's processes started, and registers this process as the one whose ranks start
/// at `rank`, in the epoch whose scheduler node runs under engine `engine`.
///
/// Observes the active [`EpochContext`](crate::process::control::host::EpochContext)'s
/// [`CancelSignal`] so shutdown or cancellation interrupts waiting immediately.
///
/// # Errors
///
/// When cancelled, when the connection is refused, or when the scheduler node does not accept the
/// registration within `timeout`.
pub fn register(address: &str, rank: u32, engine: u64, timeout: Duration) -> Result<Connection> {
    let cancel = crate::process::control::host::current_cancel();
    if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
        return Err(Error::transport(
            "epoch startup cancelled before registering with the scheduler node",
        ));
    }
    let deadline = Instant::now() + timeout;
    let endpoint: service::Endpoint = address.parse().map_err(|error| {
        Error::transport_source(
            format!("the scheduler node's peer listener {address}"),
            std::io::Error::from(error),
        )
    })?;
    let mut channel = Connection::connect(&endpoint).map_err(|error| {
        Error::transport_source(
            format!("connecting to the scheduler node's peer listener at {address}"),
            error,
        )
    })?;

    deliver_until(
        &mut channel,
        &PeerRegistration {
            rank,
            engine,
            version: proto::ENGINE_BUILD.to_owned(),
        },
        deadline,
        cancel.as_deref(),
        "sending this process's registration",
    )?;

    let accepted = loop {
        if cancel.as_deref().is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::transport(
                "epoch startup cancelled while awaiting registration acceptance",
            ));
        }
        match channel.try_recv::<PeerAccepted>() {
            Ok(Some(accepted)) => break accepted,
            Ok(None) => {}
            Err(error) => {
                return Err(Error::transport_source(
                    "awaiting the registration's response",
                    error,
                ));
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::transport(format!(
                "the scheduler node at {address} did not accept this process's registration \
                 within {} s",
                timeout.as_secs()
            )));
        }
        let mut sockets: Vec<libc::pollfd> = channel.poll_fds().to_vec();
        if let Some(fd) = cancel.as_deref().and_then(CancelSignal::wake_fd) {
            sockets.push(service::readable_fd(fd));
        }
        let _ = service::wait_ready(&mut sockets, Some(remaining));
    };
    if accepted.rank != rank {
        return Err(Error::Invalid(format!(
            "the scheduler node accepted rank {} for this process's rank {rank}",
            accepted.rank
        )));
    }
    Ok(channel)
}

/// Reads the session the scheduler node relays to this peer ([`Remote::session`]) on `channel`,
/// its registered connection, before any thread owns it: the number of the frame, which the response
/// ([`MainProcessResponse::Placed`]) states, the layout the session was opened with, and the buffer
/// pool's response.
///
/// Simultaneously watches the connection (for [`MainProcessRequest::Session`],
/// [`MainProcessRequest::CancelStart`], [`MainProcessRequest::Close`], or disconnect) and the
/// cancellation signal (`cancel` or the active epoch's [`CancelSignal`]), so a leader startup
/// failure, TCP disconnect, or local `StopEpoch` wakes the peer immediately.
///
/// # Errors
///
/// When cancelled, when the scheduler node cancels or closes startup, when the connection fails or
/// disconnects, or when its first frame is not the session.
pub(crate) fn session(
    channel: &mut Connection,
    cancel: Option<&CancelSignal>,
) -> Result<(u64, Open, Opened)> {
    let context_cancel = cancel
        .is_none()
        .then(crate::process::control::host::current_cancel)
        .flatten();
    let cancel = cancel.or(context_cancel.as_deref());

    let frame = loop {
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(Error::transport(
                "epoch startup cancelled while waiting for the scheduler node's session",
            ));
        }
        match channel.try_recv::<ToPeer>() {
            Ok(Some(frame)) => break frame,
            Ok(None) => {}
            Err(error) => {
                return Err(Error::transport_source(
                    "the scheduler node disconnected before relaying the session",
                    error,
                ));
            }
        }
        let mut sockets: Vec<libc::pollfd> = channel.poll_fds().to_vec();
        if let Some(fd) = cancel.and_then(CancelSignal::wake_fd) {
            sockets.push(service::readable_fd(fd));
        }
        service::wait_ready(&mut sockets, None).map_err(|error| {
            Error::transport_source("waiting for the scheduler node's session", error)
        })?;
    };
    match frame.request {
        MainProcessRequest::Session { open, opened } => Ok((frame.id, *open, *opened)),
        MainProcessRequest::CancelStart { reason } => Err(Error::transport(format!(
            "the scheduler node cancelled epoch startup: {reason}"
        ))),
        MainProcessRequest::Close => Err(Error::transport(
            "the scheduler node closed the epoch before relaying the session",
        )),
        other => Err(Error::transport(format!(
            "the scheduler node's first request after the registration is no session: {other:?}"
        ))),
    }
}

/// What a peer responds to a request that is no job of a group (the relayed session, a data plane's
/// operation): its response, or why there is none.
pub(crate) type PendingResponse =
    Receiver<std::result::Result<MainProcessResponse, MainProcessResponseError>>;

/// Callback fired once when a peer finishes or fails Phase-1 preparation for a coordinated batch
/// (or when the link closes before Phase-1 completes).
pub(super) type PrepareCallback = Box<dyn FnOnce(bool, Option<String>) + Send>;

/// One in-flight group job or generation lifecycle submission paired with its optional watermark
/// reporter and optional cross-host Phase-1 prepare callback.
struct PendingSubmission {
    state: Arc<SubmissionState>,
    reporting: Option<(Arc<Watermark>, usize)>,
    on_prepared: Option<PrepareCallback>,
}

/// All in-flight submissions and non-group requests awaiting a response on one peer link, paired
/// with the terminal close reason once the link stops accepting work. Keeping both maps and the
/// terminal state under one mutex closes the TOCTOU window where an entry could be inserted after
/// `fail_open` drained the maps or after `end_epoch` queued `Close`.
#[derive(Default)]
struct InFlight {
    /// Group jobs and generation lifecycle calls awaiting completion, keyed by frame id.
    pending: HashMap<u64, PendingSubmission>,
    /// Non-group requests (session relay, data-plane operations) awaiting a response, by frame id.
    asked: HashMap<u64, Sender<std::result::Result<MainProcessResponse, MainProcessResponseError>>>,
    /// Phase-1 staged cold-graph acknowledgements awaiting explicit per-peer confirmation.
    cold_acks: HashMap<u64, Arc<ColdAckState>>,
    /// Set once `end_epoch` queues `Close` or the link fails and drains open entries.
    closed: Option<String>,
}

/// Delivery state for unsolicited reclaim notifications arriving from a peer host: buffers
/// early signals until the control thread attaches its handler in `EpochLoop::started`.
enum ReclaimSink {
    Pending(Vec<PeerReclaim>),
    Attached(Arc<dyn Fn(PeerReclaim) + Send + Sync>),
}

/// Delivers `signal` to an attached reclaim callback outside the sink lock, or buffers it while
/// startup has not attached a callback yet.
fn deliver_reclaim(reclaim: &Mutex<ReclaimSink>, signal: PeerReclaim) {
    let callback = {
        let mut sink = lock(reclaim);
        match &mut *sink {
            ReclaimSink::Pending(buffered) => {
                buffered.push(signal);
                return;
            }
            ReclaimSink::Attached(callback) => Arc::clone(callback),
        }
    };
    callback(signal);
}

/// A peer's ask for room on its GPUs from the epoch's KV cache
/// ([`MainProcessResponse::RoomWanted`]), which the scheduler node answers exactly once: with
/// [`RoomAsk::answer`], or with a refusal when the ask is dropped unanswered (its handler or
/// the epoch that would make the room ended), so the asking peer never waits on an ask nobody
/// holds.
pub(crate) struct RoomAsk {
    /// The bytes each GPU of the peer (by UUID) must add beside what it holds.
    pub(crate) needed: BTreeMap<[u8; 16], u64>,
    /// Where the answer goes, until it went.
    reply: Option<(u64, Sender<ToPeer>, service::Wake)>,
}

impl RoomAsk {
    /// Answers the ask: the room was made (`Ok`), or why it could not be, with the exact bytes a
    /// device still lacks ([`MainProcessRequest::RoomAnswered`]). A link that ended takes no
    /// answer; the asking peer's wait ended with it.
    pub(crate) fn answer(mut self, made: std::result::Result<(), String>) {
        self.reply_with(made);
    }

    fn reply_with(&mut self, made: std::result::Result<(), String>) {
        let Some((token, outbox, wake)) = self.reply.take() else {
            return;
        };
        let request = MainProcessRequest::room_answered(token, made);
        if outbox.send(ToPeer { id: 0, request }).is_ok() {
            wake.wake();
        }
    }
}

impl Drop for RoomAsk {
    fn drop(&mut self) {
        self.reply_with(Err(
            "the scheduler node ended before it made the room".to_owned()
        ));
    }
}

/// The scheduler node's handler of one peer link's [`RoomAsk`]s, or the asks that arrived before
/// the epoch attached it.
enum RoomAskSink {
    Pending(Vec<RoomAsk>),
    Attached(Arc<dyn Fn(RoomAsk) + Send + Sync>),
}

/// Hands `ask` to the attached handler outside the sink lock, or keeps it until the epoch
/// attaches one ([`Remote::on_room_ask`]).
fn deliver_room_ask(room_asks: &Mutex<RoomAskSink>, ask: RoomAsk) {
    let handler = {
        let mut sink = lock(room_asks);
        match &mut *sink {
            RoomAskSink::Pending(pending) => {
                pending.push(ask);
                return;
            }
            RoomAskSink::Attached(handler) => Arc::clone(handler),
        }
    };
    handler(ask);
}

/// Per-group delivery state for unsolicited [`MainProcessResponse::ColdAdmitted`] notifications
/// arriving from a peer host: buffers early signals per `GroupId` until `Route::new` attaches
/// that group's coordinator handler, and drops late signals once `clear_cold_admitted` closes a
/// group so retired groups never accumulate unbounded pending entries.
#[derive(Default)]
struct ColdDispatch {
    handlers: BTreeMap<GroupId, ColdNotify>,
    pending: BTreeMap<GroupId, Vec<(u64, Key)>>,
    closed: std::collections::BTreeSet<GroupId>,
}

/// What a sanitizer on a peer host asks of the scheduler node over the peer link about a
/// sanitizer slot of its own ([`MainProcessResponse::SanitizerSlotWanted`],
/// [`MainProcessResponse::SanitizerSlotDecided`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PeerSlotAsk {
    /// Enqueue slot `token` across `groups` of the route and answer its Phase 1.
    Wanted { groups: Vec<GroupId>, token: u64 },
    /// Release (`proceed`) or abort the slot the peer asked for.
    Decided {
        token: u64,
        proceed: bool,
        reason: Option<String>,
    },
}

/// The scheduler node's handler of one peer link's [`PeerSlotAsk`]s.
type SlotAskHandler = Arc<dyn Fn(PeerSlotAsk) + Send + Sync>;

/// Shared synchronization sinks owned by a [`Remote`] link thread.
struct LinkSinks<'a> {
    in_flight: &'a Mutex<InFlight>,
    reclaim: &'a Mutex<ReclaimSink>,
    cold: &'a Mutex<ColdDispatch>,
    slot_asks: &'a Mutex<Option<SlotAskHandler>>,
    /// The handler of the peer's room asks, and the link's way back to the peer for answers.
    room_asks: (
        &'a Mutex<RoomAskSink>,
        &'a Sender<ToPeer>,
        &'a service::Wake,
    ),
}

/// Hands `ask` to the route's handler outside the sink lock. A link whose route attached none
/// (it serves nothing yet, or no longer) drops the ask: the asking sanitizer's wait ends with
/// its cancellation or with the link.
fn deliver_slot_ask(rank: u32, slot_asks: &Mutex<Option<SlotAskHandler>>, ask: PeerSlotAsk) {
    let handler = lock(slot_asks).clone();
    match handler {
        Some(handler) => handler(ask),
        None => tracing::warn!(
            rank,
            ?ask,
            "a peer asked for a sanitizer slot on a link whose route serves none"
        ),
    }
}

/// Delivers `(generation, key)` to `group`'s attached cold-admission callback outside the lock,
/// buffers it while `Route::new` has not attached `group`'s callback yet, or drops it once
/// `group` has been detached/closed.
fn deliver_cold(cold: &Mutex<ColdDispatch>, group: GroupId, generation: u64, key: Key) {
    let delivery = {
        let mut dispatch = lock(cold);
        if let Some(handler) = dispatch.handlers.get(&group) {
            Some((Arc::clone(handler), key))
        } else if dispatch.closed.contains(&group) {
            None
        } else {
            dispatch
                .pending
                .entry(group)
                .or_default()
                .push((generation, key));
            None
        }
    };
    if let Some((callback, key)) = delivery {
        callback(generation, key);
    }
}

/// Outcome of Phase 1 of two-phase orderly close ([`Remote::begin_close`]) for one peer link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerCloseAck {
    /// The peer acknowledged Phase 1 (`CloseAck` or prior orderly `Closing`), confirming it
    /// stopped accepting new batches and entered Phase 2 worker teardown.
    Prepared,
    /// The peer link died abruptly or failed to acknowledge Phase 1 within the close bound;
    /// local shutdown must abort communicators before joining worker threads.
    Lost,
}

/// Shared one-shot Phase-1 close acknowledgement state between `remote_link` and
/// [`Remote::wait_close_ack`].
#[derive(Default)]
struct CloseAckState {
    result: Mutex<Option<PeerCloseAck>>,
    ready: Condvar,
}

impl CloseAckState {
    fn set(&self, ack: PeerCloseAck) {
        let mut guard = lock(&self.result);
        if guard.is_none() {
            *guard = Some(ack);
            self.ready.notify_all();
        }
    }

    fn wait(&self) -> PeerCloseAck {
        let mut guard = lock(&self.result);
        loop {
            if let Some(ack) = *guard {
                return ack;
            }
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// The scheduler node's link to one peer engine process: where a group's jobs for the peer's
/// ranks go, and how what they return comes back.
pub struct Remote {
    /// The first rank the peer's process serves, which its registration stated.
    rank: u32,
    outbox: Sender<ToPeer>,
    wake: service::Wake,
    in_flight: Arc<Mutex<InFlight>>,
    reclaim: Arc<Mutex<ReclaimSink>>,
    cold: Arc<Mutex<ColdDispatch>>,
    /// The route's handler of the peer's sanitizer slot asks ([`Self::on_slot_ask`]).
    slot_asks: Arc<Mutex<Option<SlotAskHandler>>>,
    /// The epoch's handler of the peer's room asks ([`Self::on_room_ask`]).
    room_asks: Arc<Mutex<RoomAskSink>>,
    /// The number of the next frame.
    next: AtomicU64,
    liveness: Arc<Liveness>,
    closing: Arc<AtomicBool>,
    /// Until when the link waits, once it sent the `Close`, for the peer to close the
    /// connection ([`Remote::end_epoch`]); set before the `Close` is queued.
    ending: Arc<Mutex<Instant>>,
    /// Phase-1 acknowledgement settled when the peer replies [`MainProcessResponse::CloseAck`]
    /// (or [`MainProcessResponse::Closing`]), or [`PeerCloseAck::Lost`] if the link dies or
    /// times out first.
    close_ack: Arc<CloseAckState>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Remote {
    /// Starts the link thread over `channel`, the registered connection of the peer whose ranks
    /// start at `rank`; a close of the connection marks `liveness` lost.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    pub fn spawn(rank: u32, channel: Connection, liveness: Arc<Liveness>) -> Result<Arc<Self>> {
        let (outbox, queued) = crossbeam_channel::unbounded();
        let in_flight: Arc<Mutex<InFlight>> = Arc::default();
        let reclaim = Arc::new(Mutex::new(ReclaimSink::Pending(Vec::new())));
        let cold: Arc<Mutex<ColdDispatch>> = Arc::default();
        let closing = Arc::new(AtomicBool::new(false));
        let ending = Arc::new(Mutex::new(Instant::now()));
        let close_ack = Arc::new(CloseAckState::default());
        let wake = channel.wake();

        let slot_asks: Arc<Mutex<Option<SlotAskHandler>>> = Arc::default();
        let room_asks = Arc::new(Mutex::new(RoomAskSink::Pending(Vec::new())));

        let thread = {
            let in_flight = Arc::clone(&in_flight);
            let reclaim = Arc::clone(&reclaim);
            let cold = Arc::clone(&cold);
            let slot_asks = Arc::clone(&slot_asks);
            let room_asks = Arc::clone(&room_asks);
            let answers = (outbox.clone(), wake.clone());
            let liveness = Arc::clone(&liveness);
            let closing = Arc::clone(&closing);
            let ending = Arc::clone(&ending);
            let close_ack = Arc::clone(&close_ack);

            std::thread::Builder::new()
                .name(format!("peer-{rank}"))
                .spawn(move || {
                    let sinks = LinkSinks {
                        in_flight: &in_flight,
                        reclaim: &reclaim,
                        cold: &cold,
                        slot_asks: &slot_asks,
                        room_asks: (&room_asks, &answers.0, &answers.1),
                    };
                    remote_link(
                        rank,
                        channel,
                        &queued,
                        sinks,
                        &liveness,
                        (&closing, &ending, &close_ack),
                    );
                })
                .map_err(|error| Error::transport_source("starting a peer link", error))?
        };

        Ok(Arc::new(Self {
            rank,
            outbox,
            wake,
            in_flight,
            reclaim,
            cold,
            slot_asks,
            room_asks,
            next: AtomicU64::new(1),
            liveness,
            closing,
            ending,
            close_ack,
            thread: Mutex::new(Some(thread)),
        }))
    }

    /// Attaches the scheduler node's cold-capture admission handler for `group` on this peer link,
    /// immediately delivering outside the lock any `ColdAdmitted` frames for `group` that arrived
    /// before attachment without disturbing other groups sharing this link.
    pub(super) fn on_cold_admitted(&self, group: GroupId, callback: ColdNotify) {
        let buffered = {
            let mut dispatch = lock(&self.cold);
            dispatch.closed.remove(&group);
            dispatch.handlers.insert(group, Arc::clone(&callback));
            dispatch.pending.remove(&group).unwrap_or_default()
        };
        for (generation, key) in buffered {
            callback(generation, key);
        }
    }

    /// Detaches any cold-capture admission handler and clears buffered events for `group` when the
    /// owning [`super::route::Route`] drops, marking `group` closed so late arrivals are dropped.
    pub(super) fn clear_cold_admitted(&self, group: GroupId) {
        let mut dispatch = lock(&self.cold);
        dispatch.handlers.remove(&group);
        dispatch.pending.remove(&group);
        dispatch.closed.insert(group);
    }

    /// Attaches the route's handler of the sanitizer slot asks of this peer
    /// ([`PeerSlotAsk`]): the route enqueues the slot a sanitizer on the peer's host asked for,
    /// and releases or aborts it as that sanitizer decides.
    pub(super) fn on_slot_ask(&self, handler: impl Fn(PeerSlotAsk) + Send + Sync + 'static) {
        *lock(&self.slot_asks) = Some(Arc::new(handler));
    }

    /// Detaches the handler of this peer's sanitizer slot asks when the owning route drops.
    pub(super) fn clear_slot_ask(&self) {
        *lock(&self.slot_asks) = None;
    }

    /// Attaches the epoch's handler of this peer's asks for room on its GPUs
    /// ([`MainProcessResponse::RoomWanted`]), which answers each exactly once
    /// ([`RoomAsk::answer`]), and hands it at once the asks that arrived before.
    pub(crate) fn on_room_ask(&self, handler: impl Fn(RoomAsk) + Send + Sync + 'static) {
        let handler: Arc<dyn Fn(RoomAsk) + Send + Sync> = Arc::new(handler);
        let pending = {
            let mut sink = lock(&self.room_asks);
            match std::mem::replace(&mut *sink, RoomAskSink::Attached(Arc::clone(&handler))) {
                RoomAskSink::Pending(pending) => pending,
                RoomAskSink::Attached(_) => Vec::new(),
            }
        };
        for ask in pending {
            handler(ask);
        }
    }

    /// Attaches the scheduler node's reclaim handler for unsolicited `Event::Reclaim` and
    /// `Event::LiftReclaim` signals relayed from this peer's local Storage Server, immediately
    /// delivering any signals that arrived while the engine was starting.
    pub(crate) fn on_reclaim(&self, callback: impl Fn(PeerReclaim) + Send + Sync + 'static) {
        let callback: Arc<dyn Fn(PeerReclaim) + Send + Sync> = Arc::new(callback);
        let buffered = {
            let mut sink = lock(&self.reclaim);
            match std::mem::replace(&mut *sink, ReclaimSink::Attached(Arc::clone(&callback))) {
                ReclaimSink::Pending(buffered) => buffered,
                ReclaimSink::Attached(_) => Vec::new(),
            }
        };
        for signal in buffered {
            callback(signal);
        }
    }

    /// The first rank the peer's process serves.
    pub(crate) fn rank(&self) -> u32 {
        self.rank
    }

    /// Relays the session `open` opened and `opened` responded to the peer, whose ranks open
    /// over it ([`MainProcessRequest::Session`]). Its response arrives once the peer's ranks are
    /// open, bound, spawned and warm: [`MainProcessResponse::Placed`], or the peer's failure.
    ///
    /// # Errors
    ///
    /// Once the link is lost.
    pub(crate) fn session(&self, open: &Open, opened: &Opened) -> Result<PendingResponse> {
        self.ask(MainProcessRequest::session(open, opened))
    }

    /// Runs `operation` of the data plane on the peer's ranks
    /// ([`MainProcessRequest::Data`]). Its response is [`MainProcessResponse::Operated`] with the
    /// operation's value, or the peer's failure; see [`operated`].
    ///
    /// # Errors
    ///
    /// Once the link is lost.
    pub(crate) fn operate(&self, operation: DataOperation) -> Result<PendingResponse> {
        self.ask(MainProcessRequest::data(operation))
    }

    /// Sends a non-blocking one-way notification frame (such as
    /// [`MainProcessRequest::CancelPrepare`]) to this peer without waiting for a response; silently
    /// no-ops if the link is already closed or lost.
    pub(crate) fn notify(&self, request: MainProcessRequest) {
        if self.liveness.lost().is_some() {
            return;
        }
        let sent = {
            let in_flight = lock(&self.in_flight);
            if in_flight.closed.is_some() {
                false
            } else {
                self.outbox.send(ToPeer { id: 0, request }).is_ok()
            }
        };
        if sent {
            self.wake.wake();
        }
    }

    /// Aborts multi-host epoch startup on this peer: sends [`MainProcessRequest::CancelStart`]
    /// carrying `reason`, flushes it onto the wire, closes the link immediately without waiting
    /// for a peer close acknowledgement, and joins the link thread.
    pub(crate) fn abort_start(&self, reason: impl Into<String>) {
        let reason = reason.into();
        if !self.closing.swap(true, Ordering::AcqRel) {
            *lock(&self.ending) = Instant::now();
            {
                let mut in_flight = lock(&self.in_flight);
                in_flight.closed.get_or_insert_with(|| reason.clone());
                let _ = self.outbox.send(ToPeer {
                    id: 0,
                    request: MainProcessRequest::cancel_start(reason),
                });
            }
            self.wake.wake();
        }
        if let Some(thread) = lock(&self.thread).take()
            && thread.join().is_err()
        {
            tracing::warn!(rank = self.rank, "a peer link's thread panicked");
        }
        *lock(&self.reclaim) = ReclaimSink::Pending(Vec::new());
        {
            let mut dispatch = lock(&self.cold);
            dispatch.handlers.clear();
            dispatch.pending.clear();
        }
    }

    /// Sends `request`, which is no job of a group, and returns where its response arrives.
    fn ask(&self, request: MainProcessRequest) -> Result<PendingResponse> {
        self.live()?;

        let (response, responded) = crossbeam_channel::bounded(1);
        {
            let mut in_flight = lock(&self.in_flight);
            if let Some(reason) = &in_flight.closed {
                return Err(Error::transport(format!(
                    "the peer link of rank {} is closed: {reason}",
                    self.rank
                )));
            }
            let id = self.next.fetch_add(1, Ordering::Relaxed);
            if self.outbox.send(ToPeer { id, request }).is_err() {
                return Err(Error::State("the peer link's thread has ended"));
            }
            in_flight.asked.insert(id, response);
        }
        self.wake.wake();
        Ok(responded)
    }

    /// Refuses once the link is lost.
    fn live(&self) -> Result<()> {
        match self.liveness.lost() {
            Some(reason) => Err(Error::transport(format!(
                "the peer link of rank {} is lost: {reason}",
                self.rank
            ))),
            None => Ok(()),
        }
    }

    /// Sends Phase-1 [`MainProcessRequest::StageCold`] to this peer and returns an event-driven
    /// [`ColdAck`] settled once the peer explicitly confirms [`ColdInstallAck::Installed`] or
    /// [`ColdInstallAck::Dropped`] (or cancelled when the link closes).
    pub(super) fn stage_cold(&self, group: GroupId, generation: u64, key: Key) -> Result<ColdAck> {
        self.live()?;

        let ack = {
            let mut in_flight = lock(&self.in_flight);
            if let Some(reason) = &in_flight.closed {
                return Err(Error::transport(format!(
                    "the peer link of rank {} is closed: {reason}",
                    self.rank
                )));
            }
            let id = self.next.fetch_add(1, Ordering::Relaxed);
            let (ack, state) = ColdAck::pending();
            let request = MainProcessRequest::StageCold {
                group,
                generation,
                key,
            };
            if self.outbox.send(ToPeer { id, request }).is_err() {
                return Err(Error::State("the peer link's thread has ended"));
            }
            in_flight.cold_acks.insert(id, state);
            ack
        };
        self.wake.wake();
        Ok(ack)
    }

    /// Sends `request`, a job of the peer's ranks; the submission completes with what they
    /// return. For a job of a group, `reporting` is the group's watermark and the rank the peer
    /// reports there as, which take the peer's ended sequence before the submission completes;
    /// a generation's switch, commit or rollback addresses no group and states none.
    ///
    /// # Errors
    ///
    /// Once the link is lost: the group cannot run its jobs without the peer's ranks.
    pub(super) fn send(
        &self,
        request: MainProcessRequest,
        reporting: Option<(&Arc<Watermark>, usize)>,
    ) -> Result<Submission> {
        self.send_coordinated(request, reporting, None)
    }

    /// Sends `request` like [`Self::send`], attaching an optional Phase-1 prepare callback fired
    /// once when the peer reports [`MainProcessResponse::BatchPrepared`], fails before preparing,
    /// or disconnects.
    pub(super) fn send_coordinated(
        &self,
        request: MainProcessRequest,
        reporting: Option<(&Arc<Watermark>, usize)>,
        on_prepared: Option<PrepareCallback>,
    ) -> Result<Submission> {
        self.live()?;

        let reporting = reporting.map(|(watermark, rank)| (Arc::clone(watermark), rank));
        let submission = {
            let mut in_flight = lock(&self.in_flight);
            if let Some(reason) = &in_flight.closed {
                return Err(Error::transport(format!(
                    "the peer link of rank {} is closed: {reason}",
                    self.rank
                )));
            }
            let id = self.next.fetch_add(1, Ordering::Relaxed);
            let (submission, state) = Submission::pending(SubmissionId(id));
            if self.outbox.send(ToPeer { id, request }).is_err() {
                return Err(Error::State("the peer link's thread has ended"));
            }
            in_flight.pending.insert(
                id,
                PendingSubmission {
                    state,
                    reporting,
                    on_prepared,
                },
            );
            submission
        };
        self.wake.wake();
        Ok(submission)
    }

    /// Enqueues a lock-free Phase-2 [`MainProcessRequest::ReleaseBatch`] directive (`id == 0`) to
    /// release or abort a coordinated batch on the peer without acquiring `in_flight`.
    pub(super) fn release_batch(
        &self,
        group: GroupId,
        sequence: u64,
        proceed: bool,
        reason: Option<String>,
    ) {
        if self.closing.load(Ordering::Acquire) {
            return;
        }
        let frame = ToPeer {
            id: 0,
            request: MainProcessRequest::release_batch(group, sequence, proceed, reason),
        };
        if self.outbox.send(frame).is_ok() {
            self.wake.wake();
        }
    }

    /// Enqueues a lock-free Phase-2 [`MainProcessRequest::ReleaseSanitizerSlot`] directive
    /// (`id == 0`) to release or abort a coordinated sanitizer slot on the peer without acquiring
    /// `in_flight`.
    pub(super) fn release_sanitizer_slot(&self, token: u64, proceed: bool, reason: Option<String>) {
        if self.closing.load(Ordering::Acquire) {
            return;
        }
        let frame = ToPeer {
            id: 0,
            request: MainProcessRequest::release_sanitizer_slot(token, proceed, reason),
        };
        if self.outbox.send(frame).is_ok() {
            self.wake.wake();
        }
    }

    /// Ends the epoch on the peer (Phase 1): sends `MainProcessRequest::Close`, which tells the
    /// peer to stop accepting new batches, reply [`MainProcessResponse::CloseAck`], and begin
    /// Phase 2 worker teardown, while keeping the link waiting up to `bound` for the peer to close
    /// the connection at the end of its own orderly close. Returns at once;
    /// [`Remote::wait_close_ack`] waits for the Phase-1 acknowledgement and [`Remote::close`]
    /// waits for the peer's final Phase-2 connection close. A second call changes nothing.
    pub fn end_epoch(&self, bound: Duration) {
        if self.closing.swap(true, Ordering::AcqRel) {
            return;
        }
        *lock(&self.ending) = Instant::now() + bound;

        // Mark closed and enqueue `Close` under the same `in_flight` lock as `send`/`ask` so no
        // caller can enqueue a request after `Close` and hang after `fail_open` drains the maps.
        {
            let mut in_flight = lock(&self.in_flight);
            in_flight.closed.get_or_insert_with(|| {
                "the epoch's scheduler node closed its peer links".to_owned()
            });
            let id = self.next.fetch_add(1, Ordering::Relaxed);
            if self
                .outbox
                .send(ToPeer {
                    id,
                    request: MainProcessRequest::close(),
                })
                .is_err()
            {
                // The link thread already exited before we queued `Close`; ensure waiters see a
                // terminal outcome if it did not already settle `close_ack`.
                self.close_ack.set(PeerCloseAck::Lost);
            }
        }
        self.wake.wake();
    }

    /// Waits for this peer's Phase-1 close acknowledgement ([`MainProcessResponse::CloseAck`] or
    /// prior orderly [`MainProcessResponse::Closing`]), bounded by the timeout passed to
    /// [`Self::end_epoch`].
    pub(crate) fn wait_close_ack(&self) -> PeerCloseAck {
        self.close_ack.wait()
    }

    /// Closes the link: ends the epoch on the peer ([`Remote::end_epoch`]) unless that was done,
    /// without waiting for the peer then, and returns once the link's thread ended, which is
    /// when the peer closed the connection or the bound of [`Remote::end_epoch`] passed.
    pub fn close(&self) {
        self.end_epoch(Duration::ZERO);

        if let Some(thread) = lock(&self.thread).take()
            && thread.join().is_err()
        {
            tracing::warn!(rank = self.rank, "a peer link's thread panicked");
        }
        // Drop any attached reclaim and cold-admission callbacks once the link thread has exited
        // so captures held by callbacks are released deterministically on close.
        *lock(&self.reclaim) = ReclaimSink::Pending(Vec::new());
        {
            let mut dispatch = lock(&self.cold);
            dispatch.handlers.clear();
            dispatch.pending.clear();
        }
    }
}

impl Drop for Remote {
    fn drop(&mut self) {
        self.close();
    }
}

/// Decodes one settled peer response to a data plane operation into its typed [`OperatedReply`],
/// preserving typed `fatal` ([`Error::Fatal`]), `quota` ([`Error::Quota`]) and `peer_borrowed`
/// ([`Error::PeerBorrowed`]) discriminants.
pub(crate) fn decode_operated(
    rank: u32,
    responded: std::result::Result<MainProcessResponse, MainProcessResponseError>,
) -> Result<OperatedReply> {
    match responded {
        Ok(MainProcessResponse::Operated { reply }) => Ok(reply),
        Ok(other) => Err(Error::transport(format!(
            "rank {rank}'s engine process responded to an operation with {:?}",
            other.kind()
        ))),
        Err(error) if error.fatal => Err(Error::Fatal(format!(
            "rank {rank}'s engine process suffered a fatal operation fault: {error}"
        ))),
        Err(error) if error.quota => Err(Error::Quota(format!(
            "rank {rank}'s engine process hit GPU quota: {error}"
        ))),
        Err(error) if error.peer_borrowed => Err(Error::PeerBorrowed(format!(
            "rank {rank}'s engine process keeps segments its peer subregion maps: {error}"
        ))),
        Err(error) => Err(Error::transport(format!(
            "rank {rank}'s engine process failed the operation: {error}"
        ))),
    }
}

/// The typed value a peer's data plane operation returned, once its response arrived.
///
/// # Errors
///
/// The peer's failure of the operation, a response of another kind, or a link lost before the
/// response.
pub(crate) fn operated(rank: u32, response: &PendingResponse) -> Result<OperatedReply> {
    let responded = response
        .recv()
        .map_err(|_| Error::State("the peer link ended before it responded"))?;
    decode_operated(rank, responded)
}

/// The scheduler node's side of the connection to the peer whose ranks start at `rank`: sends
/// what the scheduler queued, settles each response by the number of its frame, and on a close
/// fails every submission and request the peer left open.
fn remote_link(
    rank: u32,
    mut channel: Connection,
    queued: &Receiver<ToPeer>,
    sinks: LinkSinks<'_>,
    liveness: &Liveness,
    (closing, ending, close_ack): (&AtomicBool, &Mutex<Instant>, &CloseAckState),
) {
    let mut peer_closing = false;
    let failure = loop {
        let mut failed = None;

        while let Ok(frame) = queued.try_recv() {
            let cancel_start = matches!(frame.request, MainProcessRequest::CancelStart { .. });
            let close = matches!(frame.request, MainProcessRequest::Close);
            if !peer_closing && let Err(error) = channel.send(&frame) {
                failed = Some(format!("sending to rank {rank}'s engine process: {error}"));
                break;
            }
            if cancel_start {
                if !peer_closing {
                    let _ = channel.flush();
                }
                fail_open(
                    sinks.in_flight,
                    "the epoch's scheduler node cancelled startup",
                );
                close_ack.set(PeerCloseAck::Lost);
                channel.shutdown();
                return;
            }
            if close {
                // An orderly close: the frame goes out (unless the peer already sent `Closing`),
                // Phase 1 completes as soon as the peer replies `CloseAck` (or `Closing`), and
                // the connection stays until the peer closes it at the end of its own close or
                // the bound passes.
                if !peer_closing {
                    let _ = channel.flush();
                }
                fail_open(
                    sinks.in_flight,
                    "the epoch's scheduler node closed its peer links",
                );
                let deadline = *lock(ending);
                if !await_peer_close(&mut channel, deadline, close_ack) {
                    tracing::warn!(
                        rank,
                        "the peer did not end its close within its bound: the scheduler node \
                         ends without it"
                    );
                }
                channel.shutdown();
                return;
            }
        }
        if let Some(failed) = failed {
            break failed;
        }

        loop {
            match channel.try_recv::<FromPeer>() {
                Ok(Some(FromPeer {
                    response: MainProcessResponse::Closing,
                    ..
                })) => {
                    if !peer_closing {
                        peer_closing = true;
                        let reason =
                            format!("rank {rank}'s engine process closed its link in order");
                        fail_open(sinks.in_flight, &reason);
                        close_ack.set(PeerCloseAck::Prepared);
                        if !closing.load(Ordering::Acquire) {
                            liveness.peer_closing(reason);
                        }
                    }
                }
                Ok(Some(frame)) => settle(rank, &sinks, frame),
                Ok(None) => break,
                Err(error) => {
                    failed = Some(format!("rank {rank}'s engine process: {error}"));
                    break;
                }
            }
        }
        if let Some(failed) = failed {
            break failed;
        }

        // Whatever is queued fires the connection's wake, so the link sleeps until a frame
        // arrives, a queued frame is written or another thread queues one.
        if let Err(error) = channel.wait(Duration::MAX) {
            break format!("rank {rank}'s engine process: {error}");
        }
    };

    if !peer_closing {
        fail_open(sinks.in_flight, &failure);
        close_ack.set(PeerCloseAck::Lost);

        // A close this side asked for is not a loss of the peer.
        if !closing.load(Ordering::Acquire) {
            liveness.lose(failure);
        }
    }
}

/// Waits up to `deadline` for the peer to finish its orderly close after `MainProcessRequest::Close`.
///
/// Immediately settles `close_ack` with [`PeerCloseAck::Prepared`] upon receiving the peer's
/// Phase-1 [`MainProcessResponse::CloseAck`] (or [`MainProcessResponse::Closing`]) while continuing
/// to hold the channel until the peer drops its connection at the end of Phase 2 (or `deadline`
/// expires, settling [`PeerCloseAck::Lost`] if Phase 1 never acknowledged).
fn await_peer_close(
    channel: &mut Connection,
    deadline: Instant,
    close_ack: &CloseAckState,
) -> bool {
    loop {
        loop {
            match channel.try_recv::<FromPeer>() {
                Ok(Some(FromPeer {
                    response: MainProcessResponse::CloseAck | MainProcessResponse::Closing,
                    ..
                })) => {
                    close_ack.set(PeerCloseAck::Prepared);
                }
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(_) => {
                    close_ack.set(PeerCloseAck::Lost);
                    return true;
                }
            }
        }

        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            close_ack.set(PeerCloseAck::Lost);
            return false;
        }
        if channel.wait(left).is_err() {
            close_ack.set(PeerCloseAck::Lost);
            return true;
        }
    }
}

/// Settles the submission or the request the frame `id` responds with `response`, or forwards an
/// unsolicited peer notification (`Reclaim`, `LiftReclaim`, `ColdAdmitted`) to its sink.
fn settle(rank: u32, sinks: &LinkSinks<'_>, FromPeer { id, response }: FromPeer) {
    match response {
        MainProcessResponse::Reclaim { gpu, bytes } => {
            deliver_reclaim(sinks.reclaim, PeerReclaim::Reclaim { gpu, bytes });
            return;
        }
        MainProcessResponse::LiftReclaim { gpu } => {
            deliver_reclaim(sinks.reclaim, PeerReclaim::LiftReclaim { gpu });
            return;
        }
        MainProcessResponse::DescribeRelease { gpu, need } => {
            deliver_reclaim(sinks.reclaim, PeerReclaim::DescribeRelease { gpu, need });
            return;
        }
        MainProcessResponse::Release {
            gpu,
            command,
            objects,
        } => {
            deliver_reclaim(
                sinks.reclaim,
                PeerReclaim::Release {
                    gpu,
                    command,
                    objects,
                },
            );
            return;
        }
        MainProcessResponse::Hand {
            gpu,
            command,
            request,
        } => {
            deliver_reclaim(
                sinks.reclaim,
                PeerReclaim::Hand {
                    gpu,
                    command,
                    request,
                },
            );
            return;
        }
        MainProcessResponse::ColdAdmitted {
            group,
            generation,
            key,
        } => {
            deliver_cold(sinks.cold, group, generation, key);
            return;
        }
        MainProcessResponse::SanitizerSlotWanted { groups, token } => {
            deliver_slot_ask(rank, sinks.slot_asks, PeerSlotAsk::Wanted { groups, token });
            return;
        }
        MainProcessResponse::RoomWanted { token, needed } => {
            let (room_asks, outbox, wake) = sinks.room_asks;
            let ask = RoomAsk {
                needed,
                reply: Some((token, outbox.clone(), wake.clone())),
            };
            deliver_room_ask(room_asks, ask);
            return;
        }
        MainProcessResponse::SanitizerSlotDecided {
            token,
            proceed,
            reason,
        } => {
            let ask = PeerSlotAsk::Decided {
                token,
                proceed,
                reason,
            };
            deliver_slot_ask(rank, sinks.slot_asks, ask);
            return;
        }
        MainProcessResponse::BatchPrepared { ok, reason } => {
            let callback = lock(sinks.in_flight)
                .pending
                .get_mut(&id)
                .and_then(|entry| entry.on_prepared.take());
            if let Some(callback) = callback {
                callback(ok, reason);
            }
            return;
        }
        MainProcessResponse::ColdInstalled { ack } => {
            let pending = lock(sinks.in_flight).cold_acks.remove(&id);
            match pending {
                Some(state) => state.finish(ack),
                None => tracing::warn!(
                    rank,
                    id,
                    ?ack,
                    "a peer replied ColdInstalled to a frame this link did not send"
                ),
            }
            return;
        }
        _ => {}
    }

    // A Phase-1 `StageCold` request that failed or cancelled on the peer settles explicitly as
    // `ColdInstallAck::Dropped` so the coordinator never activates on any rank.
    if let Some(state) = lock(sinks.in_flight).cold_acks.remove(&id) {
        state.finish(ColdInstallAck::Dropped);
        return;
    }

    // A response to a request that is no job of a group, or its refusal, settles that request.
    let question = lock(sinks.in_flight).asked.remove(&id);
    if let Some(question) = question {
        let _ = question.send(match response {
            MainProcessResponse::Error { error, .. } => Err(error),
            response => Ok(response),
        });
        return;
    }

    let (status, ended) = match response {
        MainProcessResponse::Result {
            result,
            requests,
            ended,
        } => match super::messages::decode_requests(&requests) {
            Ok(requests) => (Status::Success((result, requests)), Some(ended)),
            Err(error) => (
                Status::Failed(fault(Error::transport(format!(
                    "rank {rank}'s engine process returned a request that is not one: {error}"
                )))),
                None,
            ),
        },
        MainProcessResponse::Cancelled { ended } => (Status::Cancelled, Some(ended)),
        MainProcessResponse::Error {
            error,
            requests,
            ended,
        } => {
            let origin_rank = error.rank.unwrap_or(rank);
            let failure = if error.aborted_before_execute {
                Error::PrepareAborted {
                    reason: error.message,
                }
                .at_rank(origin_rank)
            } else {
                // Fail closed when a peer reports an unclassified error (code == None) on a job.
                let code = error
                    .code
                    .unwrap_or(crate::batch::ErrorCode::FatalWorkerFailure);
                let fatal = error.fatal || error.code.is_none() || code.fatal();
                Error::Peer {
                    rank: origin_rank,
                    quota: error.quota,
                    code,
                    fatal,
                    message: error.message,
                }
            };
            // The copies that started with a failed batch end with it, on every rank: the
            // scheduler gives each up with the `Finish` the peer's ranks returned.
            let failure = match super::messages::decode_requests(&requests) {
                Ok(finished) if finished.is_empty() => failure,
                Ok(finished) => Error::Copies {
                    error: Box::new(failure),
                    finished,
                },
                Err(error) => Error::transport(format!(
                    "rank {rank}'s engine process returned a request that is not one: {error}"
                )),
            };
            (Status::Failed(fault(failure)), Some(ended))
        }
        other => {
            tracing::warn!(rank, id, kind = ?other.kind(), "a peer sent what nothing asked for");
            return;
        }
    };

    let entry = lock(sinks.in_flight).pending.remove(&id);
    match entry {
        Some(PendingSubmission {
            state,
            reporting,
            on_prepared,
        }) => {
            if let Some(callback) = on_prepared {
                let reason = match &status {
                    Status::Failed(fault) => Some(fault.to_string()),
                    _ => Some(format!(
                        "rank {rank}'s engine process settled batch without prepare handshake"
                    )),
                };
                callback(false, reason);
            }
            // The group's word covers what the peer's ranks ended before anyone reads the job's
            // status.
            if let (Some((watermark, reporting)), Some(ended)) = (reporting, ended) {
                watermark.reported(reporting, ended);
            }
            state.finish(status);
        }
        None => tracing::warn!(
            rank,
            id,
            "a peer completed a submission this link did not send"
        ),
    }
}

/// Marks the link closed and fails every submission and request the peer left open with `reason`.
/// Waiter callbacks run outside `in_flight` so user wakers cannot deadlock on `Remote`.
fn fail_open(in_flight: &Mutex<InFlight>, reason: &str) {
    let (pending, asked, cold_acks) = {
        let mut guard = lock(in_flight);
        guard.closed.get_or_insert_with(|| reason.to_owned());
        (
            guard.pending.drain().collect::<Vec<_>>(),
            guard.asked.drain().collect::<Vec<_>>(),
            guard.cold_acks.drain().collect::<Vec<_>>(),
        )
    };
    for (
        _,
        PendingSubmission {
            state, on_prepared, ..
        },
    ) in pending
    {
        if let Some(callback) = on_prepared {
            callback(false, Some(reason.to_owned()));
        }
        state.finish(Status::Failed(fault(Error::transport(reason.to_owned()))));
    }
    for (_, question) in asked {
        let _ = question.send(Err(MainProcessResponseError::non_fatal(reason)));
    }
    for (_, ack) in cold_acks {
        ack.cancel();
    }
}

/// `error`, as a failed submission carries it.
fn fault(error: Error) -> Arc<Fault> {
    Arc::new(error)
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use service::Connection;

    use super::{Liveness, Remote};
    use crate::executor::messages::{FromPeer, MainProcessResponse};
    use crate::process::control::host::CancelSignal;

    #[test]
    fn begin_shutdown_suppresses_peer_loss_during_orderly_retirement() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_cb = Arc::clone(&wakes);
        let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
        let liveness = Liveness::with_cancel(
            Arc::new(move || {
                wakes_cb.fetch_add(1, Ordering::AcqRel);
            }),
            Arc::clone(&cancel),
            Duration::from_secs(10),
        );

        // Triggering the epoch cancel signal synchronously (as `StopEpoch` does before queuing
        // `Input::Terminate`) suppresses both abrupt and orderly peer disconnects.
        cancel.trigger();
        assert!(liveness.is_shutting_down());
        assert_eq!(liveness.close_timeout(), Duration::from_secs(10));
        liveness.lose("rank 4's engine process: the peer closed the connection".to_owned());
        liveness.peer_closing("rank 4's engine process closed its link in order".to_owned());
        assert_eq!(liveness.lost(), None);
        assert!(!liveness.peer_closed_in_order());
        assert_eq!(wakes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn active_peer_loss_still_records_reason_and_wakes_once() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_cb = Arc::clone(&wakes);
        let liveness = Liveness::new(Arc::new(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
        }));

        liveness.lose("peer dropped".to_owned());
        liveness.lose("second drop".to_owned());
        assert_eq!(liveness.lost().as_deref(), Some("peer dropped"));
        assert!(!liveness.peer_closed_in_order());
        assert_eq!(wakes.load(Ordering::Acquire), 1);
    }

    #[test]
    fn abrupt_loss_overrides_prior_orderly_peer_close() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_cb = Arc::clone(&wakes);
        let liveness = Liveness::new(Arc::new(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
        }));

        liveness.peer_closing("rank 4 closed in order".to_owned());
        assert!(liveness.peer_closed_in_order());
        assert_eq!(wakes.load(Ordering::Acquire), 1);

        // A real crash on another peer host must never remain masked as orderly.
        liveness.lose("rank 8 crashed abruptly".to_owned());
        assert!(!liveness.peer_closed_in_order());
        assert_eq!(liveness.lost().as_deref(), Some("rank 8 crashed abruptly"));
    }

    #[test]
    fn remote_distinguishes_orderly_closing_frame_from_abrupt_eof() {
        // 1. Orderly peer shutdown (`MainProcessResponse::Closing` followed by socket close):
        //    marks `peer_closed_in_order()` and still wakes the scheduler node.
        let (a, b) = UnixStream::pair().expect("unix stream pair");
        let head = Connection::new(a).expect("head connection");
        let mut peer = Connection::new(b).expect("peer connection");
        let wakes = Arc::new(AtomicUsize::new(0));
        let (woke_tx, woke_rx) = std::sync::mpsc::sync_channel(4);
        let wakes_cb = Arc::clone(&wakes);
        let liveness = Liveness::new(Arc::new(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
            let _ = woke_tx.send(());
        }));
        let remote = Remote::spawn(4, head, Arc::clone(&liveness)).expect("spawn remote");

        peer.send(&FromPeer {
            id: 0,
            response: MainProcessResponse::Closing,
        })
        .expect("send Closing");
        peer.flush().expect("flush Closing");
        peer.shutdown();

        woke_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("timed out waiting for orderly peer link close");
        assert!(liveness.lost().is_some());
        assert!(liveness.peer_closed_in_order());
        assert_eq!(wakes.load(Ordering::Acquire), 1);
        remote.close();

        // 2. Abrupt peer disconnect (e.g. `SIGKILL` — no `Closing` frame):
        //    `peer_closed_in_order()` stays false and `lost()` records the abrupt drop.
        let (a, b) = UnixStream::pair().expect("unix stream pair");
        let head = Connection::new(a).expect("head connection");
        let peer = Connection::new(b).expect("peer connection");
        let wakes = Arc::new(AtomicUsize::new(0));
        let (woke_tx, woke_rx) = std::sync::mpsc::sync_channel(4);
        let wakes_cb = Arc::clone(&wakes);
        let liveness = Liveness::new(Arc::new(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
            let _ = woke_tx.send(());
        }));
        let remote = Remote::spawn(4, head, Arc::clone(&liveness)).expect("spawn remote");

        peer.shutdown();
        drop(peer);

        woke_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("timed out waiting for abrupt peer link EOF");
        assert!(liveness.lost().is_some());
        assert!(!liveness.peer_closed_in_order());
        assert_eq!(wakes.load(Ordering::Acquire), 1);
        remote.close();
    }

    #[test]
    fn send_and_ask_reject_after_end_epoch_instead_of_orphaning_waiters() {
        let (a, b) = UnixStream::pair().expect("unix stream pair");
        let head = Connection::new(a).expect("head connection");
        let _peer = Connection::new(b).expect("peer connection");
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(4, head, liveness).expect("spawn remote");

        // Pre-close submission must fail promptly once `end_epoch` fires.
        let in_flight = remote
            .send(
                crate::executor::messages::MainProcessRequest::Commit { generation: 1 },
                None,
            )
            .expect("send before end_epoch");
        remote.end_epoch(Duration::from_millis(50));

        // Any call arriving after `end_epoch` must fail synchronously rather than inserting into
        // `in_flight` after `fail_open` drained it.
        assert!(
            remote
                .send(
                    crate::executor::messages::MainProcessRequest::Commit { generation: 2 },
                    None,
                )
                .is_err(),
            "send after end_epoch must fail immediately"
        );
        assert!(
            remote
                .operate(crate::executor::messages::DataOperation::SegmentTables {
                    groups: Vec::new(),
                    region: 0,
                })
                .is_err(),
            "operate after end_epoch must fail immediately"
        );

        assert!(matches!(
            in_flight.wait(),
            crate::worker::completion::Status::Failed(_)
        ));
        remote.close();
    }

    #[test]
    fn remote_cold_admitted_routes_per_group_and_buffers_before_attach() {
        let (a, b) = UnixStream::pair().expect("unix stream pair");
        let head = Connection::new(a).expect("head connection");
        let mut peer = Connection::new(b).expect("peer connection");
        let liveness = Liveness::new(Arc::new(|| {}));
        let remote = Remote::spawn(4, head, liveness).expect("spawn remote");

        let g1 = storage::runtime::GroupId(1);
        let g2 = storage::runtime::GroupId(2);
        let k1 = (0_usize, crate::runner::buckets::Bucket::decode(4, true));
        let k2 = (0_usize, crate::runner::buckets::Bucket::decode(8, true));

        // Send an unsolicited `ColdAdmitted` for `g1` BEFORE any handler is attached; it must be
        // buffered and delivered when `on_cold_admitted(g1, ...)` attaches.
        peer.send(&FromPeer {
            id: 0,
            response: MainProcessResponse::ColdAdmitted {
                group: g1,
                generation: 1,
                key: k1.clone(),
            },
        })
        .expect("send buffered ColdAdmitted");
        peer.flush().expect("flush");

        let (tx1, rx1) = crossbeam_channel::unbounded();
        let (tx2, rx2) = crossbeam_channel::unbounded();
        remote.on_cold_admitted(
            g1,
            Arc::new(move |generation, key| {
                let _ = tx1.send((generation, key));
            }),
        );
        // Attaching `g2` must NOT overwrite `g1`'s handler on the shared peer link.
        remote.on_cold_admitted(
            g2,
            Arc::new(move |generation, key| {
                let _ = tx2.send((generation, key));
            }),
        );

        assert_eq!(
            rx1.recv_timeout(Duration::from_secs(5))
                .expect("buffered g1 ColdAdmitted"),
            (1, k1.clone())
        );
        assert!(rx2.try_recv().is_err());

        // Live frames route strictly to their matching group without cross-talk.
        peer.send(&FromPeer {
            id: 0,
            response: MainProcessResponse::ColdAdmitted {
                group: g2,
                generation: 2,
                key: k2.clone(),
            },
        })
        .expect("send g2 ColdAdmitted");
        peer.send(&FromPeer {
            id: 0,
            response: MainProcessResponse::ColdAdmitted {
                group: g1,
                generation: 3,
                key: k2.clone(),
            },
        })
        .expect("send g1 ColdAdmitted");
        peer.flush().expect("flush live frames");

        assert_eq!(
            rx2.recv_timeout(Duration::from_secs(5))
                .expect("live g2 ColdAdmitted"),
            (2, k2.clone())
        );
        assert_eq!(
            rx1.recv_timeout(Duration::from_secs(5))
                .expect("live g1 ColdAdmitted"),
            (3, k2.clone())
        );

        // Detaching `g1` leaves `g2` intact.
        remote.clear_cold_admitted(g1);
        peer.send(&FromPeer {
            id: 0,
            response: MainProcessResponse::ColdAdmitted {
                group: g2,
                generation: 4,
                key: k1.clone(),
            },
        })
        .expect("send post-clear g2 ColdAdmitted");
        peer.flush().expect("flush");
        assert_eq!(
            rx2.recv_timeout(Duration::from_secs(5))
                .expect("g2 still receives after g1 cleared"),
            (4, k1)
        );
        assert!(rx1.try_recv().is_err());

        remote.close();
    }
}
