//! A peer engine process's server side of the peer channel: dispatches incoming jobs from the
//! scheduler node onto this process's [`Route`] and executes data-plane operations in order.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};
use service::{Connection, lock};
use storage::runtime::{GroupId, Request};

use super::messages::{
    self, DataOperation, EncodedMapping, FromPeer, MainProcessRequest, MainProcessResponse,
    MainProcessResponseError, OperatedReply, PeerReclaim, ToPeer,
};
use super::peers::Liveness;
use super::route::Route;
use crate::batch::BatchOutput;
use crate::worker::capture::Key;
use crate::worker::completion::{ColdInstallAck, ColdInstallAction, Fault, Status, Submission};
use crate::worker::{Error, Result};

/// What a peer runs a data plane's operation with: its typed [`OperatedReply`], or a structured
/// [`MainProcessResponseError`] (preserving `fatal` across the wire). It runs on the peer's
/// operations thread, one operation at a time, except an operation that waits for the Storage
/// Server's answer to an exact demand ([`DataOperation::runs_apart`]), which runs on a thread of
/// its own (with its own [`platform::Background`] capability) so the operations behind it are not
/// held for that answer. [`Upstream`] frames the reply directly into
/// [`MainProcessResponse::Operated`] or [`MainProcessResponse::Error`].
///
/// The operations thread holds a capability of background work and lends it to each operation:
/// an operation maps, releases and waits for devices between the peer's steps.
pub(crate) type Operate = Arc<
    dyn Fn(
            &platform::Background,
            DataOperation,
        ) -> std::result::Result<OperatedReply, MainProcessResponseError>
        + Send
        + Sync,
>;

/// Out-of-band rendezvous hooks invoked directly on [`Upstream`]'s link thread so generation
/// prepare cancellations and link disconnects wake blocked peer waiters immediately without
/// queuing behind `peer-operations`.
#[derive(Clone, Default)]
pub(crate) struct PeerCancelHooks {
    /// Invoked immediately on [`MainProcessRequest::CancelPrepare`].
    pub(crate) on_cancel_prepare: Option<Arc<dyn Fn(u64, String) + Send + Sync>>,
    /// Invoked immediately when the upstream link closes or breaks for any reason.
    pub(crate) on_disconnect: Option<Arc<dyn Fn(String) + Send + Sync>>,
}

impl PeerCancelHooks {
    fn cancel_prepare(&self, generation: u64, reason: String) {
        if let Some(hook) = &self.on_cancel_prepare {
            hook(generation, reason);
        }
    }

    fn disconnect(&self, reason: String) {
        if let Some(hook) = &self.on_disconnect {
            hook(reason);
        }
    }
}

/// A data plane's operation, with the number of the request that carried it.
type Operation = (u64, DataOperation);

/// One job of this process's ranks the responder waits for, in the order it was passed: the
/// number of the frame that carried it, the group whose ended sequence its response states (none
/// for a generation's switch, commit or rollback), and its submission.
type Awaited = (u64, Option<GroupId>, Submission);

/// How a sanitizer colocated with a peer's ranks asks the scheduler node of their epoch for a
/// sanitizer slot on the route that drives them.
///
/// Only the scheduler node orders a job among every rank of a serving group, so a slot between
/// two of the group's batches is enqueued there. A sanitizer whose session spans the scheduler
/// node's host has that host enqueue it; a sanitizer the scheduler node takes no part in (another
/// engine's, on the peer's host alone) asks over this link instead:
/// [`MainProcessResponse::SanitizerSlotWanted`] up, [`MainProcessRequest::SanitizerSlotPrepared`]
/// down once Phase 1 ended on every host, [`MainProcessResponse::SanitizerSlotDecided`] up.
pub(crate) struct SlotAsks {
    responses: Sender<FromPeer>,
    wake: service::Wake,
    state: Mutex<SlotAsksState>,
}

#[derive(Default)]
struct SlotAsksState {
    /// The Phase-1 answers awaited, by token.
    awaited: HashMap<u64, Sender<std::result::Result<(), String>>>,
    /// Why the link takes no further ask, once it ended.
    closed: Option<String>,
}

impl SlotAsks {
    fn new(responses: Sender<FromPeer>, wake: service::Wake) -> Arc<Self> {
        Arc::new(Self {
            responses,
            wake,
            state: Mutex::default(),
        })
    }

    /// Asks the scheduler node to enqueue sanitizer slot `token` across `groups` of its route.
    ///
    /// # Errors
    ///
    /// Why the link takes no ask, once it ended.
    pub(crate) fn want(
        self: &Arc<Self>,
        groups: Vec<GroupId>,
        token: u64,
    ) -> std::result::Result<AskedSlot, String> {
        let (answer, phase1) = crossbeam_channel::bounded(1);
        {
            let mut state = lock(&self.state);
            if let Some(reason) = &state.closed {
                return Err(reason.clone());
            }
            state.awaited.insert(token, answer);
        }
        let asked = AskedSlot {
            asks: Arc::clone(self),
            token,
            phase1,
            decided: false,
        };
        self.send(MainProcessResponse::SanitizerSlotWanted { groups, token });
        Ok(asked)
    }

    /// Delivers the scheduler node's Phase-1 answer for `token` to whoever asked for it.
    fn answered(&self, token: u64, outcome: std::result::Result<(), String>) {
        let answer = lock(&self.state).awaited.remove(&token);
        if let Some(answer) = answer {
            let _ = answer.send(outcome);
        }
    }

    /// Ends every awaited answer with `reason` and refuses further asks: the link ended.
    fn close(&self, reason: &str) {
        let awaited = {
            let mut state = lock(&self.state);
            state.closed.get_or_insert_with(|| reason.to_owned());
            std::mem::take(&mut state.awaited)
        };
        for answer in awaited.into_values() {
            let _ = answer.send(Err(reason.to_owned()));
        }
    }

    fn send(&self, response: MainProcessResponse) {
        if self.responses.send(FromPeer { id: 0, response }).is_ok() {
            self.wake.wake();
        }
    }
}

/// How this peer asks the scheduler node of its epoch for room on its GPUs: bytes its storage
/// maps when it is not told beforehand, which the deployment's quota or the device holds only
/// once the epoch's KV cache gives back its tail (the private storage of the member this host
/// holds of the scheduler node's sanitizer). Only the scheduler node releases segments of the
/// epoch's KV cache, on every host through its binding, so this host asks it over this link:
/// [`MainProcessResponse::RoomWanted`] up, [`MainProcessRequest::RoomAnswered`] down once the
/// scheduler node's reclaim pass made the room or found that it cannot.
pub(crate) struct RoomAsks {
    responses: Sender<FromPeer>,
    wake: service::Wake,
    state: Mutex<RoomAsksState>,
}

#[derive(Default)]
struct RoomAsksState {
    /// The answers awaited, by token.
    awaited: HashMap<u64, Sender<std::result::Result<(), String>>>,
    /// The token of the next ask.
    next: u64,
    /// Why the link takes no further ask, once it ended.
    closed: Option<String>,
}

impl RoomAsks {
    fn new(responses: Sender<FromPeer>, wake: service::Wake) -> Arc<Self> {
        Arc::new(Self {
            responses,
            wake,
            state: Mutex::default(),
        })
    }

    /// Asks the scheduler node for `needed`, the bytes each GPU of this host (by UUID) must add
    /// beside what it holds, and waits for its answer. The wait ends only with the answer or
    /// with the link: the scheduler node answers every ask it receives.
    ///
    /// # Errors
    ///
    /// The scheduler node's refusal, with the exact bytes a device still lacks, or why the link
    /// ended.
    pub(crate) fn ask(&self, needed: BTreeMap<[u8; 16], u64>) -> std::result::Result<(), String> {
        let (answer, answered) = crossbeam_channel::bounded(1);
        let token = {
            let mut state = lock(&self.state);
            if let Some(reason) = &state.closed {
                return Err(reason.clone());
            }
            state.next += 1;
            let token = state.next;
            state.awaited.insert(token, answer);
            token
        };
        if self
            .responses
            .send(FromPeer {
                id: 0,
                response: MainProcessResponse::RoomWanted { token, needed },
            })
            .is_ok()
        {
            self.wake.wake();
        }
        answered.recv().unwrap_or_else(|_| {
            Err("the scheduler node's link ended before it answered the room".to_owned())
        })
    }

    /// Delivers the scheduler node's answer for `token` to whoever asked for it.
    fn answered(&self, token: u64, outcome: std::result::Result<(), String>) {
        let answer = lock(&self.state).awaited.remove(&token);
        if let Some(answer) = answer {
            let _ = answer.send(outcome);
        }
    }

    /// Ends every awaited answer with `reason` and refuses further asks: the link ended.
    fn close(&self, reason: &str) {
        let awaited = {
            let mut state = lock(&self.state);
            state.closed.get_or_insert_with(|| reason.to_owned());
            std::mem::take(&mut state.awaited)
        };
        for answer in awaited.into_values() {
            let _ = answer.send(Err(reason.to_owned()));
        }
    }
}

/// One sanitizer slot asked of the scheduler node ([`SlotAsks::want`]): decided once, by
/// [`Self::proceed`] or [`Self::abort`], and aborted when dropped undecided, so no worker of the
/// route stays parked at a slot nobody decides.
pub(crate) struct AskedSlot {
    asks: Arc<SlotAsks>,
    token: u64,
    phase1: Receiver<std::result::Result<(), String>>,
    decided: bool,
}

impl AskedSlot {
    /// Waits until the scheduler node answers that every participating worker parked at the
    /// slot, that Phase 1 aborted, that the link ended, or until `cancel_rx` fires.
    ///
    /// # Errors
    ///
    /// Why Phase 1 did not complete.
    pub(crate) fn wait_phase1(
        &mut self,
        cancel_rx: &Receiver<()>,
    ) -> std::result::Result<(), String> {
        crossbeam_channel::select! {
            recv(self.phase1) -> answer => match answer {
                Ok(outcome) => outcome,
                Err(_) => Err("the scheduler node's link ended before the sanitizer slot's \
                               Phase 1"
                    .to_owned()),
            },
            recv(cancel_rx) -> _ => {
                Err("sanitizer slot cancelled before Phase-1 completion".to_owned())
            }
        }
    }

    /// Has the scheduler node release every participating worker into the slot.
    pub(crate) fn proceed(mut self) {
        self.decide(true, None);
    }

    /// Has the scheduler node abort the slot.
    pub(crate) fn abort(mut self, reason: String) {
        self.decide(false, Some(reason));
    }

    fn decide(&mut self, proceed: bool, reason: Option<String>) {
        self.decided = true;
        lock(&self.asks.state).awaited.remove(&self.token);
        self.asks.send(MainProcessResponse::SanitizerSlotDecided {
            token: self.token,
            proceed,
            reason,
        });
    }
}

impl Drop for AskedSlot {
    fn drop(&mut self) {
        if !self.decided {
            self.decide(
                false,
                Some("the asking sanitizer left the slot undecided".to_owned()),
            );
        }
    }
}

/// A peer's side of its connection to the scheduler node: hands every job the scheduler node
/// sends to this process's ranks, and responds to each once its ranks completed it.
pub struct Upstream {
    closing: Arc<AtomicBool>,
    /// Set by `upstream_link` when the connection to the scheduler node broke abruptly (EOF or I/O
    /// error without `MainProcessRequest::Close` or `Upstream::close`), even if `Liveness::cancel`
    /// was already triggered during shutdown.
    link_lost: Arc<AtomicBool>,
    responses: Sender<FromPeer>,
    wake: service::Wake,
    /// The asks of sanitizers on this host for slots on the scheduler node's route.
    slot_asks: Arc<SlotAsks>,
    /// This host's asks for room on its GPUs from the epoch's KV cache.
    room_asks: Arc<RoomAsks>,
    /// The link's thread, which returns the connection when the scheduler node closed it in
    /// order.
    link: Mutex<Option<JoinHandle<Option<Connection>>>>,
    /// The responders and the operations thread.
    threads: Mutex<Vec<JoinHandle<()>>>,
    /// The connection the scheduler node closed in order, kept once [`Upstream::close`] ended
    /// the threads and until this is dropped: its close tells the scheduler node, which waits
    /// for it, that this process's orderly close ended (module documentation).
    held: Mutex<Option<Connection>>,
}

impl Upstream {
    /// Serves the scheduler node's jobs arriving on `channel` with `route` while refusing
    /// data-plane operations.
    ///
    /// # Errors
    ///
    /// When a thread cannot start.
    pub fn serve_jobs(
        channel: Connection,
        route: Arc<Route>,
        liveness: Arc<Liveness>,
    ) -> Result<Self> {
        Self::serve(
            channel,
            route,
            liveness,
            Arc::new(|_, _| {
                Err(MainProcessResponseError::non_fatal(
                    "this peer runs no operation",
                ))
            }),
            PeerCancelHooks::default(),
        )
    }

    /// Serves the scheduler node's requests arriving on `channel` with `route`, this process's
    /// ranks, running each data plane's operation with `operate` and delivering out-of-band
    /// generation cancellation / link-disconnect events through `hooks`; a close of the connection
    /// marks `liveness` lost, and the scheduler node's orderly close marks it closed.
    ///
    /// Four responder/worker threads beside the link: the link, which owns the connection and
    /// hands every job to the ranks in the order it arrived; the responder, which waits for each
    /// batch and generation lifecycle job in that order (each worker takes its jobs in that order)
    /// and gives its response to the link, with the group's ended sequence as this process knows
    /// it then; the table responder, which waits for [`MainProcessRequest::Stamp`] and
    /// [`MainProcessRequest::Map`] in arrival order without waiting behind an in-flight batch
    /// whose device work still runs; the copy responder, which waits in arrival order for the
    /// stamps that end copies (those that carry a `Finish`, which a rank applies only once the
    /// copy ended on its device: `crate::worker`, "Copies"), so a long copy holds back no other
    /// table job's response; and the operations thread, which runs the data plane's operations
    /// one at a time in the order they arrived. Readiness and cold-graph coordination
    /// requests ([`MainProcessRequest::Ready`], [`MainProcessRequest::ColdReady`],
    /// [`MainProcessRequest::StageCold`], [`MainProcessRequest::InstallCold`]) settle directly via
    /// atomic completion-event callbacks without any blocking responder thread or retained
    /// `Arc<Route>`.
    ///
    /// # Errors
    ///
    /// When a thread cannot start.
    pub(crate) fn serve(
        channel: Connection,
        route: Arc<Route>,
        liveness: Arc<Liveness>,
        operate: Operate,
        hooks: PeerCancelHooks,
    ) -> Result<Self> {
        // Keep already-spawned threads in an RAII rollback guard so if any later thread fails to
        // spawn, the channels close first and earlier threads are joined instead of leaked.
        struct Spawned {
            threads: Vec<JoinHandle<()>>,
        }
        impl Drop for Spawned {
            fn drop(&mut self) {
                for thread in self.threads.drain(..) {
                    let _ = thread.join();
                }
            }
        }
        let mut spawned = Spawned {
            threads: Vec::with_capacity(4),
        };

        let (responses, responded) = crossbeam_channel::unbounded::<FromPeer>();
        let (waiting, awaited) = crossbeam_channel::unbounded::<Awaited>();
        let (tables, tabled) = crossbeam_channel::unbounded::<Awaited>();
        let (copies, copying) = crossbeam_channel::unbounded::<Awaited>();
        let (operations, operating) = crossbeam_channel::unbounded::<(u64, DataOperation)>();
        let closing = Arc::new(AtomicBool::new(false));
        let link_lost = Arc::new(AtomicBool::new(false));
        let wake = channel.wake();
        let slot_ctx = crate::process::control::host::EpochContext::current();

        spawned.threads.push(respond(
            "peer-responder",
            awaited,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
        )?);
        spawned.threads.push(respond(
            "peer-tables",
            tabled,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
        )?);
        spawned.threads.push(respond(
            "peer-copies",
            copying,
            (responses.clone(), wake.clone()),
            Arc::clone(&route),
        )?);

        let operator = {
            let responses = responses.clone();
            let wake = wake.clone();
            let slot_ctx = slot_ctx.clone();

            let admission = slot_ctx.admission();
            platform::background::spawn(
                std::thread::Builder::new().name("peer-operations".into()),
                admission,
                move |background| {
                    let _ctx = slot_ctx.enter();
                    let respond = |id, result| {
                        let response = match result {
                            Ok(reply) => MainProcessResponse::Operated { reply },
                            Err(error) => MainProcessResponse::failed_error(error, &[], 0),
                        };
                        let sent = responses.send(FromPeer { id, response }).is_ok();
                        if sent {
                            wake.wake();
                        }
                        sent
                    };
                    // The operations that run apart end before this thread does, so the
                    // closure's references are released with it.
                    std::thread::scope(|apart| {
                        for (id, operation) in operating {
                            if operation.runs_apart() {
                                let operate = &operate;
                                let respond = &respond;
                                let slot_ctx = slot_ctx.clone();
                                background.spawn_in(apart, move |apart_background| {
                                    let _ctx = slot_ctx.enter();
                                    respond(id, operate(apart_background, operation));
                                });
                                continue;
                            }
                            if !respond(id, operate(background, operation)) {
                                return;
                            }
                        }
                    });
                },
            )
            .map_err(|error| {
                Error::transport_source("starting the peer's operations thread", error)
            })?
        };
        spawned.threads.push(operator);

        let slot_asks = SlotAsks::new(responses.clone(), wake.clone());
        let room_asks = RoomAsks::new(responses.clone(), wake.clone());

        let link = {
            let closing = Arc::clone(&closing);
            let link_lost = Arc::clone(&link_lost);
            let outbound = responses.clone();
            let outbound_wake = wake.clone();
            let link_ctx = slot_ctx.clone();
            let slot_asks = Arc::clone(&slot_asks);
            let room_asks = Arc::clone(&room_asks);

            std::thread::Builder::new()
                .name("peer-upstream".into())
                .spawn(move || {
                    let _ctx = link_ctx.enter();
                    let lanes = DispatchLanes {
                        waiting: &waiting,
                        tables: &tables,
                        copies: &copies,
                        operations: &operations,
                        responses: &outbound,
                        wake: &outbound_wake,
                        asks: (&slot_asks, &room_asks),
                    };
                    upstream_link(
                        channel,
                        route.as_ref(),
                        lanes,
                        &responded,
                        (&liveness, &closing, &link_lost, &hooks),
                    )
                })
                .map_err(|error| Error::transport_source("starting the peer link", error))?
        };

        let threads = std::mem::take(&mut spawned.threads);
        Ok(Self {
            closing,
            link_lost,
            responses,
            wake,
            slot_asks,
            room_asks,
            link: Mutex::new(Some(link)),
            threads: Mutex::new(threads),
            held: Mutex::new(None),
        })
    }

    /// The means by which a sanitizer on this host asks the scheduler node for sanitizer slots
    /// on the route that drives this peer's ranks.
    pub(crate) fn slot_asks(&self) -> Arc<SlotAsks> {
        Arc::clone(&self.slot_asks)
    }

    /// The means by which this host asks the scheduler node for room on its GPUs from the
    /// epoch's KV cache ([`RoomAsks`]).
    pub(crate) fn room_asks(&self) -> Arc<RoomAsks> {
        Arc::clone(&self.room_asks)
    }

    /// Returns a non-blocking notifier that relays unsolicited peer Storage Server reclaim
    /// signals (`Event::Reclaim` / `Event::LiftReclaim`) to the scheduler node over this link.
    pub(crate) fn reclaim_notifier(&self) -> impl Fn(PeerReclaim) + Send + 'static {
        let responses = self.responses.clone();
        let wake = self.wake.clone();
        move |signal| {
            let response = match signal {
                PeerReclaim::Reclaim { gpu, bytes } => MainProcessResponse::Reclaim { gpu, bytes },
                PeerReclaim::LiftReclaim { gpu } => MainProcessResponse::LiftReclaim { gpu },
                PeerReclaim::DescribeRelease { gpu, need } => {
                    MainProcessResponse::DescribeRelease { gpu, need }
                }
                PeerReclaim::Release {
                    gpu,
                    command,
                    objects,
                } => MainProcessResponse::Release {
                    gpu,
                    command,
                    objects,
                },
                PeerReclaim::Hand {
                    gpu,
                    command,
                    request,
                } => MainProcessResponse::Hand {
                    gpu,
                    command,
                    request,
                },
            };
            if responses.send(FromPeer { id: 0, response }).is_ok() {
                wake.wake();
            }
        }
    }

    /// Whether the scheduler-node link broke abruptly (EOF or I/O error without orderly close).
    pub(crate) fn link_lost(&self) -> bool {
        self.link_lost.load(Ordering::Acquire)
    }

    /// Stops only the upstream link thread (waking it, collecting any held connection, and
    /// closing the channel senders to responder/operations threads) without yet joining responder
    /// threads. Calling this before [`Self::join_responders`] lets shutdown inspect
    /// [`Self::link_lost`] and abort stuck communicators before waiting on responders that may be
    /// awaiting an in-flight batch submission.
    pub(crate) fn stop_link(&self) {
        self.closing.store(true, Ordering::Release);
        self.wake.wake();

        if let Some(link) = lock(&self.link).take() {
            match link.join() {
                Ok(held) => *lock(&self.held) = held,
                Err(_) => tracing::warn!("a peer link's thread panicked"),
            }
        }
    }

    /// Joins all responder and operations threads after [`Self::stop_link`], releasing every
    /// `Arc<Route>` and `Operate` closure they held while keeping `self.held` open until drop.
    pub(crate) fn join_responders(&self) {
        for thread in std::mem::take(&mut *lock(&self.threads)) {
            if thread.join().is_err() {
                tracing::warn!("a peer link's thread panicked");
            }
        }
    }

    /// Ends the link's threads, which release what they hold of this process (the route, the
    /// operations' weight binding). A connection the scheduler node closed in order is kept
    /// until this is dropped, the last step of the process's orderly close: the scheduler node
    /// waits for its close. Any other connection closes now, which the scheduler node reads as
    /// this process's end.
    pub fn close(&self) {
        self.stop_link();
        self.join_responders();
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.close();
        if let Some(held) = lock(&self.held).take() {
            held.shutdown();
        }
    }
}

/// Starts the thread `name` that waits for each of `awaited`'s submissions in the order they
/// arrive and queues its response for the link: `responses` takes it, and the link's wake has it
/// sent. A response states the group's ended sequence as this process knows it once the job
/// completed.
///
/// # Errors
///
/// When the thread cannot start.
fn respond(
    name: &'static str,
    awaited: Receiver<Awaited>,
    (responses, wake): (Sender<FromPeer>, service::Wake),
    route: Arc<Route>,
) -> Result<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            for (id, group, submission) in awaited {
                // Each rank stated its ended sequence before its part completed, so the
                // group's is read once the job completed.
                let status = submission.wait();
                let ended = group.map_or(Ok(0), |group| route.completed(group));
                let response = status_to_response(status, ended);
                if responses.send(FromPeer { id, response }).is_err() {
                    return;
                }
                wake.wake();
            }
        })
        .map_err(|error| Error::transport_source(name, error))
}

type InstallOutcome = Status<(BatchOutput, Vec<Request>), Fault>;

/// Converts a settled submission status and optional group watermark read into its peer wire
/// response.
fn status_to_response(status: InstallOutcome, ended: Result<u64>) -> MainProcessResponse {
    match (status, ended) {
        (Status::Success((output, requests)), Ok(ended)) => {
            MainProcessResponse::result(output, &requests, ended)
        }
        (Status::Success(_), Err(error)) => MainProcessResponse::from_error(&error, 0),
        (Status::Failed(error), ended) => {
            MainProcessResponse::from_fault(error.as_ref(), ended.unwrap_or(0))
        }
        (Status::Cancelled, ended) => MainProcessResponse::Cancelled {
            ended: ended.unwrap_or(0),
        },
    }
}

/// Merges a single worker's `InstallCold` completion status into a host-wide outcome with
/// `Failed > Cancelled > Success` precedence (matching [`Submission::joined`]).
fn merge_install_status(slot: &Mutex<Option<InstallOutcome>>, status: InstallOutcome) {
    let mut guard = lock(slot);
    match (&*guard, &status) {
        (Some(Status::Failed(_)), _) => {}
        (_, Status::Failed(_)) => *guard = Some(status),
        (Some(Status::Cancelled), _) => {}
        (_, Status::Cancelled) => *guard = Some(status),
        (None, Status::Success(_)) => *guard = Some(status),
        (Some(Status::Success(_)), Status::Success(_)) => {}
    }
}

/// Per-`(group, generation, key)` host-local causal barrier during non-permanent
/// `InstallCold(Discard { permanent: false })` on a multi-rank peer process.
///
/// Tracks which local worker indices on this peer have completed `Discard`. Any round-(N+1)
/// `ColdAdmitted` emitted by a fast worker AFTER its own `Discard` completes, while a slower
/// sibling worker on this host is still running `Discard`, sets `deferred_admit = true` and is
/// emitted strictly AFTER this host's merged `InstallCold(Discard)` reply leaves the FIFO
/// `responses` channel so the scheduler never misclassifies it as a stale round-N frame.
#[derive(Default)]
struct PeerDiscardGate {
    discard_done: BTreeSet<usize>,
    deferred_admit: bool,
}

#[derive(Default)]
struct PeerColdOrder {
    discarding: BTreeMap<(GroupId, u64, Key), PeerDiscardGate>,
}

/// Attaches a non-blocking, event-driven responder callback to `submission` (which carries no
/// group watermark) so it replies directly over `responses` + `wake` when every rank settles
/// without holding `Arc<Route>` or blocking any responder thread.
fn respond_event_driven(
    id: u64,
    submission: Submission,
    responses: Sender<FromPeer>,
    wake: service::Wake,
) {
    submission.on_complete(move |status| {
        let response = status_to_response(status, Ok(0));
        if responses.send(FromPeer { id, response }).is_ok() {
            wake.wake();
        }
    });
}
/// Outbound responder lanes driven by [`upstream_link`].
struct DispatchLanes<'a> {
    waiting: &'a Sender<Awaited>,
    tables: &'a Sender<Awaited>,
    /// The stamps that end copies ([`Upstream::serve`]).
    copies: &'a Sender<Awaited>,
    operations: &'a Sender<Operation>,
    responses: &'a Sender<FromPeer>,
    wake: &'a service::Wake,
    /// The asks of this host's sanitizers for slots, and of this host for room.
    asks: (&'a SlotAsks, &'a RoomAsks),
}

/// A peer's side of its connection: hands each job the scheduler node sends to this process's
/// ranks and each data plane's operation to the operations thread, in the order they arrived,
/// and sends each response the responder and the operations thread queued. Returns the
/// connection when the scheduler node closed it in order, which the process keeps until the end
/// of its orderly close ([`Upstream::close`]); `None` when it closed here.
fn upstream_link(
    mut channel: Connection,
    route: &Route,
    lanes: DispatchLanes<'_>,
    responded: &Receiver<FromPeer>,
    (liveness, closing, link_lost, hooks): (&Liveness, &AtomicBool, &AtomicBool, &PeerCancelHooks),
) -> Option<Connection> {
    let DispatchLanes {
        waiting,
        tables,
        copies,
        operations,
        responses,
        wake,
        asks: (slot_asks, room_asks),
    } = lanes;
    let peer_cold = Arc::new(Mutex::new(PeerColdOrder::default()));
    let failure = loop {
        if closing.load(Ordering::Acquire) {
            hooks.disconnect("the peer closed its link to the scheduler node".to_owned());
            route.abort_all_prepared("the peer link closed in order");
            slot_asks.close("the peer link closed in order");
            room_asks.close("the peer link closed in order");
            let sent = channel.send(&FromPeer {
                id: 0,
                response: MainProcessResponse::Closing,
            });
            let flushed = sent.and_then(|()| channel.flush());
            if flushed.is_err() {
                link_lost.store(true, Ordering::Release);
                channel.shutdown();
                return None;
            }
            // Keep the connection open in `Upstream.held` until Step 9 (`drop(upstream)`) so the
            // scheduler node waits for this peer's worker join and storage teardown even under
            // cross-host `StopEpoch` skew.
            return Some(channel);
        }

        let mut failed = None;
        while let Ok(response) = responded.try_recv() {
            if let Err(error) = channel.send(&response) {
                failed = Some(format!("responding to the scheduler node: {error}"));
                break;
            }
        }
        if let Some(failed) = failed {
            break failed;
        }

        loop {
            let ToPeer { id, request } = match channel.try_recv::<ToPeer>() {
                Ok(Some(frame)) => frame,
                Ok(None) => break,
                Err(error) => {
                    failed = Some(format!("the scheduler node's engine process: {error}"));
                    break;
                }
            };

            let (group, submitted) = match request {
                MainProcessRequest::Submit {
                    sequence,
                    pass,
                    coordinated,
                    batch,
                } => {
                    let group = batch.group;
                    let submitted = if coordinated {
                        let responses = responses.clone();
                        let wake = wake.clone();
                        let on_prepared = Box::new(move |ok: bool, reason: Option<String>| {
                            let response = MainProcessResponse::BatchPrepared { ok, reason };
                            if responses.send(FromPeer { id, response }).is_ok() {
                                wake.wake();
                            }
                        });
                        route.run_coordinated(sequence, *batch, pass, on_prepared)
                    } else {
                        route.run(sequence, *batch, pass)
                    };
                    (Some(group), submitted)
                }
                MainProcessRequest::ReleaseBatch {
                    group,
                    sequence,
                    proceed,
                    reason,
                } => {
                    route.release_batch(group, sequence, proceed, reason);
                    continue;
                }
                MainProcessRequest::SanitizerSlot { groups, token } => {
                    let (prepared_responses, prepared_wake) = (responses.clone(), wake.clone());
                    let on_prepared = Box::new(move |ok: bool, reason: Option<String>| {
                        let response = MainProcessResponse::BatchPrepared { ok, reason };
                        if prepared_responses.send(FromPeer { id, response }).is_ok() {
                            prepared_wake.wake();
                        }
                    });
                    match route.run_sanitizer_slot(&groups, token, on_prepared) {
                        Ok(submission) => {
                            // The slot completes only after the scheduler node released it
                            // across every host, so it is answered from its own completion rather
                            // than queued on a responder: on `tables` it would hold every later
                            // `Map` and `Stamp` response, of any group, behind the cluster-wide
                            // barrier. It names no group, so it states no ended sequence.
                            respond_event_driven(id, submission, responses.clone(), wake.clone());
                            continue;
                        }
                        Err(error) => (None, Err(error)),
                    }
                }
                MainProcessRequest::ReleaseSanitizerSlot {
                    token,
                    proceed,
                    reason,
                } => {
                    route.release_sanitizer_slot(token, proceed, reason);
                    continue;
                }
                MainProcessRequest::SanitizerSlotPrepared { token, ok, reason } => {
                    let outcome = match ok {
                        true => Ok(()),
                        false => Err(reason.unwrap_or_else(|| {
                            "the scheduler node aborted the sanitizer slot's Phase 1".to_owned()
                        })),
                    };
                    slot_asks.answered(token, outcome);
                    continue;
                }
                MainProcessRequest::RoomAnswered { token, refusal } => {
                    room_asks.answered(token, refusal.map_or(Ok(()), Err));
                    continue;
                }
                MainProcessRequest::Map { group, mappings } => {
                    // Workers apply maps immediately while an overlapping batch computes on the
                    // device (`Runner::start`); returning them on `tables` avoids trapping map
                    // acknowledgements behind an active GPU batch in `waiting`.
                    match mapped(route, group, &mappings) {
                        Ok(submission) => {
                            if tables.send((id, Some(group), submission)).is_err() {
                                failed = Some("the peer's table responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Err(error) => (Some(group), Err(error)),
                    }
                }
                MainProcessRequest::Stamp { group, requests } => {
                    // Workers apply stamps immediately while an overlapping batch computes on the
                    // device (`Runner::start`), matching `WorkerExecutor`'s dedicated stamp waiter
                    // so `Commit`/`Release` stamps and subsequent `Grow`s never stall behind an
                    // active GPU batch in `waiting`.
                    // A stamp that ends copies completes only once the copies ended on the ranks'
                    // devices: it is answered on its own lane.
                    let stamped = messages::decode_requests(&requests)
                        .map_err(|error| {
                            Error::transport_source("reading the requests of a stamp", error)
                        })
                        .and_then(|requests| {
                            let ends_copies = requests
                                .iter()
                                .any(|request| matches!(request, Request::Finish { .. }));
                            let lane = if ends_copies { copies } else { tables };
                            Ok((lane, route.stamp(group, requests)?))
                        });
                    match stamped {
                        Ok((lane, submission)) => {
                            if lane.send((id, Some(group), submission)).is_err() {
                                failed = Some("the peer's table responder ended".into());
                                break;
                            }
                            continue;
                        }
                        Err(error) => (Some(group), Err(error)),
                    }
                }
                MainProcessRequest::Switch { generation } => (None, route.switch(generation)),
                MainProcessRequest::SwitchBuckets {
                    generation,
                    buckets,
                } => (None, route.switch_buckets(generation, buckets)),
                MainProcessRequest::Ready {
                    generation,
                    buckets,
                } => {
                    // Event-driven readiness reply: never blocks any thread or retains `Route`.
                    match route.ready(generation, buckets) {
                        Ok(submission) => {
                            respond_event_driven(id, submission, responses.clone(), wake.clone());
                            continue;
                        }
                        Err(error) => (None, Err(error)),
                    }
                }
                MainProcessRequest::Commit { generation } => (None, route.commit(generation)),
                MainProcessRequest::Rollback { generation } => (None, route.rollback(generation)),
                MainProcessRequest::StageColdInstall { group } => {
                    let response =
                        match route.enable_staged_cold_install_indexed(group, |worker_index| {
                            let responses = responses.clone();
                            let wake = wake.clone();
                            let peer_cold = Arc::clone(&peer_cold);
                            Some(Arc::new(
                                move |generation: u64, key: crate::worker::capture::Key| {
                                    let mut order = lock(&peer_cold);
                                    if let Some(gate) =
                                        order.discarding.get_mut(&(group, generation, key.clone()))
                                        && gate.discard_done.contains(&worker_index)
                                    {
                                        // Worker already finished `Discard` and admitted round
                                        // (N+1) before sibling workers on this host settled: defer
                                        // until right after the merged `InstallCold` reply so FIFO
                                        // ordering on the peer link is strictly preserved.
                                        gate.deferred_admit = true;
                                        return;
                                    }
                                    let response = MainProcessResponse::ColdAdmitted {
                                        group,
                                        generation,
                                        key,
                                    };
                                    let sent = responses.send(FromPeer { id: 0, response }).is_ok();
                                    drop(order);
                                    if sent {
                                        wake.wake();
                                    }
                                },
                            ))
                        }) {
                            Ok(()) => MainProcessResponse::result(
                                crate::batch::BatchOutput::default(),
                                &[],
                                0,
                            ),
                            Err(error) => MainProcessResponse::from_error(&error, 0),
                        };
                    if let Err(error) = channel.send(&FromPeer { id, response }) {
                        failed = Some(format!("responding to the scheduler node: {error}"));
                        break;
                    }
                    continue;
                }
                MainProcessRequest::ColdReady {
                    group,
                    generation,
                    key,
                } => {
                    // Event-driven cold-bucket readiness: completes out-of-order across shapes and
                    // groups without blocking any responder thread or retaining `Arc<Route>`.
                    match route.cold_ready(group, generation, key) {
                        Ok(submission) => {
                            respond_event_driven(id, submission, responses.clone(), wake.clone());
                            continue;
                        }
                        Err(error) => (None, Err(error)),
                    }
                }
                MainProcessRequest::StageCold {
                    group,
                    generation,
                    key,
                } => match route.stage_cold(group, generation, key) {
                    Ok(ack) => {
                        let responses = responses.clone();
                        let wake = wake.clone();
                        ack.on_complete(move |ack| {
                            let response = MainProcessResponse::ColdInstalled { ack };
                            if responses.send(FromPeer { id, response }).is_ok() {
                                wake.wake();
                            }
                        });
                        continue;
                    }
                    Err(error) => {
                        tracing::warn!(
                            group = group.0,
                            generation,
                            %error,
                            "peer could not enqueue StageCold; reporting Dropped"
                        );
                        let response = MainProcessResponse::ColdInstalled {
                            ack: ColdInstallAck::Dropped,
                        };
                        if let Err(error) = channel.send(&FromPeer { id, response }) {
                            failed = Some(format!("responding to the scheduler node: {error}"));
                            break;
                        }
                        continue;
                    }
                },
                MainProcessRequest::InstallCold {
                    group,
                    generation,
                    key,
                    action,
                } => {
                    if matches!(action, ColdInstallAction::Discard { permanent: false }) {
                        let item = (group, generation, key.clone());
                        lock(&peer_cold)
                            .discarding
                            .insert(item.clone(), PeerDiscardGate::default());
                        let remaining = Arc::new(AtomicUsize::new(1));
                        let send_reply = Arc::new(AtomicBool::new(true));
                        let outcome: Arc<Mutex<Option<InstallOutcome>>> =
                            Arc::new(Mutex::new(None));
                        let finish_peer_discard = {
                            let peer_cold = Arc::clone(&peer_cold);
                            let send_reply = Arc::clone(&send_reply);
                            let outcome = Arc::clone(&outcome);
                            let responses = responses.clone();
                            let wake = wake.clone();
                            let item = item.clone();
                            Arc::new(move || {
                                let final_status = lock(&outcome).take().unwrap_or_else(|| {
                                    Status::Success((BatchOutput::default(), Vec::new()))
                                });
                                let reply = status_to_response(final_status, Ok(0));
                                let mut order = lock(&peer_cold);
                                let deferred = order
                                    .discarding
                                    .remove(&item)
                                    .is_some_and(|gate| gate.deferred_admit);
                                let mut woke = false;
                                if send_reply.load(Ordering::Acquire) {
                                    woke |= responses
                                        .send(FromPeer {
                                            id,
                                            response: reply,
                                        })
                                        .is_ok();
                                }
                                if deferred {
                                    let (group, generation, key) = item.clone();
                                    woke |= responses
                                        .send(FromPeer {
                                            id: 0,
                                            response: MainProcessResponse::ColdAdmitted {
                                                group,
                                                generation,
                                                key,
                                            },
                                        })
                                        .is_ok();
                                }
                                drop(order);
                                if woke {
                                    wake.wake();
                                }
                            })
                        };
                        match route.install_cold_with(
                            group,
                            generation,
                            key,
                            action,
                            |worker_index, part| {
                                remaining.fetch_add(1, Ordering::AcqRel);
                                let peer_cold = Arc::clone(&peer_cold);
                                let outcome = Arc::clone(&outcome);
                                let remaining = Arc::clone(&remaining);
                                let finish = Arc::clone(&finish_peer_discard);
                                let item = item.clone();
                                part.on_complete(move |status| {
                                    {
                                        let mut order = lock(&peer_cold);
                                        if let Some(gate) = order.discarding.get_mut(&item) {
                                            gate.discard_done.insert(worker_index);
                                        }
                                    }
                                    merge_install_status(&outcome, status);
                                    if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                        finish();
                                    }
                                });
                            },
                        ) {
                            Ok(()) => {
                                if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    finish_peer_discard();
                                }
                                continue;
                            }
                            Err(error) => {
                                send_reply.store(false, Ordering::Release);
                                if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    finish_peer_discard();
                                }
                                (Some(group), Err(error))
                            }
                        }
                    } else {
                        match route.install_cold(group, generation, key, action) {
                            Ok(submission) => {
                                respond_event_driven(
                                    id,
                                    submission,
                                    responses.clone(),
                                    wake.clone(),
                                );
                                continue;
                            }
                            Err(error) => (None, Err(error)),
                        }
                    }
                }
                MainProcessRequest::Data { operation } => {
                    if operations.send((id, operation)).is_err() {
                        failed = Some("the peer's operations thread ended".into());
                        break;
                    }
                    continue;
                }
                MainProcessRequest::CancelPrepare { generation, reason } => {
                    // Deliver out-of-band directly on the link thread so a peer-operations thread
                    // currently blocked in `PeerModules::await_staged` / `await_prepare` and any
                    // parked peer preparation thread wake immediately.
                    hooks.cancel_prepare(generation, reason);
                    continue;
                }
                MainProcessRequest::CancelStart { reason } => {
                    failed = Some(format!("the scheduler node cancelled startup: {reason}"));
                    break;
                }
                // The session was read before this thread owned the connection.
                MainProcessRequest::Session { .. } => (
                    None,
                    Err(Error::Invalid(
                        "the session was relayed once, at this process's start".to_owned(),
                    )),
                ),
                MainProcessRequest::Close => {
                    // Two-phase orderly shutdown (Phase 1): wake any blocked peer prepare waiters
                    // and abort any parked cross-host batch barriers immediately, acknowledge that
                    // this peer stopped accepting new batches and initiated orderly teardown so
                    // the scheduler node and all peers close their worker queues and enter
                    // collective transport release concurrently, while keeping the TCP connection
                    // open until Phase 2 finishes and `Upstream` drops at Step 9.
                    hooks.disconnect("the scheduler node closed the epoch".to_owned());
                    route.abort_all_prepared("the scheduler node closed the peer link");
                    slot_asks.close("the scheduler node closed the peer link");
                    room_asks.close("the scheduler node closed the peer link");
                    let sent = channel.send(&FromPeer {
                        id,
                        response: MainProcessResponse::CloseAck,
                    });
                    let flushed = sent.and_then(|()| channel.flush());
                    liveness.close();
                    if flushed.is_err() {
                        link_lost.store(true, Ordering::Release);
                        channel.shutdown();
                        return None;
                    }
                    return Some(channel);
                }
            };

            match submitted {
                Ok(submission) => {
                    if waiting.send((id, group, submission)).is_err() {
                        failed = Some("the peer responder ended".into());
                        break;
                    }
                }
                Err(error) => {
                    let ended = group.map_or(Ok(0), |group| route.completed(group));
                    let response = MainProcessResponse::from_error(&error, ended.unwrap_or(0));
                    if let Err(error) = channel.send(&FromPeer { id, response }) {
                        failed = Some(format!("responding to the scheduler node: {error}"));
                        break;
                    }
                }
            }
        }
        if let Some(failed) = failed {
            break failed;
        }

        // The responder and the operations thread fire the connection's wake for what they
        // queue, so the link sleeps until a frame arrives, a response is written or one is queued.
        if let Err(error) = channel.wait(Duration::MAX) {
            break format!("the scheduler node's engine process: {error}");
        }
    };

    hooks.disconnect(failure.clone());
    route.abort_all_prepared(&failure);
    slot_asks.close(&failure);
    room_asks.close(&failure);
    if !closing.load(Ordering::Acquire) {
        link_lost.store(true, Ordering::Release);
        liveness.lose(failure);
    }
    None
}

/// Maps the completions of a [`MainProcessRequest::Map`], in order, into the device block tables
/// of the process's ranks of `group` as one call, which numbers them as the group's consecutive
/// table jobs.
fn mapped(route: &Route, group: GroupId, mappings: &[EncodedMapping]) -> Result<Submission> {
    let mappings = mappings
        .iter()
        .map(EncodedMapping::decode)
        .collect::<Result<Vec<_>>>()?;

    route.map(group, mappings)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::super::messages::*;
    use super::super::peers::*;
    use super::*;
    use crate::batch::{BatchId, BatchOutput, Capacity, Columns, ScheduleOutput, Shape};
    use crate::executor::tests::host_batch;
    use crate::worker::Watermark;
    use crate::worker::completion::Waker;
    use service::Listener;
    use storage::protocol::{Location, Segment, UnitRun};
    use storage::runtime::{Medium, Open, Opened, Region, RequestId, VERSIONS};

    use testkit::LONG;

    /// The worker group of the tests' batches.
    const GROUP: GroupId = GroupId(0);

    /// Liveness of a test process, with what its callback receives once a link is lost or
    /// closed.
    fn liveness() -> (Arc<Liveness>, Receiver<()>) {
        let (lost, called) = crossbeam_channel::unbounded();
        let callback: Waker = Arc::new(move || {
            let _ = lost.send(());
        });
        (Liveness::new(callback), called)
    }

    /// A peer listener on a port of the loopback, as the daemon reserves one, with its address.
    fn listener() -> (Listener, String) {
        let listener = Listener::bind(&"127.0.0.1:0".parse().unwrap()).expect("a listener");
        let address = listener.endpoint().to_string();
        (listener, address)
    }

    /// ScheduleOutput `id` of [`GROUP`]: a greedy decode of no row.
    fn batch(id: u64) -> ScheduleOutput {
        ScheduleOutput {
            id: BatchId(id),
            group: GROUP,
            function: std::borrow::Cow::Borrowed("decode"),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape::decode(1, true),
            requests: Vec::new(),
            columns: Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        }
    }

    /// The next request the scheduler node sends on `channel`, with the number of its frame.
    fn next_request(channel: &mut Connection) -> (u64, MainProcessRequest) {
        let frame = channel
            .recv::<ToPeer>(LONG)
            .expect("a request")
            .expect("the request arrives");
        (frame.id, frame.request)
    }

    /// Sends `response` as the response to the request of frame `id`.
    fn respond(channel: &mut Connection, id: u64, response: MainProcessResponse) {
        channel
            .deliver(&FromPeer { id, response })
            .expect("the response is sent");
    }

    /// The scheduler node's link to one peer that registers as rank `rank` of engine `engine`
    /// and then runs `peer` over its channel, with the peer's thread.
    fn linked(
        rank: u32,
        engine: u64,
        liveness: Arc<Liveness>,
        peer: impl FnOnce(Connection) + Send + 'static,
    ) -> (Arc<Remote>, JoinHandle<()>) {
        let (listener, address) = listener();
        let peer = std::thread::spawn(move || {
            peer(register(&address, rank, engine, LONG).expect("the peer registers"));
        });

        let (accepted, channel) = accept(&listener, 1, engine, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        assert_eq!(accepted, rank);

        let remote = Remote::spawn(rank, channel, liveness).expect("the link");
        (remote, peer)
    }

    /// The route of a node that holds no rank of [`GROUP`], whose one rank `remote` holds.
    fn routed(remote: &Arc<Remote>) -> (Route, Arc<Watermark>) {
        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let route = Route::new(
            vec![Arc::clone(&watermark)],
            Vec::new(),
            vec![(vec![GROUP], Arc::clone(remote))],
        )
        .expect("the route");
        (route, watermark)
    }

    /// A text group's capacity: decode on two slots.
    fn capacity() -> Capacity {
        Capacity {
            functions: std::collections::BTreeMap::from([("decode".to_owned(), 2)]),
            slots: 2,
            kv_cache: None,
            cache_groups: Vec::new(),
            seeds: vec![storage::Key([4; 32])],
            buckets: vec![Shape::decode(2, true)].into(),
            max_model_len: 4096,
            bos_token_id: 1,
            eos_token_ids: vec![2],
            token_history: 0,
            feature_bytes: 0,
            encoder_identity: String::new(),
            call_window: 2,
            ..Capacity::default()
        }
    }

    #[test]
    fn a_peer_registers_with_the_scheduler_node_of_its_epoch() {
        let (listener, address) = listener();

        let dialling = {
            let address = address.clone();
            std::thread::spawn(move || register(&address, 4, 7, LONG).map(|_| ()))
        };
        let accepted = accept(&listener, 1, 7, LONG).expect("the peer registers");
        assert_eq!(
            accepted.iter().map(|(rank, _)| *rank).collect::<Vec<_>>(),
            vec![4]
        );
        dialling
            .join()
            .expect("the dial")
            .expect("the registration is accepted");

        // A registration of another epoch is refused, and the peer learns it from the close.
        let stranger = std::thread::spawn(move || {
            register(&address, 4, 8, Duration::from_secs(2)).map(|_| ())
        });
        assert!(accept(&listener, 1, 7, LONG).is_err());
        assert!(stranger.join().expect("the stranger's dial").is_err());
    }

    /// A connection that stays silent, or sends what no peer sends, holds up no registration.
    #[test]
    fn a_stranger_on_the_peer_listener_holds_up_no_registration() {
        use std::io::Write as _;

        let (listener, address) = listener();
        let _silent = std::net::TcpStream::connect(&address).unwrap();
        let mut stranger = std::net::TcpStream::connect(&address).unwrap();
        stranger.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();

        let dialling = std::thread::spawn(move || register(&address, 2, 7, LONG).map(|_| ()));
        let accepted = accept(&listener, 1, 7, LONG).expect("the peer registers");
        assert_eq!(accepted[0].0, 2);
        dialling
            .join()
            .expect("the dial")
            .expect("the registration is accepted");
    }

    #[test]
    fn peers_that_do_not_arrive_fail_the_start_by_count() {
        let (listener, _) = listener();

        let refused = accept(&listener, 2, 7, Duration::from_millis(50))
            .err()
            .expect("no peer dials");
        assert!(
            refused.to_string().contains("0 of the epoch's 2"),
            "{refused}"
        );
    }

    #[test]
    fn a_relayed_session_is_responded_to_with_what_the_peer_s_ranks_hold() {
        let open = Open {
            oldest: VERSIONS.newest(),
            newest: Some(VERSIONS.newest()),
            epoch: 3,
            trial: false,
            regions: vec![Region {
                name: "kv 0 ab".to_owned(),
                tier: Medium::Device,
                space: "kv 0 ab".to_owned(),
                unit_bytes: 128,
                part_bytes: 64,
                reserved: 1,
                units: 0,
                limit: 65,
                segments: Vec::new(),
                memory: String::new(),
            }],
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: Vec::new(),
        };
        let opened = Opened {
            regions: vec![(4, 0)],
            segments: vec![vec![(
                Segment {
                    epoch: 2,
                    ordinal: 0,
                },
                0,
                32,
            )]],
            limits: vec![65],
            registers: Vec::new(),
            session: 0,
            version: None,
            transports: Vec::new(),
        };
        let created = vec![(
            "kv 0 ab".to_owned(),
            vec![(
                Segment {
                    epoch: 3,
                    ordinal: 1,
                },
                32,
                33,
            )],
        )];
        let places = vec![messages::Place {
            region: "kv 0 ab".to_owned(),
            memory: "a/0,b/0".to_owned(),
            part: 1,
            runs: vec![UnitRun {
                field: "prefix_cache.key.values/0".to_owned(),
                key: storage::Key([9; 32]),
                location: Location::Device { gpu: [7; 16] },
                first: 0,
                count: 65,
                offset: 0,
                bytes: 32,
            }],
            layout: Some(storage::protocol::UnitLayout { paged: Vec::new() }),
        }];
        let capacities = vec![(GROUP, capacity())];

        let (liveness, _called) = liveness();
        let relayed = (open.clone(), opened.clone());
        let held = (created.clone(), places.clone(), capacities.clone());
        let (remote, peer) = linked(1, 5, liveness, move |mut channel| {
            // The session is the first request after the registration, read before any thread
            // owns the connection.
            let (id, open, opened) = session(&mut channel, None).expect("the relayed session");
            assert_eq!((open, opened), relayed);

            let (created, places, capacities) = held;
            let placed = MainProcessResponse::Placed {
                endpoint: "10.0.0.2:7000".to_owned(),
                created,
                places,
                capacities,
            };
            respond(&mut channel, id, placed);

            assert!(matches!(
                next_request(&mut channel).1,
                MainProcessRequest::Close
            ));
        });

        let responded = remote
            .session(&open, &opened)
            .expect("the session is relayed")
            .recv_timeout(LONG)
            .expect("the peer responds")
            .expect("the peer placed its ranks");
        let MainProcessResponse::Placed {
            endpoint,
            created: created_read,
            places: places_read,
            capacities: capacities_read,
            ..
        } = responded
        else {
            panic!("the peer responded to the session with {responded:?}");
        };
        assert_eq!(endpoint, "10.0.0.2:7000");
        assert_eq!(created_read, created);
        assert_eq!(places_read, places);
        assert_eq!(capacities_read, capacities);

        remote.close();
        peer.join().expect("the peer");
    }

    #[test]
    fn a_batch_that_failed_on_a_peer_gives_up_the_copies_it_started() {
        let finish = Request::Finish {
            copy: RequestId(31),
            ok: false,
            after: vec![(GROUP, 1)],
        };
        let (liveness, _called) = liveness();

        let returned = finish.clone();
        let (remote, peer) = linked(1, 3, liveness, move |mut channel| {
            let (id, MainProcessRequest::Submit { sequence, .. }) = next_request(&mut channel)
            else {
                panic!("the scheduler node sent no batch");
            };
            assert_eq!(sequence, 1);

            // The peer's ranks failed the batch after its copy started, and ended it.
            let failed = MainProcessResponse::failed("a device fault".into(), &[returned], 1);
            respond(&mut channel, id, failed);

            assert!(matches!(
                next_request(&mut channel).1,
                MainProcessRequest::Close
            ));
        });
        let (route, watermark) = routed(&remote);

        let submission = route.submit(batch(1)).expect("the batch is passed");
        let Status::Failed(fault) = submission.wait() else {
            panic!("a batch the peer failed succeeded");
        };
        assert!(fault.to_string().contains("a device fault"), "{fault}");
        // The copy is given up as a local rank's would be, stamped with the batch.
        let error = fault
            .downcast_ref::<Error>()
            .expect("the worker's own error");
        assert_eq!(error.finished(), [finish]);
        // What the peer's ranks ended counts towards the group's `completed`.
        assert_eq!(watermark.completed(), 1);

        remote.close();
        peer.join().expect("the peer");
    }

    /// A video encode round is the work of every process that holds ranks of its group, each
    /// encoding the units its ranks decoded: a node that holds none of the group's ranks hands
    /// it to both peers to run, its rows naming no rank, and a row one peer failed fails. Any
    /// other host batch runs once, on the first peer, and the second passes it.
    #[test]
    fn a_video_encode_runs_in_every_process_and_another_host_batch_in_the_first_alone() {
        let (liveness, _called) = liveness();

        // Each peer runs or passes each batch as the node hands it; the second fails its part of
        // every row it runs.
        let peer = |failing: bool, expected: [(u64, bool); 2]| {
            move |mut channel: Connection| {
                // Multi-peer routes enable cross-node staged cold-graph installation before any
                // batch is submitted.
                let (stage_id, stage_req) = next_request(&mut channel);
                assert!(matches!(
                    stage_req,
                    MainProcessRequest::StageColdInstall { group } if group == GROUP
                ));
                respond(
                    &mut channel,
                    stage_id,
                    MainProcessResponse::result(BatchOutput::default(), &[], 0),
                );
                for (sequence, pass) in expected {
                    let (
                        id,
                        MainProcessRequest::Submit {
                            sequence: given,
                            pass: passed,
                            batch,
                            ..
                        },
                    ) = next_request(&mut channel)
                    else {
                        panic!("the scheduler node sent no batch");
                    };
                    assert_eq!((given, passed), (sequence, pass));
                    assert!(batch.media.iter().all(|row| row.rank.is_none()));

                    let mut call = crate::runner::performed();
                    if failing {
                        call.status = crate::batch::CallStatus::Error;
                        call.error_code = Some(crate::batch::ErrorCode::ComputeError);
                    }
                    let calls = if pass { Vec::new() } else { vec![call] };
                    let output = BatchOutput {
                        calls,
                        ..BatchOutput::default()
                    };
                    let ended = MainProcessResponse::result(output, &[], sequence);
                    respond(&mut channel, id, ended);
                }
                assert!(matches!(
                    next_request(&mut channel).1,
                    MainProcessRequest::Close
                ));
            }
        };
        let (first, first_peer) = linked(
            1,
            3,
            Arc::clone(&liveness),
            peer(false, [(1, false), (2, false)]),
        );
        let (second, second_peer) = linked(2, 3, liveness, peer(true, [(1, false), (2, true)]));
        let watermark = Watermark::new(GROUP, 2, Vec::new());
        let links = vec![
            (vec![GROUP], Arc::clone(&first)),
            (vec![GROUP], Arc::clone(&second)),
        ];
        let route = Route::new(vec![Arc::clone(&watermark)], Vec::new(), links).expect("the route");

        let encode = host_batch(1, GROUP, "video_encode", true);
        let Status::Success((encoded, _)) = route.submit(encode).expect("passed").wait() else {
            panic!("the encode failed");
        };
        assert_eq!(encoded.calls.len(), 1);
        assert_eq!(encoded.calls[0].status, crate::batch::CallStatus::Error);

        let track = host_batch(2, GROUP, "audio_encode", false);
        let Status::Success((muxed, _)) = route.submit(track).expect("passed").wait() else {
            panic!("the audio encode failed");
        };
        assert_eq!(muxed.calls.len(), 1);
        assert_eq!(muxed.calls[0].status, crate::batch::CallStatus::Ok);
        assert_eq!(watermark.completed(), 2);

        first.close();
        second.close();
        first_peer.join().expect("the first peer");
        second_peer.join().expect("the second peer");
    }

    #[test]
    fn route_new_propagates_stage_cold_install_refusal_from_peer() {
        let (liveness, _called) = liveness();
        let rejecting_peer = |mut channel: Connection| {
            let (id, req) = next_request(&mut channel);
            assert!(matches!(
                req,
                MainProcessRequest::StageColdInstall { group } if group == GROUP
            ));
            respond(
                &mut channel,
                id,
                MainProcessResponse::failed("peer refused staged cold install".into(), &[], 0),
            );
            let _ = next_request(&mut channel);
        };
        let (first, first_peer) = linked(1, 5, Arc::clone(&liveness), rejecting_peer);
        let (second, second_peer) = linked(2, 5, liveness, |mut channel| {
            let (id, req) = next_request(&mut channel);
            assert!(matches!(
                req,
                MainProcessRequest::StageColdInstall { group } if group == GROUP
            ));
            // `Route::new` fails fast once the first peer refuses, so the main
            // thread may close this peer's link before the reply finishes writing.
            let _ = channel.deliver(&FromPeer {
                id,
                response: MainProcessResponse::result(BatchOutput::default(), &[], 0),
            });
            let _ = channel.recv::<ToPeer>(LONG);
        });
        let watermark = Watermark::new(GROUP, 2, Vec::new());
        let links = vec![
            (vec![GROUP], Arc::clone(&first)),
            (vec![GROUP], Arc::clone(&second)),
        ];
        let err = Route::new(vec![watermark], Vec::new(), links)
            .err()
            .expect("Route::new must fail when a peer refuses StageColdInstall");
        assert!(
            err.to_string().contains("peer refused staged cold install"),
            "unexpected error: {err}"
        );
        first.close();
        second.close();
        first_peer.join().expect("first peer");
        second_peer.join().expect("second peer");
    }

    #[test]
    fn a_switch_reaches_a_peer_between_the_batches_submitted_before_and_after_it() {
        let (liveness, _called) = liveness();

        let (remote, peer) = linked(1, 3, liveness, |mut channel| {
            let mut seen = Vec::new();
            for _ in 0..3 {
                let (id, request) = next_request(&mut channel);
                let response = match request {
                    MainProcessRequest::Submit { sequence, .. } => {
                        seen.push(format!("batch {sequence}"));
                        MainProcessResponse::result(BatchOutput::default(), &[], sequence)
                    }
                    MainProcessRequest::Switch { generation } => {
                        seen.push(format!("switch {generation}"));
                        MainProcessResponse::result(BatchOutput::default(), &[], 0)
                    }
                    other => panic!("the scheduler node sent {other:?}"),
                };
                respond(&mut channel, id, response);
            }
            assert_eq!(seen, ["batch 1", "switch 2", "batch 2"]);

            assert!(matches!(
                next_request(&mut channel).1,
                MainProcessRequest::Close
            ));
        });
        let (route, watermark) = routed(&remote);

        let before = route.submit(batch(1)).expect("the first batch is passed");
        let switch = route.switch(2).expect("the switch is passed");
        let after = route.submit(batch(2)).expect("the second batch is passed");
        for submission in [before, switch, after] {
            assert!(matches!(submission.wait(), Status::Success(_)));
        }
        // The switch takes no number: the batch after it is the group's second.
        assert_eq!(watermark.completed(), 2);

        remote.close();
        peer.join().expect("the peer");
    }

    /// A peer asks the scheduler node for room on its GPUs from the epoch's KV cache, and each
    /// ask is answered once: the room made, a refusal that reaches the asker with the exact
    /// shortfall, or a refusal when the scheduler node drops the ask unanswered. An ask still
    /// awaited when the link ends is ended with the link instead of waiting on.
    #[test]
    fn a_peer_s_room_ask_is_answered_once_by_the_scheduler_node_or_ends_with_the_link() {
        let (liveness, _called) = liveness();
        let (peer_liveness, _peer_called) = self::liveness();
        let (go_tx, go_rx) = crossbeam_channel::bounded::<()>(1);
        let (outcomes_tx, outcomes_rx) = crossbeam_channel::unbounded();
        let (remote, peer) = linked(1, 3, liveness, move |channel| {
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            let operate: Operate = Arc::new(|_, _| {
                Err(MainProcessResponseError::non_fatal(
                    "this peer runs no operation",
                ))
            });
            let upstream = Upstream::serve(
                channel,
                Arc::new(route),
                peer_liveness,
                operate,
                PeerCancelHooks::default(),
            )
            .expect("the peer serves");
            let asks = upstream.room_asks();
            go_rx
                .recv()
                .expect("the scheduler node attached its handler");

            // Four asks in turn: one the scheduler node makes room for, one it refuses, one it
            // drops unanswered, and one it keeps unanswered, which ends with the link.
            for bytes in [4 << 20, 6 << 20, 7 << 20, 8 << 20] {
                let needed = std::collections::BTreeMap::from([([2; 16], bytes)]);
                outcomes_tx.send(asks.ask(needed)).expect("the test reads");
            }
            upstream.close();
        });

        let (held_tx, held_rx) = crossbeam_channel::unbounded();
        remote.on_room_ask(move |ask| {
            let bytes = ask.needed[&[2; 16]];
            if bytes == 4 << 20 {
                ask.answer(Ok(()));
            } else if bytes == 6 << 20 {
                ask.answer(Err("device 02 still lacks 2097152 bytes".to_owned()));
            } else if bytes == 7 << 20 {
                drop(ask);
            } else {
                held_tx.send(ask).expect("the test keeps the ask");
            }
        });
        go_tx.send(()).expect("the peer asks");

        assert_eq!(
            outcomes_rx.recv_timeout(LONG).expect("the first answer"),
            Ok(())
        );
        let refused = outcomes_rx
            .recv_timeout(LONG)
            .expect("the second answer")
            .expect_err("the second ask is refused");
        assert!(refused.contains("still lacks 2097152 bytes"), "{refused}");
        let dropped = outcomes_rx
            .recv_timeout(LONG)
            .expect("the third answer")
            .expect_err("an ask dropped unanswered is refused");
        assert!(
            dropped.contains("ended before it made the room"),
            "{dropped}"
        );
        let held = held_rx.recv_timeout(LONG).expect("the fourth ask");
        assert_eq!(
            held.needed,
            std::collections::BTreeMap::from([([2; 16], 8 << 20)])
        );

        // The link ends with the fourth ask awaited: the asker's wait ends with it.
        remote.close();
        let ended = outcomes_rx
            .recv_timeout(LONG)
            .expect("the awaited ask ends with the link")
            .expect_err("an ask the link ended is not made");
        assert!(!ended.is_empty());
        drop(held);
        peer.join().expect("the peer");
    }

    #[test]
    fn a_peer_runs_the_data_plane_s_operations_in_the_order_they_arrived() {
        let (liveness, _called) = liveness();
        let (peer_liveness, peer_called) = self::liveness();
        let operated_log: Arc<Mutex<Vec<DataOperation>>> = Arc::default();

        let log = Arc::clone(&operated_log);
        let (remote, peer) = linked(1, 3, liveness, move |channel| {
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            let operate: Operate = Arc::new(move |_, operation| {
                lock(&log).push(operation.clone());
                match operation {
                    DataOperation::AwaitModules { generation } => {
                        Ok(OperatedReply::Bool(generation % 2 == 1))
                    }
                    DataOperation::GrowStepPages { .. } => Err(MainProcessResponseError::fatal(
                        "partial VMM unmap divergence on peer",
                    )),
                    _ => Err(MainProcessResponseError::non_fatal(
                        "this peer refuses the operation",
                    )),
                }
            });
            let upstream = Upstream::serve(
                channel,
                Arc::new(route),
                Arc::clone(&peer_liveness),
                operate,
                PeerCancelHooks::default(),
            )
            .expect("the peer serves");

            // The scheduler node's orderly close ends the epoch here too: it is no loss.
            peer_called.recv_timeout(LONG).expect("the close is told");
            assert!(peer_liveness.closed());
            assert_eq!(peer_liveness.lost(), None);
            upstream.close();
        });

        let sent = [
            DataOperation::AwaitModules { generation: 3 },
            DataOperation::Sleep,
            DataOperation::AwaitModules { generation: 1 },
            DataOperation::AwaitModules { generation: 2 },
            DataOperation::GrowStepPages { max_chunks: None },
        ];
        let responses: Vec<PendingResponse> = sent
            .iter()
            .map(|operation| {
                remote
                    .operate(operation.clone())
                    .expect("the operation is sent")
            })
            .collect();

        // Each reply comes back under its own request, preserving fatal vs non-fatal errors.
        let results: Vec<Result<OperatedReply>> = responses
            .iter()
            .map(|response| operated(1, response))
            .collect();
        assert_eq!(results[0].as_ref().unwrap(), &OperatedReply::Bool(true));
        let non_fatal = results[1].as_ref().unwrap_err();
        assert!(non_fatal.to_string().contains("refuses"), "{non_fatal}");
        assert!(!non_fatal.is_partial_unmap());
        assert_eq!(results[2].as_ref().unwrap(), &OperatedReply::Bool(true));
        assert_eq!(results[3].as_ref().unwrap(), &OperatedReply::Bool(false));
        let fatal = results[4].as_ref().unwrap_err();
        assert!(
            fatal.is_partial_unmap(),
            "fatal peer error must propagate as Error::Fatal / is_partial_unmap: {fatal}"
        );
        assert_eq!(*lock(&operated_log), sent);

        remote.close();
        peer.join().expect("the peer");
    }

    /// A mapping of step-page chunks, which waits for the Storage Server's answer to an exact
    /// demand, runs apart on the peer: the operations that arrive after it are answered while it
    /// still waits, and its own answer comes once it ends.
    #[test]
    fn a_peer_answers_later_operations_while_a_step_chunk_mapping_waits() {
        let (liveness, _called) = liveness();
        let (peer_liveness, peer_called) = self::liveness();
        let (release, released) = crossbeam_channel::bounded::<()>(1);

        let (remote, peer) = linked(1, 3, liveness, move |channel| {
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            let operate: Operate = Arc::new(move |_, operation| match operation {
                DataOperation::MapStepChunks { .. } => {
                    released.recv_timeout(LONG).expect("the mapping is let go");
                    Ok(OperatedReply::Unit)
                }
                DataOperation::AwaitModules { generation } => {
                    Ok(OperatedReply::Bool(generation % 2 == 1))
                }
                _ => Err(MainProcessResponseError::non_fatal(
                    "this peer refuses the operation",
                )),
            });
            let upstream = Upstream::serve(
                channel,
                Arc::new(route),
                Arc::clone(&peer_liveness),
                operate,
                PeerCancelHooks::default(),
            )
            .expect("the peer serves");
            peer_called.recv_timeout(LONG).expect("the close is told");
            upstream.close();
        });

        let mapping = remote
            .operate(DataOperation::MapStepChunks {
                groups: vec![storage::runtime::GroupId(0)],
                chunks: vec![3],
            })
            .expect("the mapping is sent");
        let later = remote
            .operate(DataOperation::AwaitModules { generation: 1 })
            .expect("the later operation is sent");
        assert_eq!(
            operated(1, &later).expect("answered while the mapping waits"),
            OperatedReply::Bool(true)
        );
        release.send(()).expect("the mapping waits");
        assert_eq!(
            operated(1, &mapping).expect("the mapping is answered"),
            OperatedReply::Unit
        );

        remote.close();
        peer.join().expect("the peer");
    }

    #[test]
    fn a_closed_peer_fails_its_submissions_and_is_lost() {
        let (liveness, called) = liveness();

        let (remote, peer) = linked(1, 3, Arc::clone(&liveness), |mut channel| {
            // Read the one submission, then go away without responding.
            next_request(&mut channel);
            channel.shutdown();
        });

        let watermark = Watermark::new(GROUP, 1, Vec::new());
        let submit = || MainProcessRequest::submit(1, false, batch(1));
        let submission = remote
            .send(submit(), Some((&watermark, 0)))
            .expect("the batch is sent");
        assert!(matches!(submission.wait(), Status::Failed(_)));
        peer.join().expect("the peer");

        // The close is the peer's death signal: the link calls the control thread's callback,
        // once, with the reason recorded.
        assert!(
            called.recv_timeout(LONG).is_ok(),
            "the lost link did not call the control thread's callback"
        );
        assert!(liveness.lost().is_some());
        assert!(!liveness.closed());
        assert!(remote.send(submit(), Some((&watermark, 0))).is_err());

        // Nothing the peer ran is counted as ended.
        assert_eq!(watermark.completed(), 0);
    }

    /// The scheduler node's orderly end returns only once the peer closed its connection: the
    /// scheduler node's exit, which ends the epoch's processes on every host, comes after every
    /// peer's close.
    #[test]
    fn the_scheduler_node_ends_after_the_peer_closed_its_connection() {
        let (liveness, _called) = liveness();
        let closed = Arc::new(AtomicBool::new(false));
        let (got_close_tx, got_close_rx) = crossbeam_channel::bounded::<()>(1);
        let (release_peer_tx, release_peer_rx) = crossbeam_channel::bounded::<()>(1);

        let peer_closed = Arc::clone(&closed);
        let (remote, peer) = linked(1, 3, liveness, move |mut channel| {
            let (_, request) = next_request(&mut channel);
            assert!(matches!(request, MainProcessRequest::Close));

            // Signal that `Close` arrived and wait for the test harness to verify `end_epoch`
            // blocks until this peer shuts down its connection.
            let _ = got_close_tx.send(());
            let _ = release_peer_rx.recv_timeout(LONG);
            peer_closed.store(true, Ordering::Release);
            channel.shutdown();
        });

        let (done_tx, done_rx) = crossbeam_channel::bounded::<()>(1);
        let closing = std::thread::spawn(move || {
            remote.end_epoch(LONG);
            remote.close();
            let _ = done_tx.send(());
        });

        got_close_rx
            .recv_timeout(LONG)
            .expect("peer received Close");
        assert!(
            done_rx.try_recv().is_err(),
            "end_epoch must not return before the peer closes its connection"
        );
        let _ = release_peer_tx.send(());
        done_rx
            .recv_timeout(LONG)
            .expect("end_epoch returns once peer closes");
        closing.join().expect("closing thread");
        assert!(
            closed.load(Ordering::Acquire),
            "the scheduler node's close returned before the peer closed its connection"
        );
        peer.join().expect("the peer");
    }

    /// A peer that does not close its connection holds the scheduler node's end up only for the
    /// bound its close was given.
    #[test]
    fn the_scheduler_node_waits_for_a_peer_that_does_not_close_within_its_bound() {
        let (liveness, _called) = liveness();
        let (release, released) = crossbeam_channel::bounded::<()>(1);
        let bound = Duration::from_millis(50);

        let (remote, peer) = linked(1, 3, Arc::clone(&liveness), move |mut channel| {
            let (_, request) = next_request(&mut channel);
            assert!(matches!(request, MainProcessRequest::Close));
            let _ = released.recv_timeout(LONG);
        });

        let started = Instant::now();
        remote.end_epoch(bound);
        remote.close();
        let waited = started.elapsed();
        assert!(waited >= bound, "the close waited {waited:?}");
        assert!(waited < LONG, "the close waited {waited:?}");
        // The bound passing is the scheduler node's own end, no loss of the peer.
        assert_eq!(liveness.lost(), None);

        let _ = release.send(());
        peer.join().expect("the peer");
    }

    /// A peer keeps the connection the scheduler node closed in order once its link's threads
    /// ended, and closes it when it drops its side, the last step of its close.
    #[test]
    fn a_peer_closes_the_connection_the_scheduler_node_closed_at_the_end_of_its_close() {
        let (listener, address) = listener();
        let (peer_liveness, peer_called) = self::liveness();

        let peer = std::thread::spawn(move || {
            let channel = register(&address, 1, 3, LONG).expect("the peer registers");
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            Upstream::serve_jobs(channel, Arc::new(route), Arc::clone(&peer_liveness))
                .expect("the peer serves")
        });
        let (_, mut channel) = accept(&listener, 1, 3, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        let upstream = peer.join().expect("the peer");

        channel
            .deliver(&ToPeer {
                id: 1,
                request: MainProcessRequest::close(),
            })
            .expect("the close is sent");
        peer_called.recv_timeout(LONG).expect("the close is told");
        upstream.close();

        // Phase 1: the peer acknowledges `Close` immediately with `CloseAck`, then stops its
        // link threads while keeping the TCP connection open until `upstream` drops.
        let ack = channel
            .recv::<FromPeer>(LONG)
            .expect("the peer replies CloseAck")
            .expect("CloseAck frame arrives");
        assert_eq!(ack.id, 1);
        assert!(matches!(ack.response, MainProcessResponse::CloseAck));

        let read = channel.recv::<FromPeer>(Duration::from_millis(50));
        assert!(
            matches!(read, Ok(None)),
            "the peer closed its connection before its close ended: {:?}",
            read.map(|frame| frame.map(|frame| frame.id))
        );

        drop(upstream);
        assert!(
            channel.recv::<FromPeer>(LONG).is_err(),
            "the peer's connection stayed open after its close"
        );
    }

    /// Unsolicited peer reclaim notifications travel from `Upstream::reclaim_notifier` to
    /// `Remote::on_reclaim` — buffering signals that arrive before attachment and delivering
    /// subsequent signals live without interfering with solicited `DataOperation` RPCs.
    #[test]
    fn peer_reclaim_signals_buffer_before_attach_and_deliver_live_beside_operations() {
        let (listener, address) = listener();
        let (head_liveness, _) = self::liveness();
        let (peer_liveness, _) = self::liveness();

        let peer = std::thread::spawn(move || {
            let channel = register(&address, 4, 7, LONG).expect("the peer registers");
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            let operate: Operate = Arc::new(|_, op| match op {
                DataOperation::ReportReclaimed { .. } => Ok(OperatedReply::Unit),
                other => Err(MainProcessResponseError::non_fatal(format!(
                    "unexpected op {other:?}"
                ))),
            });
            Upstream::serve(
                channel,
                Arc::new(route),
                peer_liveness,
                operate,
                PeerCancelHooks::default(),
            )
            .expect("the peer serves")
        });

        let (accepted, channel) = accept(&listener, 1, 7, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        assert_eq!(accepted, 4);
        let remote = Remote::spawn(accepted, channel, head_liveness).expect("the remote");
        let upstream = peer.join().expect("the peer");

        let gpu = [0xA4_u8; 16];
        let notify = upstream.reclaim_notifier();

        // Emit one signal BEFORE `on_reclaim` is attached; it must be buffered, not dropped.
        notify(PeerReclaim::Reclaim {
            gpu,
            bytes: 4 << 30,
        });
        // Run a solicited operation over the same link so we know the peer frame has been processed.
        let reply = remote
            .operate(DataOperation::ReportReclaimed {
                gpu,
                exhausted: false,
            })
            .expect("operate");
        assert!(matches!(
            super::super::peers::operated(accepted, &reply).expect("operated"),
            OperatedReply::Unit
        ));

        let (tx, rx) = crossbeam_channel::unbounded();
        remote.on_reclaim(move |sig| {
            let _ = tx.send(sig);
        });
        assert_eq!(
            rx.recv_timeout(LONG).expect("buffered reclaim"),
            PeerReclaim::Reclaim {
                gpu,
                bytes: 4 << 30,
            }
        );

        // Subsequent signals deliver live once attached.
        notify(PeerReclaim::LiftReclaim { gpu });
        assert_eq!(
            rx.recv_timeout(LONG).expect("live lift"),
            PeerReclaim::LiftReclaim { gpu }
        );

        remote.close();
        upstream.close();
    }

    #[test]
    fn upstream_orderly_close_notifies_remote_before_socket_shutdown() {
        let (listener, address) = listener();
        let (peer_liveness, _) = self::liveness();
        let (head_liveness, head_woke) = self::liveness();

        let peer = std::thread::spawn(move || {
            let channel = register(&address, 4, 8, LONG).expect("the peer registers");
            let route = Route::new(Vec::new(), Vec::new(), Vec::new()).expect("a route");
            Upstream::serve_jobs(channel, Arc::new(route), peer_liveness).expect("the peer serves")
        });

        let (accepted, channel) = accept(&listener, 1, 8, LONG)
            .expect("the peer registers")
            .pop()
            .expect("one peer");
        let remote = Remote::spawn(accepted, channel, Arc::clone(&head_liveness)).expect("remote");
        let upstream = peer.join().expect("the peer");

        // Peer closes in order BEFORE scheduler node calls `Remote::close()` (cross-host
        // `StopEpoch` skew): `Upstream::close()` sends `MainProcessResponse::Closing` first, so
        // the scheduler node classifies the disconnect as orderly peer close rather than a crash.
        upstream.close();

        head_woke
            .recv_timeout(LONG)
            .expect("remote wakes on peer Closing");
        assert!(head_liveness.lost().is_some());
        assert!(head_liveness.peer_closed_in_order());

        remote.close();
    }
    /// Verifies every startup cancellation and disconnect path across `peers::session` and
    /// `peers::accept`:
    /// 1. Leader `Remote::abort_start(reason)` delivers `CancelStart` and wakes `peers::session`
    ///    immediately with the leader's reason;
    /// 2. Leader TCP disconnect wakes `peers::session` immediately;
    /// 3. Local `CancelSignal::trigger()` interrupts `peers::session` even while the leader keeps
    ///    the socket silently open;
    /// 4. When `peers::accept` is cancelled after accepting peer 1 while waiting for peer 2,
    ///    `accept` sends `CancelStart` to peer 1 so peer 1's `peers::session` wakes immediately.
    #[test]
    fn peers_session_and_accept_abort_on_cancel_start_disconnect_and_cancel_signal() {
        use crate::process::control::host::{CancelSignal, EpochContext};

        // 1. `Remote::abort_start` delivers `CancelStart { reason }` to `peers::session`.
        {
            let (listener, address) = listener();
            let (head_liveness, _) = self::liveness();
            let (peer_done_tx, peer_done_rx) = crossbeam_channel::bounded(1);
            let peer = std::thread::spawn(move || {
                let mut channel = register(&address, 1, 10, LONG).expect("peer registers");
                let cancel = CancelSignal::new().expect("cancel signal");
                let res = session(&mut channel, Some(&cancel));
                let _ = peer_done_tx.send(res);
            });
            let (rank, channel) = accept(&listener, 1, 10, LONG)
                .expect("leader accepts")
                .pop()
                .expect("one peer");
            let remote = Remote::spawn(rank, channel, head_liveness).expect("spawn remote");
            remote.abort_start("leader OOM during weight load");
            let err = peer_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("peers::session must wake immediately on CancelStart")
                .expect_err("CancelStart must fail peers::session");
            assert!(
                err.to_string().contains("leader OOM during weight load"),
                "{err}"
            );
            peer.join().unwrap();
        }

        // 2. Leader TCP disconnect wakes `peers::session` immediately.
        {
            let (listener, address) = listener();
            let (peer_done_tx, peer_done_rx) = crossbeam_channel::bounded(1);
            let peer = std::thread::spawn(move || {
                let mut channel = register(&address, 2, 11, LONG).expect("peer registers");
                let cancel = CancelSignal::new().expect("cancel signal");
                let res = session(&mut channel, Some(&cancel));
                let _ = peer_done_tx.send(res);
            });
            let accepted = accept(&listener, 1, 11, LONG).expect("leader accepts");
            drop(accepted);
            let err = peer_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("peers::session must wake immediately on disconnect")
                .expect_err("disconnect must fail peers::session");
            assert!(!err.to_string().is_empty());
            peer.join().unwrap();
        }

        // 3. Local `CancelSignal::trigger()` interrupts `peers::session` while leader stays silent.
        {
            let (listener, address) = listener();
            let cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
            let peer_cancel = Arc::clone(&cancel);
            let (registered_tx, registered_rx) = crossbeam_channel::bounded(1);
            let (peer_done_tx, peer_done_rx) = crossbeam_channel::bounded(1);
            let peer = std::thread::spawn(move || {
                let mut channel = register(&address, 3, 12, LONG).expect("peer registers");
                let _ = registered_tx.send(());
                let res = session(&mut channel, Some(peer_cancel.as_ref()));
                let _ = peer_done_tx.send(res);
            });
            let _held = accept(&listener, 1, 12, LONG).expect("leader accepts");
            registered_rx.recv_timeout(LONG).unwrap();
            cancel.trigger();
            let err = peer_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("peers::session must wake immediately on CancelSignal")
                .expect_err("CancelSignal must fail peers::session");
            assert!(err.to_string().contains("cancelled"), "{err}");
            peer.join().unwrap();
        }

        // 4. `accept` aborted after peer 1 joins notifies peer 1 with `CancelStart`.
        {
            let (listener, address) = listener();
            let accept_cancel = Arc::new(CancelSignal::new().expect("cancel signal"));
            let (peer1_registered_tx, peer1_registered_rx) = crossbeam_channel::bounded(1);
            let (peer1_done_tx, peer1_done_rx) = crossbeam_channel::bounded(1);
            let (accept_done_tx, accept_done_rx) = crossbeam_channel::bounded(1);

            let leader_cancel = Arc::clone(&accept_cancel);
            let leader = std::thread::spawn(move || {
                let mut ctx = EpochContext::default();
                ctx.cancel = Some(leader_cancel);
                let _guard = ctx.enter();
                let res = accept(&listener, 2, 13, Duration::from_secs(30));
                let _ = accept_done_tx.send(res.map(|v| v.len()));
            });

            let peer1 = std::thread::spawn(move || {
                let mut channel = register(&address, 4, 13, LONG).expect("peer 1 registers");
                let _ = peer1_registered_tx.send(());
                let res = session(&mut channel, None);
                let _ = peer1_done_tx.send(res);
            });

            peer1_registered_rx.recv_timeout(LONG).unwrap();
            accept_cancel.trigger();

            let accept_err = accept_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("accept must exit immediately when cancelled")
                .expect_err("cancelled accept must fail");
            assert!(accept_err.to_string().contains("cancelled"), "{accept_err}");

            let peer1_err = peer1_done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("peer 1 waiting in session must wake when accept aborts")
                .expect_err("aborted peer 1 session must fail");
            assert!(
                peer1_err.to_string().contains("aborted")
                    || peer1_err.to_string().contains("cancelled"),
                "{peer1_err}"
            );

            leader.join().unwrap();
            peer1.join().unwrap();
        }
    }
}
