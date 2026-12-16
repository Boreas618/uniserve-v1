//! The server's side of a KV migration import (`storage::runtime::Request::Import`): the spans
//! from a lender's blocks into the importing owner's, which a copy manifest of the two replicas'
//! layouts states (`arena`: other tensor-parallel degrees, block sizes or cache element types),
//! run as one pool task.
//!
//! - **A lender of this host** lends in this host's pool: its ranks' places are this server's,
//!   and the pool holds the blocks the task reads. A read and a push are the same copy here.
//! - **A lender of another host** is borrowed from its Storage Server
//!   ([`storage::protocol::Request::Borrow`]) over a persistent multiplexed peer connection
//!   ([`PeerBorrowPool`]), which keeps the connection, and with it every active borrow on that
//!   connection generation, until each task's parts ended, then returns each lend
//!   ([`storage::protocol::Request::Return`]) on the same connection. A successful import ends
//!   well only once the lender acknowledged the return on that same connection generation: a
//!   borrow whose connection failed meanwhile may have been revoked there and its blocks given
//!   again while the import read them. A read runs on the Transfer Server of each destination's
//!   host, which READs the lender's units; a push runs on the lender's host, whose Transfer
//!   Server WRITEs them into this host's units, which it reaches at the address the connection
//!   leaves this host from.
//!
//! Every import of a lend ends its lend once its task's parts ended, whatever its result: a lend
//! of this host by the pool ([`crate::buffer_pool::BufferPool::give_back`]) once the pool took
//! the task's end, one of another host by the helper's return before it. An import that reads a
//! running owner of this host's shared blocks (`ImportWork::lent` false, an update's pre-copy)
//! ends no lend.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::os::fd::{AsFd as _, AsRawFd as _, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, poll};
use rustix::pipe::{PipeFlags, pipe_with};
use rustix::time::Timespec;
use storage::Location;
use storage::client::Wait;
use storage::protocol::{
    ArenaClass, Bandwidths, ClientMessage, Event, Lent, LentRank, LinkEnd, Priority, Region,
    Request, Response, Role, ServerMessage, Span,
};
use storage::runtime::{Lender, OwnerId, TransportCode};
use storage::{Client, Result};

use super::arena;
use super::hosts::{self, Here};
use super::placement::Rank;
use super::polling::{Notice, Notifier};
use super::{CopyCosts, Dispatch, PoolTask, Running, Session, Sessions};
use crate::ClientId;
use crate::Secrets;
use crate::buffer_pool::{ImportWork, NamedPage};
use crate::server::{Handling, invalid, resource};

/// Why the main loop tells the persistent peer borrow channel to return a remote lend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::server::sessions) enum BorrowRelease {
    /// Every part of the active import succeeded; return the lend on the same TCP connection
    /// generation that opened the borrow and deliver `Notice::Returned` so the task completes
    /// only once the lender confirms the borrow stood throughout the copy.
    Complete,
    /// The import already failed/cancelled or every lost remote part of a quarantined import
    /// proved stopped via `ConfirmStopped`; return the lend cleanly on the persistent channel
    /// without emitting `Notice::Returned`.
    Reclaimed,
}

/// Handle releasing one remote borrow held on a persistent [`PeerBorrowPool`] channel.
pub(in crate::server::sessions) struct BorrowHandle {
    number: u64,
    session: u32,
    owner: u64,
    tx: mpsc::Sender<PeerBorrowCommand>,
    wake: Arc<OwnedFd>,
}

impl BorrowHandle {
    /// Queues `Request::Return` for this borrow on its persistent peer channel.
    pub(in crate::server::sessions) fn release(self, reason: BorrowRelease) {
        let _ = self.tx.send(PeerBorrowCommand::Release {
            number: self.number,
            session: self.session,
            owner: self.owner,
            reason,
        });
        let _ = rustix::io::write(&*self.wake, b"x");
    }
}

enum PeerBorrowCommand {
    Borrow {
        number: u64,
        work: ImportWork,
    },
    Release {
        number: u64,
        session: u32,
        owner: u64,
        reason: BorrowRelease,
    },
    ReturnStanding {
        number: u64,
        session: u32,
        owner: u64,
    },
}

/// Persistent per-`(endpoint, deployment)` multiplexed TCP peer borrow channels owned by
/// [`Sessions`].
///
/// Reuses one long-lived, non-blocking, request-ID-multiplexed peer Storage Server connection
/// per remote `(endpoint, deployment)` across all concurrent cross-host `Request::Borrow` and
/// `Request::Return` RPCs, eliminating per-handoff OS thread creation, TCP handshakes, and
/// peer-secret authentication while preserving strict connection-generation proof that each
/// borrow stood until its copy completed.
#[derive(Default)]
pub(in crate::server::sessions) struct PeerBorrowPool {
    channels: BTreeMap<(String, String), PeerBorrowChannel>,
}

impl PeerBorrowPool {
    fn channel(
        &mut self,
        endpoint: &str,
        deployment: &str,
        notifier: &Notifier,
        secrets: &Secrets,
    ) -> io::Result<&PeerBorrowChannel> {
        let key = (endpoint.to_owned(), deployment.to_owned());
        let needs_spawn = self
            .channels
            .get(&key)
            .is_none_or(|channel| !channel.is_alive());
        if needs_spawn {
            let channel = PeerBorrowChannel::spawn(
                endpoint.to_owned(),
                deployment.to_owned(),
                notifier.clone(),
                secrets.clone(),
            )?;
            self.channels.insert(key.clone(), channel);
        }
        #[expect(
            clippy::expect_used,
            reason = "key was just verified live or freshly inserted above"
        )]
        Ok(self
            .channels
            .get(&key)
            .expect("peer borrow channel present"))
    }

    /// Submits a remote `Request::Borrow` for import `number` on the persistent multiplexed
    /// channel to `(endpoint, deployment)` and returns its [`BorrowHandle`].
    pub(super) fn borrow(
        &mut self,
        (notifier, secrets): (&Notifier, &Secrets),
        number: u64,
        (endpoint, deployment): (&str, &str),
        work: ImportWork,
    ) -> io::Result<BorrowHandle> {
        let (session, owner) = (work.lender.session, work.lender.owner.0);
        let channel = self.channel(endpoint, deployment, notifier, secrets)?;
        let handle = BorrowHandle {
            number,
            session,
            owner,
            tx: channel.tx.clone(),
            wake: Arc::clone(&channel.wake),
        };
        channel.send(PeerBorrowCommand::Borrow { number, work })?;
        Ok(handle)
    }

    /// Submits a zero-page `Request::Return` for a remote standing lend on the persistent
    /// multiplexed channel to `(endpoint, deployment)`.
    pub(super) fn return_standing(
        &mut self,
        (notifier, secrets): (&Notifier, &Secrets),
        number: u64,
        (endpoint, deployment): (&str, &str),
        (session, owner): (u32, u64),
    ) -> io::Result<()> {
        let channel = self.channel(endpoint, deployment, notifier, secrets)?;
        channel.send(PeerBorrowCommand::ReturnStanding {
            number,
            session,
            owner,
        })
    }
}

struct PeerBorrowChannel {
    tx: mpsc::Sender<PeerBorrowCommand>,
    wake: Arc<OwnedFd>,
    closing: Arc<AtomicBool>,
    stop: hosts::Stop,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PeerBorrowChannel {
    fn spawn(
        endpoint: String,
        deployment: String,
        notifier: Notifier,
        secrets: Secrets,
    ) -> io::Result<Self> {
        let (wake_reader, wake_writer) =
            pipe_with(PipeFlags::CLOEXEC | PipeFlags::NONBLOCK).map_err(io::Error::from)?;
        let wake = Arc::new(wake_writer);
        let closing = Arc::new(AtomicBool::new(false));
        let (stop, stopped) = hosts::Stop::new()?;
        let (tx, rx) = mpsc::channel();
        let thread_closing = Arc::clone(&closing);
        let handle = std::thread::Builder::new()
            .name("lend-peer-borrow".into())
            .spawn(move || {
                run_peer_borrow_channel(
                    endpoint,
                    deployment,
                    notifier,
                    secrets,
                    rx,
                    wake_reader,
                    stopped,
                    thread_closing,
                );
            })?;
        Ok(Self {
            tx,
            wake,
            closing,
            stop,
            handle: Some(handle),
        })
    }

    fn is_alive(&self) -> bool {
        self.handle
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }

    fn send(&self, command: PeerBorrowCommand) -> io::Result<()> {
        self.tx.send(command).map_err(|_| {
            io::Error::new(io::ErrorKind::BrokenPipe, "peer borrow channel stopped")
        })?;
        let _ = rustix::io::write(&*self.wake, b"x");
        Ok(())
    }
}

impl Drop for PeerBorrowChannel {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Release);
        self.stop.stop();
        let _ = rustix::io::write(&*self.wake, b"x");
        if let Some(handle) = self.handle.take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

/// Receiver-side state for one active cross-host streaming follow (`Request::Import { follow: true }`),
/// opened ONCE by [`Sessions::start_follow_remote`] via `Request::Follow` and held until
/// `Output::StopFollowRemote` (after any in-flight batch transfer finishes).
pub(super) struct RemoteFollowState {
    endpoint: String,
    /// This host's endpoint as the lender's server sees it, captured at `Response::Following` and
    /// reused when [`Event::FollowBatch`] delivers refreshed lender `ranks`.
    here: Option<String>,
    /// Lender's ranks by region and part, initialized from `Response::Following` and refreshed on
    /// any [`Event::FollowBatch`] carrying updated `ranks`.
    source: Sources,
    /// Cumulative committed pages announced by `Response::Following` and `Event::FollowBatch`,
    /// indexed by `(class, position)`.
    pages: BTreeMap<(u8, u32), Vec<NamedPage>>,
    /// Pipe stopping the single long-lived follow helper so it calls `Request::Return` once.
    stop: hosts::Stop,
    /// Set when `Output::StopFollowRemote` arrived while a batch transfer for this follow task
    /// was still in flight; released in `end_pool_parts` once the transfer finishes.
    pub(super) stop_requested: bool,
}

impl RemoteFollowState {
    /// The request positions one lent block of class `class` holds, as the lender's layout
    /// states it ([`class_positions`]).
    fn positions(&self, class: u8) -> u32 {
        class_positions(self.source.values().flat_map(BTreeMap::values), class)
    }

    /// Caches the lent blocks the stream announced, `(class, position, pages)`, and gives the
    /// pool's view of them: each block's class and position with the request positions one lent
    /// block of its class holds ([`crate::buffer_pool::BufferPool::follow_remote_batch`]).
    fn announced(&mut self, pages: Vec<(u8, u32, Vec<NamedPage>)>) -> Vec<(u8, u32, u32)> {
        let mut positions: BTreeMap<u8, u32> = BTreeMap::new();
        let mut blocks = Vec::with_capacity(pages.len());
        for (class, position, named) in pages {
            self.pages.insert((class, position), named);
            let lent = match positions.get(&class) {
                Some(&lent) => lent,
                None => {
                    let lent = self.positions(class);
                    positions.insert(class, lent);
                    lent
                }
            };
            blocks.push((class, position, lent));
        }
        blocks
    }

    pub(super) fn stop(self) {
        self.stop.stop();
    }

    pub(super) fn into_stop(self) -> hosts::Stop {
        self.stop
    }
}

/// The spans of an import, by the host whose Transfer Server runs them (`None` for this one).
pub(super) type Tasks = BTreeMap<Option<String>, Vec<(Span, Here)>>;

/// The lender's ranks of each region its lent blocks lie in, by part.
type Sources = BTreeMap<String, arena::RankMap>;

/// One block of an import.
struct ImportPage {
    class: u8,
    /// The block's position in its class's table.
    position: u32,
    /// The lent blocks it reads, each with its position in the lender's table.
    reads: Vec<(u32, Vec<NamedPage>)>,
    /// The importing owner's pages of the block.
    destination: Vec<NamedPage>,
}

/// Owned input of the copies into one importing region, extracted on the main loop via cheap
/// `Arc<Rank>` clones for copy-manifest planning on the import planner's thread ([`Planner`]):
/// the lender's ranks of every region the pages' lent blocks lie in, and the importer's ranks of
/// the region.
pub(super) struct PlanRegion {
    to_region: String,
    from: arena::Lender,
    to_ranks: arena::RankMap,
    pages: Vec<ImportPage>,
}

/// Complete owned planning input sent from the main loop to the import planner's thread
/// ([`Planner::plan`]).
pub(super) struct PlanInput {
    regions: Vec<PlanRegion>,
    transport: TransportCode,
    calibration: Arc<CopyCosts>,
}

/// Worker pool that computes the copy manifests of imports ([`compute_import_tasks`]) in parallel.
///
/// Each manifest is computed from an owned snapshot of the two layouts and the import's pages
/// ([`PlanInput`]) and a thread-local cache of per-class copy templates that only planning reads
/// and writes: it touches no buffer pool and no state of the main loop. Running across
/// `available_parallelism().isqrt()` worker threads keeps planning off both the main loop and the
/// buffer-pool thread while preventing 64-request layout switches from serializing behind one core.
pub(super) struct Planner {
    inputs: Option<mpsc::Sender<(u64, PlanInput)>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Planner {
    /// Starts the worker pool, delivering planned results through `notifier`.
    ///
    /// # Errors
    ///
    /// Fails when a worker thread cannot be spawned.
    pub(super) fn start(notifier: Notifier) -> io::Result<Self> {
        let (inputs, waiting) = mpsc::channel::<(u64, PlanInput)>();
        let shared = Arc::new(Mutex::new(waiting));
        let workers =
            std::thread::available_parallelism().map_or(1, |cpus| cpus.get().isqrt().max(1));
        let mut threads = Vec::with_capacity(workers);
        for index in 0..workers {
            let shared = Arc::clone(&shared);
            let notifier = notifier.clone();
            let thread = std::thread::Builder::new()
                .name(format!("import-planner-{index}"))
                .spawn(move || {
                    let mut templates = arena::TemplateCache::new();
                    loop {
                        let next = {
                            let guard = shared
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.recv()
                        };
                        let Ok((number, input)) = next else {
                            break;
                        };
                        let started = Instant::now();
                        let result = compute_import_tasks(&input, &mut templates);
                        let elapsed = started.elapsed();
                        notifier.send(Notice::ImportPlanned {
                            number,
                            elapsed,
                            result,
                        });
                    }
                })?;
            threads.push(thread);
        }
        Ok(Self {
            inputs: Some(inputs),
            threads,
        })
    }

    /// Plans the import `number` from `input`; its result arrives as [`Notice::ImportPlanned`].
    pub(super) fn plan(&self, number: u64, input: PlanInput) {
        if let Some(inputs) = &self.inputs {
            let _ = inputs.send((number, input));
        }
    }
}

impl Drop for Planner {
    fn drop(&mut self) {
        // Workers exit once the sender closes and every already-queued plan has been drained.
        self.inputs = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Main-loop metadata for an import that is either waiting for peer calibration measurement or
/// currently being planned on the import planner's thread.
pub(super) struct PendingImportPlan {
    session: Session,
    task: PoolTask,
    work: ImportWork,
    priority: Priority,
    local_heads: Option<(ClientId, ClientId)>,
    /// Present while waiting for one or more peer Storage Servers to report their real measured
    /// [`storage::protocol::TransferListing`]; `None` once dispatched to the import planner.
    waiting: Option<WaitingCalibration>,
}

impl PendingImportPlan {
    /// Whether this import is still waiting on remote peer calibration before entering the
    /// import planner's thread.
    pub(super) fn is_waiting_calibration(&self) -> bool {
        self.waiting.is_some()
    }
}

struct WaitingCalibration {
    regions: Vec<PlanRegion>,
    transport: TransportCode,
    local_calibration: Arc<CopyCosts>,
    remote_endpoints: BTreeSet<String>,
    remaining_endpoints: BTreeSet<String>,
    error: Option<String>,
}

/// When the stages of one import ended, from its start ([`Sessions::start_import`]): the
/// borrow of the lend of another host, the plan of its spans, their submission to the Transfer
/// Servers (this host's, which registers the storage it has not registered yet with the
/// transport before it copies, and the helpers of other hosts), the end of every part's copies,
/// and the task's end (after the lender of another host acknowledged the lend's return). The
/// import's logs state them in milliseconds; nothing decides by them.
#[derive(Debug)]
pub(super) struct ImportClock {
    started: Instant,
    /// When the helper borrowed the lend of another host; `None` for a lend of this host.
    borrowed: Option<Duration>,
    /// How long the plan of the import's spans took.
    planned: Option<Duration>,
    /// The spans planned.
    spans: usize,
    /// What the planned copies cost.
    cost: Cost,
    /// When the spans were submitted.
    submitted: Option<Duration>,
    /// When every part's copies ended.
    copied: Option<Duration>,
}

/// What an import's copies cost, summed over its pairs of regions ([`arena::Plan`]).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cost {
    /// The bytes the copies move.
    moved: u64,
    /// The fewest bytes any copies could move.
    minimum: u64,
    /// The seconds the copies take at least at the calibrated rates.
    bound: f64,
}

/// `duration` in whole milliseconds; `None` for a stage that did not take place.
fn ms(duration: Option<Duration>) -> Option<u64> {
    duration.map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
}

impl ImportClock {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            borrowed: None,
            planned: None,
            spans: 0,
            cost: Cost::default(),
            submitted: None,
            copied: None,
        }
    }

    /// The helper borrowed the lend of another host.
    fn mark_borrowed(&mut self) {
        self.borrowed = Some(self.started.elapsed());
    }

    /// The import's spans were planned in `duration`, their copies costing `cost`.
    fn mark_planned(&mut self, duration: Duration, spans: usize, cost: Cost) {
        self.planned = Some(duration);
        self.spans = spans;
        self.cost = cost;
    }

    /// The spans were submitted: logs the stages so far of the import `number` of
    /// `deployment`.
    pub(super) fn submitted(&mut self, deployment: &str, number: u64) {
        self.submitted = Some(self.started.elapsed());
        tracing::info!(
            deployment,
            import = number,
            spans = self.spans,
            borrowed_ms = ms(self.borrowed),
            plan_ms = ms(self.planned),
            submitted_ms = ms(self.submitted),
            "a migration import is submitted"
        );
    }

    /// Every part's copies ended.
    pub(super) fn copied(&mut self) {
        self.copied = Some(self.started.elapsed());
    }

    /// The import `number` of `deployment` ended, having copied everything when `ok`: logs
    /// each stage's end since its start, and what its copies cost against their bounds: the
    /// bytes moved and the fewest any copies could move, the copies' duration from their
    /// submission to their end and the least the calibrated rates allow.
    pub(super) fn ended(&self, deployment: &str, number: u64, ok: bool) {
        let copy = self
            .copied
            .zip(self.submitted)
            .map(|(copied, submitted)| copied.saturating_sub(submitted));
        tracing::info!(
            deployment,
            import = number,
            ok,
            spans = self.spans,
            moved_bytes = self.cost.moved,
            minimum_bytes = self.cost.minimum,
            copy_ms = copy.map(|copy| copy.as_secs_f64() * 1e3),
            bound_ms = self.cost.bound * 1e3,
            borrowed_ms = ms(self.borrowed),
            plan_ms = ms(self.planned),
            submitted_ms = ms(self.submitted),
            copied_ms = ms(self.copied),
            ended_ms = ms(Some(self.started.elapsed())),
            "a migration import ended"
        );
    }
}

impl Sessions {
    /// Whether any import plan is currently executing on the background [`Planner`] pool (already
    /// past peer calibration and guaranteed to emit [`Notice::ImportPlanned`] unconditionally).
    pub(in crate::server) fn has_active_import_plans(&self) -> bool {
        self.in_flight
            .pending_plans
            .values()
            .any(|plan| !plan.is_waiting_calibration())
    }

    /// An import of the pool task `task` of `session` starts ([`ImportWork`]), its copies planned
    /// by this host's `calibration`.
    pub(super) fn start_import(
        &mut self,
        session: Session,
        task: PoolTask,
        work: ImportWork,
        calibration: &Arc<CopyCosts>,
    ) -> Option<Dispatch> {
        let number = self.persistent.next_task;
        self.persistent.next_task += 1;
        let mut running = Running::new(session.clone(), task, Vec::new());
        running.import = Some(ImportClock::new());
        let lender = work.lender.clone();
        // A lend of this host ends once the task ended; an import that read a running owner's
        // shared blocks (an update's pre-copy) ends no lend, and must not end the one that owner
        // may stand in by then.
        if lender.endpoint.is_none() && work.lent {
            running.lend = Some((lender.session, lender.owner));
        }
        self.in_flight.running.insert(number, running);

        match &lender.endpoint {
            None => match self.import_local(&session, number, work, calibration) {
                Ok(()) => None,
                Err(boxed) => match *boxed {
                    (work, LocalImportError::PreCopyOwnerGone(reason)) => {
                        // During live pre-copy (`!work.lent`), the predecessor request can finish
                        // naturally between `Owners` listing and `Import` execution; there will be
                        // no continuation for it at the switch, so this is a benign race rather
                        // than a handoff error.
                        tracing::debug!(
                            deployment = session.0,
                            epoch = session.1,
                            queue = ?task.0,
                            request = ?task.1,
                            lender_session = work.lender.session,
                            lender_owner = work.lender.owner.0,
                            %reason,
                            "a pre-copy import skipped because the live predecessor owner already ended"
                        );
                        self.end_pool_task(number, false);
                        None
                    }
                    (work, LocalImportError::Refused(reason)) => {
                        refused(&session, task, &work, &reason);
                        self.end_pool_task(number, false);
                        None
                    }
                },
            },
            Some(endpoint) => {
                if !work.follow && work.pages.is_empty() {
                    // Every prompt block was already streamed locally; return the remote lender's
                    // standing lend over the peer control connection without copying any bytes.
                    if let Err(reason) = self.return_remote_lend(&session, number, endpoint, work) {
                        tracing::warn!(
                            deployment = session.0,
                            endpoint,
                            %reason,
                            "cannot start helper to return zero-copy remote lend"
                        );
                        self.end_pool_task(number, true);
                    }
                    return None;
                }
                let Some(transport) = storage::runtime::transport_from_code(work.transport) else {
                    let reason = format!(
                        "the import carries an unknown transport code {}",
                        work.transport.0
                    );
                    refused(&session, task, &work, &reason);
                    self.end_pool_task(number, false);
                    return None;
                };
                if !self.transports.contains(&transport) {
                    let reason = format!(
                        "the import crosses hosts by {transport:?}, which this host's \
                         `storage_config.handoff_transports` does not list"
                    );
                    refused(&session, task, &work, &reason);
                    self.end_pool_task(number, false);
                    return None;
                }
                if work.follow {
                    // Streaming cross-host follow reuses the single borrow opened by
                    // `FollowRemote` without issuing per-batch `Request::Borrow`/`Return`.
                    return self.import_remote_follow(
                        &session,
                        task,
                        number,
                        endpoint,
                        &work,
                        calibration,
                    );
                }
                if let Err(reason) = self.borrow_remote(&session, number, endpoint, work.clone()) {
                    refused(&session, task, &work, &reason);
                    self.end_pool_task(number, false);
                }
                None
            }
        }
    }

    /// Plans and dispatches one streaming follow batch from the cached single-borrow remote
    /// follow state opened by [`Self::start_follow_remote`], at `Priority::Warming`.
    fn import_remote_follow(
        &mut self,
        session: &Session,
        task: PoolTask,
        number: u64,
        endpoint: &str,
        work: &ImportWork,
        calibration: &Arc<CopyCosts>,
    ) -> Option<Dispatch> {
        if work.pages.is_empty() {
            self.end_pool_task(number, true);
            return None;
        }
        let key = (session.0.clone(), task);
        let prepared: std::result::Result<(Sources, Vec<ImportPage>), String> = (|| {
            let state = self
                .in_flight
                .remote_follows
                .get(&key)
                .ok_or_else(|| "the cross-host follow stream is no longer active".to_owned())?;
            let mut pages: Vec<ImportPage> = Vec::with_capacity(work.pages.len());
            for (class, position, destination, _) in &work.pages {
                let (class, position) = (*class, *position);
                // The pool dispatches a block of the follower once the stream announced every
                // lent block that holds one of its positions, so none of them is past the last
                // block announced of the class.
                let last = state
                    .pages
                    .range((class, 0)..=(class, u32::MAX))
                    .next_back()
                    .map(|((_, last), _)| *last)
                    .ok_or_else(|| {
                        format!(
                            "the follow stream at {} announced no page of class {class}",
                            state.endpoint
                        )
                    })?;
                // Each side's blocks of the class hold the positions its own layout states.
                let own = class_positions(
                    self.ranks(
                        &session.0,
                        Some(session.1),
                        &region_of(destination)?,
                        &work.memory,
                    )
                    .into_values(),
                    class,
                );
                let lender = state.positions(class);
                let reads = covering_reads((class, position), (own, lender), last, |read| {
                    state.pages.get(&(class, read)).cloned()
                })?;
                pages.push(ImportPage {
                    class,
                    position,
                    reads,
                    destination: destination.clone(),
                });
            }
            Ok((state.source.clone(), pages))
        })();
        let regions = prepared.and_then(|(source, pages)| {
            let _ = endpoint;
            self.prepare_plan_regions(session, work, &source, pages)
        });
        match regions {
            Ok(regions) => {
                self.schedule_import_plan(
                    number,
                    PendingImportPlan {
                        session: session.clone(),
                        task,
                        work: work.clone(),
                        priority: Priority::Warming,
                        local_heads: None,
                        waiting: None,
                    },
                    regions,
                    calibration,
                );
                None
            }
            Err(reason) => {
                refused(session, task, work, &reason);
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// The import from a lender of this host: its places are this server's.
    fn import_local(
        &mut self,
        session: &Session,
        number: u64,
        work: ImportWork,
        calibration: &Arc<CopyCosts>,
    ) -> std::result::Result<(), Box<(ImportWork, LocalImportError)>> {
        if work.pages.is_empty() {
            self.end_pool_task(number, true);
            return Ok(());
        }
        let pages: Vec<ImportPage> = work
            .pages
            .iter()
            .map(|(class, position, destination, reads)| ImportPage {
                class: *class,
                position: *position,
                reads: reads.clone(),
                destination: destination.clone(),
            })
            .collect();
        let transferred = self.persistent.transferred.get(&(
            session.0.clone(),
            work.lender.session,
            work.lender.owner.0,
        ));
        let source = match transferred {
            Some(lend) => match transferred_sources(&lend.regions, &pages) {
                Ok(source) => source,
                Err(error) => return Err(Box::new((work, error))),
            },
            None => match self.lender_sources(session, &work, &pages) {
                Ok(source) => source,
                Err(error) => return Err(Box::new((work, error))),
            },
        };
        let regions = match self.prepare_plan_regions(session, &work, &source, pages) {
            Ok(regions) => regions,
            Err(reason) => return Err(Box::new((work, LocalImportError::Refused(reason)))),
        };
        let priority = if work.follow {
            Priority::Warming
        } else {
            Priority::Request
        };
        let dst_head = self
            .in_flight
            .running
            .get(&number)
            .and_then(|running| self.session_head_client(&session.0, running.task.0.0));
        let lender_head = self.session_head_client(&session.0, work.lender.session);
        // Same-PID streaming follow batches (`work.follow == true`) delegate to the engine's
        // background `CopyEngine` lane (`Event::LocalCopy { background: true }`) when the head
        // speaks `LOCAL_COPY_BACKGROUND`, avoiding out-of-process Transfer Server VMM imports of
        // already-mapped KV segments while still yielding beneath active decode steps.
        let local_heads = dst_head.zip(lender_head);
        let Some(task) = self
            .in_flight
            .running
            .get(&number)
            .map(|running| running.task)
        else {
            return Err(Box::new((
                work,
                LocalImportError::Refused("the import task is gone".to_owned()),
            )));
        };
        self.schedule_import_plan(
            number,
            PendingImportPlan {
                session: session.clone(),
                task,
                work,
                priority,
                local_heads,
                waiting: None,
            },
            regions,
            calibration,
        );
        Ok(())
    }

    /// The lender's ranks of each region the import's `pages` read, from the places its epoch
    /// holds on this host: a device arena's ranks as the epoch placed them in the memory its
    /// group addresses, and a host region's as its parts ([`Self::host_lender_ranks`]).
    fn lender_sources(
        &self,
        session: &Session,
        work: &ImportWork,
        pages: &[ImportPage],
    ) -> std::result::Result<Sources, LocalImportError> {
        let memory = work
            .lender_memory
            .as_deref()
            .ok_or_else(|| local_missing_lender(work.lent, "the lender's owner is gone"))?;
        let lender_epoch = self
            .session_epoch(&session.0, work.lender.session)
            .ok_or_else(|| local_missing_lender(work.lent, "the lender's session is gone"))?;
        let mut source: Sources = BTreeMap::new();
        // The classes of the lent blocks a swap-out left in each host region of this host's
        // pool: their source is the lender's parts of that region, not its device arena.
        let mut hosted: BTreeMap<String, BTreeSet<u8>> = BTreeMap::new();
        for (class, (_, read)) in pages
            .iter()
            .flat_map(|page| page.reads.iter().map(move |read| (page.class, read)))
        {
            let region = region_of(read).map_err(LocalImportError::Refused)?;
            let host_region = (session.0.clone(), region.clone());
            if self.persistent.host_regions.contains_key(&host_region) {
                hosted.entry(region).or_default().insert(class);
                continue;
            }
            if source.contains_key(&region) {
                continue;
            }
            let ranks = self
                .ranks(&session.0, Some(lender_epoch), &region, memory)
                .into_iter()
                .map(|(part, placed)| (part, Arc::clone(placed)))
                .collect();
            source.insert(region, ranks);
        }
        for (region, classes) in hosted {
            let ranks = self
                .host_lender_ranks(&session.0, (lender_epoch, memory), &region, &classes)
                .map_err(LocalImportError::Refused)?
                .into_iter()
                .map(|(part, rank)| (part, Arc::new(rank)))
                .collect();
            source.insert(region, ranks);
        }
        Ok(source)
    }

    /// The lender's ranks of host region `region` of `deployment`, which holds its blocks of
    /// `classes` that a swap-out moved off its device: rank `p` is its part `p` of the region
    /// ([`arena::host_rank`]), every unit the region numbers, its pages laid out as the lender's
    /// rank `p` of epoch `epoch` describes those classes in its device arena of `memory` (a host
    /// part's index is the index of the rank that copies through it). Fails when the region is
    /// not this host's, or a rank of the lender describes no page of one of `classes`.
    pub(super) fn host_lender_ranks(
        &self,
        deployment: &str,
        (epoch, memory): (u64, &str),
        region: &str,
        classes: &BTreeSet<u8>,
    ) -> std::result::Result<BTreeMap<u32, Rank>, String> {
        let record = self
            .persistent
            .host_regions
            .get(&(deployment.to_owned(), region.to_owned()))
            .ok_or_else(|| format!("host region {region} is not this host's"))?;
        // Each rank's host endpoint and description of each class, from whichever of its device
        // arena regions describes it (a class's pages lie in one arena, or in both halves of a
        // dual arena, which describe it alike). For multi-host tensor groups (e.g. TP=8 across
        // two hosts), each rank's host part lives on the host that runs that rank (`rank.endpoint`),
        // not necessarily on the group head's host.
        let mut described: BTreeMap<u32, (Option<String>, BTreeMap<u8, ArenaClass>)> =
            BTreeMap::new();
        for (_, part, rank) in self.memory_ranks(deployment, Some(epoch), memory) {
            for &class in classes {
                if let Some(found) = arena::described(rank, class) {
                    let (endpoint, by_class) = described
                        .entry(part)
                        .or_insert_with(|| (rank.endpoint.clone(), BTreeMap::new()));
                    if endpoint.is_none() && rank.endpoint.is_some() {
                        *endpoint = rank.endpoint.clone();
                    }
                    by_class.entry(class).or_insert_with(|| found.clone());
                }
            }
        }
        if described.is_empty() {
            return Err(format!(
                "the lender placed no device arena in memory '{memory}' that describes the pages \
                 its blocks in host region {region} hold"
            ));
        }
        let mut ranks = BTreeMap::new();
        for (part, (endpoint, by_class)) in described {
            if let Some(class) = classes.iter().find(|class| !by_class.contains_key(class)) {
                return Err(format!(
                    "rank {part} of the lender describes no page of class {class}, whose blocks \
                     lie in host region {region}"
                ));
            }
            let classes = by_class.into_values().collect();
            let rank = arena::host_rank(
                region,
                part,
                endpoint,
                (record.limit, record.part_bytes),
                classes,
            );
            ranks.insert(part, rank);
        }
        Ok(ranks)
    }

    /// Returns a remote host's standing lend after a zero-page final import (every block of the
    /// prompt was already streamed by cross-host follow).
    fn return_remote_lend(
        &mut self,
        session: &Session,
        number: u64,
        endpoint: &str,
        work: ImportWork,
    ) -> std::result::Result<(), String> {
        let notifier = self.thread.notifier();
        self.peer_borrows
            .return_standing(
                (&notifier, &self.secrets),
                number,
                (endpoint, &session.0),
                (work.lender.session, work.lender.owner.0),
            )
            .map_err(|error| format!("returning a zero-copy remote lend cannot start: {error}"))
    }

    /// The import from a lender of another host: borrows the lend over the persistent multiplexed
    /// peer channel ([`Self::borrowed`]) and returns it on the same connection generation once
    /// the task ended.
    fn borrow_remote(
        &mut self,
        session: &Session,
        number: u64,
        endpoint: &str,
        work: ImportWork,
    ) -> std::result::Result<(), String> {
        let notifier = self.thread.notifier();
        let handle = self
            .peer_borrows
            .borrow(
                (&notifier, &self.secrets),
                number,
                (endpoint, &session.0),
                work,
            )
            .map_err(|error| format!("the borrow of a handoff's lend cannot start: {error}"))?;
        if let Some(running) = self.in_flight.running.get_mut(&number) {
            running.release = Some(handle);
        }
        Ok(())
    }

    /// The helper of the import `number` borrowed its lend at the Storage Server at
    /// `endpoint` (`lent`), or could not: the import's spans run, planned by this host's
    /// `calibration`, or the task ends as failed. `here` is the endpoint that server names this
    /// host by.
    pub(super) fn borrowed(
        &mut self,
        number: u64,
        (endpoint, here): (&str, Option<&str>),
        work: &ImportWork,
        lent: std::result::Result<Lent, String>,
        calibration: &Arc<CopyCosts>,
    ) -> Option<Dispatch> {
        let running = self.in_flight.running.get_mut(&number)?;
        if lent.is_err() {
            // The remote borrow never opened, so no `Request::Return` is owed.
            running.release = None;
        }
        if running.stopped {
            // The pool already cancelled this task while `Request::Borrow` was in flight:
            // skip planning/peer calibration and release the borrow cleanly right away.
            self.end_pool_task(number, false);
            return None;
        }
        let session = running.session.clone();
        let task = running.task;
        if let Some(clock) = running.import.as_mut() {
            clock.mark_borrowed();
        }
        let prepared = lent.and_then(|lent| {
            if work.pages.is_empty() {
                return Ok(None);
            }
            let source = sources_of(lent.ranks.iter().cloned(), endpoint, here);
            // The lent blocks by class and position, and the last of each class.
            let by_position: BTreeMap<(u8, u32), &Vec<NamedPage>> = lent
                .pages
                .iter()
                .map(|(class, position, pages)| ((*class, *position), pages))
                .collect();
            let mut pages: Vec<ImportPage> = Vec::with_capacity(work.pages.len());
            for (class, position, destination, _) in &work.pages {
                let (class, position) = (*class, *position);
                let last = by_position
                    .range((class, 0)..=(class, u32::MAX))
                    .next_back()
                    .map(|((_, last), _)| *last)
                    .ok_or_else(|| format!("the lend holds no page of class {class}"))?;
                // Each side's blocks of the class hold the positions its own layout states.
                let own = class_positions(
                    self.ranks(
                        &session.0,
                        Some(session.1),
                        &region_of(destination)?,
                        &work.memory,
                    )
                    .into_values(),
                    class,
                );
                let lender = class_positions(source.values().flat_map(BTreeMap::values), class);
                let reads = covering_reads((class, position), (own, lender), last, |read| {
                    by_position
                        .get(&(class, read))
                        .map(|pages| (*pages).clone())
                })?;
                pages.push(ImportPage {
                    class,
                    position,
                    reads,
                    destination: destination.clone(),
                });
            }
            let regions = self.prepare_plan_regions(&session, work, &source, pages)?;
            Ok(Some(regions))
        });
        match prepared {
            Ok(Some(regions)) => {
                self.schedule_import_plan(
                    number,
                    PendingImportPlan {
                        session,
                        task,
                        work: work.clone(),
                        priority: Priority::Request,
                        local_heads: None,
                        waiting: None,
                    },
                    regions,
                    calibration,
                );
                None
            }
            Ok(None) => {
                self.end_pool_task(number, true);
                None
            }
            Err(reason) => {
                refused(&session, task, work, &reason);
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// Snapshots, for each region the import writes, its pages and the placed ranks of the
    /// importer's region and of every region of the lender its pages read, on the main loop, so
    /// copy-manifest computation can run completely off the main loop on the import planner's
    /// thread. One importing block may read lent blocks of several regions (a lender's committed
    /// blocks and its tail lie in two when its blocks hold fewer positions than the importer's),
    /// so the copies into one region are one plan over every region they read.
    fn prepare_plan_regions(
        &self,
        session: &Session,
        work: &ImportWork,
        source: &Sources,
        pages: Vec<ImportPage>,
    ) -> std::result::Result<Vec<PlanRegion>, String> {
        let mut by_target: BTreeMap<String, Vec<ImportPage>> = BTreeMap::new();
        for page in pages {
            let to = region_of(&page.destination)?;
            by_target.entry(to).or_default().push(page);
        }
        let mut regions = Vec::with_capacity(by_target.len());
        for (to_region, target_pages) in by_target {
            let mut from = arena::Lender::new();
            for (_, read) in target_pages.iter().flat_map(|page| &page.reads) {
                let from_region = region_of(read)?;
                if from.contains_key(&from_region) {
                    continue;
                }
                let ranks = source
                    .get(&from_region)
                    .filter(|ranks| !ranks.is_empty())
                    .cloned()
                    .ok_or_else(|| format!("the lender placed no unit of {from_region}"))?;
                from.insert(from_region, ranks);
            }
            if from.is_empty() {
                return Err(format!("the import into {to_region} reads no lent block"));
            }
            let to_ranks: arena::RankMap = self
                .ranks(&session.0, Some(session.1), &to_region, &work.memory)
                .into_iter()
                .map(|(part, rank)| (part, Arc::clone(rank)))
                .collect();
            if to_ranks.is_empty() {
                return Err(format!(
                    "the importer placed no unit of {to_region} in memory '{}'",
                    work.memory
                ));
            }
            regions.push(PlanRegion {
                to_region,
                from,
                to_ranks,
                pages: target_pages,
            });
        }
        Ok(regions)
    }

    /// Measures any unmeasured remote destination endpoints off the main loop before dispatching
    /// copy-manifest planning onto the import planner's thread ([`Planner::plan`]).
    fn schedule_import_plan(
        &mut self,
        number: u64,
        mut plan: PendingImportPlan,
        regions: Vec<PlanRegion>,
        calibration: &Arc<CopyCosts>,
    ) {
        let remote_endpoints: BTreeSet<String> = regions
            .iter()
            .flat_map(|region| region.to_ranks.values())
            .filter_map(|rank| rank.endpoint.clone())
            .collect();
        let transport = plan.work.transport;
        if remote_endpoints.is_empty() {
            plan.waiting = None;
            self.in_flight.pending_plans.insert(number, plan);
            let input = PlanInput {
                regions,
                transport,
                calibration: Arc::clone(calibration),
            };
            self.thread.plan_import(number, input);
            return;
        }
        let mut merged_owned: Option<CopyCosts> = None;
        for endpoint in &remote_endpoints {
            if let Some(peer) = self.peer_calibrations.get(endpoint) {
                merged_owned
                    .get_or_insert_with(|| (**calibration).clone())
                    .merge_peer(peer);
            }
        }
        let merged = merged_owned.map_or_else(|| Arc::clone(calibration), Arc::new);
        let unmeasured = unmeasured_remote_endpoints(&regions, &merged);
        if unmeasured.is_empty() {
            plan.waiting = None;
            self.in_flight.pending_plans.insert(number, plan);
            let input = PlanInput {
                regions,
                transport,
                calibration: merged,
            };
            self.thread.plan_import(number, input);
            return;
        }

        let deployment = plan.session.0.clone();
        plan.waiting = Some(WaitingCalibration {
            regions,
            transport,
            local_calibration: Arc::clone(calibration),
            remote_endpoints,
            remaining_endpoints: unmeasured.clone(),
            error: None,
        });
        self.in_flight.pending_plans.insert(number, plan);
        for endpoint in unmeasured {
            if self.in_flight.measuring_peers.insert(endpoint.clone())
                && let Err(error) = measure_peer_at(
                    (self.thread.notifier(), self.secrets.clone()),
                    deployment.clone(),
                    endpoint.clone(),
                )
            {
                self.peer_calibrated(
                    endpoint,
                    Err(format!("measuring peer calibration cannot start: {error}")),
                );
            }
        }
    }

    /// Applies a peer Storage Server's real measured [`TransferListing`] (or query error) from a
    /// `peer-calibration` helper thread and dispatches every parked import plan whose remote
    /// endpoints have all reported.
    pub(super) fn peer_calibrated(
        &mut self,
        endpoint: String,
        result: std::result::Result<Bandwidths, String>,
    ) {
        self.in_flight.measuring_peers.remove(&endpoint);
        let err_msg = match result {
            Ok(peer) => {
                if !peer.links.is_empty() || !peer.reads.is_empty() {
                    self.peer_calibrations.insert(endpoint.clone(), peer);
                }
                None
            }
            Err(error) => Some(error),
        };
        let mut ready = Vec::new();
        for (&number, plan) in &mut self.in_flight.pending_plans {
            let Some(waiting) = plan.waiting.as_mut() else {
                continue;
            };
            if waiting.remaining_endpoints.remove(&endpoint) {
                if let Some(error) = &err_msg
                    && waiting.error.is_none()
                {
                    waiting.error = Some(error.clone());
                }
                if waiting.remaining_endpoints.is_empty() {
                    ready.push(number);
                }
            }
        }
        for number in ready {
            let Some(running) = self.in_flight.running.get(&number) else {
                self.in_flight.pending_plans.remove(&number);
                continue;
            };
            if running.stopped {
                self.in_flight.pending_plans.remove(&number);
                self.end_pool_task(number, false);
                continue;
            }
            let Some(plan) = self.in_flight.pending_plans.get_mut(&number) else {
                continue;
            };
            let Some(waiting) = plan.waiting.take() else {
                continue;
            };
            if let Some(reason) = waiting.error {
                let Some(plan) = self.in_flight.pending_plans.remove(&number) else {
                    continue;
                };
                refused(&plan.session, plan.task, &plan.work, &reason);
                self.end_pool_task(number, false);
                continue;
            }
            let mut merged_owned: Option<CopyCosts> = None;
            for ep in &waiting.remote_endpoints {
                if let Some(peer) = self.peer_calibrations.get(ep) {
                    merged_owned
                        .get_or_insert_with(|| (*waiting.local_calibration).clone())
                        .merge_peer(peer);
                }
            }
            let calibration = merged_owned.map_or(waiting.local_calibration, Arc::new);
            let input = PlanInput {
                regions: waiting.regions,
                transport: waiting.transport,
                calibration,
            };
            self.thread.plan_import(number, input);
        }
    }

    /// Consumes the copy manifest computed on the import planner's thread for import
    /// `number` and either dispatches its transfer spans or ends the task cleanly.
    pub(super) fn import_planned(
        &mut self,
        number: u64,
        elapsed: Duration,
        result: std::result::Result<(Tasks, Cost), String>,
    ) -> Option<Dispatch> {
        let plan = self.in_flight.pending_plans.remove(&number)?;
        let running = self.in_flight.running.get_mut(&number)?;
        if running.stopped {
            self.end_pool_task(number, false);
            return None;
        }
        match result {
            Ok((tasks, cost)) => {
                if let Some(clock) = running.import.as_mut() {
                    clock.mark_planned(elapsed, tasks.values().map(Vec::len).sum(), cost);
                }
                match self.prepare_transfer_with_heads(
                    &plan.session,
                    number,
                    tasks,
                    plan.priority,
                    plan.local_heads,
                ) {
                    Some(dispatch) => Some(dispatch),
                    None => {
                        self.end_pool_task(number, true);
                        None
                    }
                }
            }
            Err(reason) => {
                refused(&plan.session, plan.task, &plan.work, &reason);
                self.end_pool_task(number, false);
                None
            }
        }
    }

    /// See [`storage::protocol::Request::Follow`], from peer `id`: opens a single-borrow
    /// streaming follow of running owner `(session, owner)` and returns the lender's full region
    /// rank layout plus any already-committed blocks.
    pub(crate) fn follow_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        let followed = self
            .thread
            .call(move |pools| pools.borrow_follow(&named, id, session, OwnerId(owner)))
            .map_err(resource)?;
        let Some((memory, blocks)) = followed else {
            return Err(invalid(&format!(
                "no running owner {owner} of session {session} stands to follow"
            )));
        };
        let lender_epoch = self.session_epoch(deployment, session);
        // Include all regions placed for the lender's memory so the follower can plan later
        // `Event::FollowBatch` blocks even when zero blocks were committed at follow start.
        let ranks: Vec<LentRank> = self
            .memory_ranks(deployment, lender_epoch, &memory)
            .into_iter()
            .map(|(region, part, rank)| LentRank {
                region,
                part,
                endpoint: rank.endpoint.clone(),
                runs: rank.runs.clone(),
                layout: rank.layout.clone(),
                host_part: rank.host_part.clone(),
            })
            .collect();
        let key = (id, deployment.to_owned(), session, owner);
        self.persistent.peer_follow_borrows.insert(key.clone());
        self.follow_rank_versions
            .insert(key, (memory, self.places_version));
        Ok(Handling::Response(
            storage::protocol::Response::Following {
                lent: Lent {
                    ranks,
                    pages: blocks,
                },
            },
            Vec::new(),
        ))
    }

    /// Returns refreshed lender [`LentRank`] layouts for an active `Request::Follow` stream when
    /// `self.places_version` has advanced since `Response::Following` or the previous batch (or
    /// once after switchover when the process-local version cache starts empty).
    pub(super) fn follow_batch_ranks(
        &mut self,
        peer: ClientId,
        deployment: &str,
        session: u32,
        owner: u64,
        blocks: &[(u8, u32, Vec<NamedPage>)],
    ) -> Vec<LentRank> {
        let key = (peer, deployment.to_owned(), session, owner);
        if let Some((_, last_version)) = self.follow_rank_versions.get(&key)
            && *last_version == self.places_version
        {
            return Vec::new();
        }
        let lender_epoch = self.session_epoch(deployment, session);
        let memory = self
            .follow_rank_versions
            .get(&key)
            .map(|(memory, _)| memory.clone())
            .or_else(|| {
                let first_region = blocks
                    .iter()
                    .find_map(|(.., pages)| pages.first().map(|(region, ..)| region.as_str()))?;
                self.places.keys().find_map(|(dep, ep, reg, mem, _)| {
                    (dep == deployment && *ep == lender_epoch && reg == first_region)
                        .then(|| mem.clone())
                })
            });
        let Some(memory) = memory else {
            return Vec::new();
        };
        let ranks: Vec<LentRank> = self
            .memory_ranks(deployment, lender_epoch, &memory)
            .into_iter()
            .map(|(region, part, rank)| LentRank {
                region,
                part,
                endpoint: rank.endpoint.clone(),
                runs: rank.runs.clone(),
                layout: rank.layout.clone(),
                host_part: rank.host_part.clone(),
            })
            .collect();
        self.follow_rank_versions
            .insert(key, (memory, self.places_version));
        ranks
    }

    /// Opens the single-borrow remote follow helper for receiver follow task `task` of
    /// `deployment` (`Output::FollowRemote`).
    pub(super) fn start_follow_remote(
        &mut self,
        deployment: String,
        task: PoolTask,
        lender: Lender,
    ) {
        if self.draining_remote_follows {
            self.thread
                .send(move |pools| pools.follow_remote_ended(&deployment, task));
            return;
        }
        let Some(endpoint) = lender.endpoint else {
            self.thread
                .send(move |pools| pools.follow_remote_ended(&deployment, task));
            return;
        };
        let started = hosts::Stop::new().and_then(|(stop, stopped)| {
            follow_at(
                (self.thread.notifier(), self.secrets.clone()),
                (deployment.clone(), task),
                (endpoint.clone(), lender.session, lender.owner.0),
                stopped,
            )
            .map(|()| stop)
        });
        match started {
            Ok(stop) => {
                self.in_flight.remote_follows.insert(
                    (deployment, task),
                    RemoteFollowState {
                        endpoint,
                        here: None,
                        source: BTreeMap::new(),
                        pages: BTreeMap::new(),
                        stop,
                        stop_requested: false,
                    },
                );
            }
            Err(error) => {
                tracing::warn!(
                    deployment,
                    endpoint,
                    %error,
                    "a cross-host streaming follow helper cannot start"
                );
                self.thread
                    .send(move |pools| pools.follow_remote_ended(&deployment, task));
            }
        }
    }

    /// Records the initial `Response::Following` layout and committed blocks from `follow_at` and
    /// feeds initial positions into the receiver's buffer pool.
    pub(super) fn follow_remote_started(
        &mut self,
        deployment: String,
        task: PoolTask,
        (endpoint, here): (String, Option<String>),
        lent: std::result::Result<Lent, String>,
    ) {
        let key = (deployment.clone(), task);
        let lent = match lent {
            Ok(lent) => lent,
            Err(error) => {
                // `follow_at` already exited without opening a remote borrow and no batch
                // transfer can have started yet: remove the dead `RemoteFollowState` immediately
                // so `SessionsInFlight` never retains an orphaned entry.
                let _ = self.in_flight.remote_follows.remove(&key);
                tracing::debug!(
                    deployment,
                    endpoint,
                    %error,
                    "cross-host streaming follow did not open; falling back to final import"
                );
                self.thread
                    .send(move |pools| pools.follow_remote_ended(&deployment, task));
                return;
            }
        };
        let Some(state) = self.in_flight.remote_follows.get_mut(&key) else {
            return;
        };
        state.here = here.clone();
        state.source = sources_of(lent.ranks, &endpoint, here.as_deref());
        let positions = state.announced(lent.pages);
        if !positions.is_empty() {
            self.thread
                .send(move |pools| pools.follow_remote_batch(&deployment, task, positions));
        }
    }

    /// Caches newly announced remote follow pages (refreshing `state.source` first whenever the
    /// lender included updated `ranks`) and notifies the receiver's buffer pool.
    pub(super) fn follow_remote_batch(
        &mut self,
        deployment: String,
        task: PoolTask,
        ranks: Vec<LentRank>,
        pages: Vec<(u8, u32, Vec<NamedPage>)>,
    ) {
        let key = (deployment.clone(), task);
        let Some(state) = self.in_flight.remote_follows.get_mut(&key) else {
            return;
        };
        if !ranks.is_empty() {
            state.source = sources_of(ranks, &state.endpoint, state.here.as_deref());
        }
        let positions = state.announced(pages);
        if !positions.is_empty() {
            self.thread
                .send(move |pools| pools.follow_remote_batch(&deployment, task, positions));
        }
    }

    /// Forwards lender completion / disconnect for a cross-host follow to the receiver's pool.
    pub(super) fn follow_remote_ended(&mut self, deployment: String, task: PoolTask) {
        self.thread
            .send(move |pools| pools.follow_remote_ended(&deployment, task));
    }

    /// Ends the single cross-host follow borrow once no batch transfer for `(deployment, task)`
    /// is still in flight (deferring release until `end_pool_parts` if a batch is running).
    pub(super) fn stop_follow_remote(&mut self, deployment: String, task: PoolTask) {
        let in_flight = self
            .in_flight
            .running
            .values()
            .any(|running| running.session.0 == deployment && running.task == task);
        let key = (deployment, task);
        if in_flight {
            if let Some(state) = self.in_flight.remote_follows.get_mut(&key) {
                state.stop_requested = true;
            }
        } else if let Some(state) = self.in_flight.remote_follows.remove(&key) {
            state.stop();
        }
    }

    /// See [`storage::protocol::Request::Borrow`], from the peer `id`.
    pub(crate) fn borrow_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        let borrowed = self
            .thread
            .call(move |pools| pools.borrow(&named, id, session, OwnerId(owner)))
            .map_err(resource)?;
        let Some((memory, blocks)) = borrowed else {
            return Err(invalid(&format!(
                "no lend of owner {owner} of session {session} stands"
            )));
        };
        // The other host's server places the lent pages by their bytes in the places this host's
        // ranks state, laid out as their layouts state: for a transferred lend, the host-region
        // ranks captured before its lender's epoch retired; for a standing lend, host regions by
        // their parts and device arenas by the lender's placed ranks.
        let ranks = match self.borrow_ranks(deployment, (session, owner), &memory, &blocks) {
            Ok(ranks) => ranks,
            Err(reason) => {
                let release_named = deployment.to_owned();
                self.thread.send(move |pools| {
                    pools.release_borrows(&release_named, id, (session, OwnerId(owner)));
                });
                return Err(invalid(&reason));
            }
        };
        Ok(Handling::Response(
            storage::protocol::Response::Borrowed {
                lent: Lent {
                    ranks,
                    pages: blocks,
                },
            },
            Vec::new(),
        ))
    }

    /// Resolves the lender [`LentRank`] layouts for `blocks` borrowed from `(session, owner)` of
    /// `deployment`: from [`SessionsState::transferred`] when the lend was transferred to a local
    /// importing epoch (whose lender's epoch may already have retired), from
    /// [`Self::host_lender_ranks`] for host-swapped regions of a standing lend, and from
    /// [`Self::ranks`] for device arenas.
    fn borrow_ranks(
        &self,
        deployment: &str,
        (session, owner): (u32, u64),
        memory: &str,
        blocks: &[(u8, u32, Vec<NamedPage>)],
    ) -> std::result::Result<Vec<LentRank>, String> {
        let mut by_region: BTreeMap<String, BTreeSet<u8>> = BTreeMap::new();
        for (class, _, pages) in blocks {
            for (region, ..) in pages {
                by_region.entry(region.clone()).or_default().insert(*class);
            }
        }
        if let Some(transferred) =
            self.persistent
                .transferred
                .get(&(deployment.to_owned(), session, owner))
        {
            let mut ranks = Vec::new();
            for region in by_region.keys() {
                let recorded = transferred.regions.get(region).ok_or_else(|| {
                    format!(
                        "the transferred lend's blocks in region {region} were described by no \
                         rank of its lender at its transfer"
                    )
                })?;
                ranks.extend(recorded.iter().map(|(&part, rank)| LentRank {
                    region: region.clone(),
                    part,
                    endpoint: rank.endpoint.clone(),
                    runs: rank.runs.clone(),
                    layout: rank.layout.clone(),
                    host_part: rank.host_part.clone(),
                }));
            }
            return Ok(ranks);
        }

        let lender_epoch = self.session_epoch(deployment, session);
        let mut ranks = Vec::new();
        for (region, classes) in &by_region {
            if self
                .persistent
                .host_regions
                .contains_key(&(deployment.to_owned(), region.clone()))
            {
                let epoch = lender_epoch
                    .ok_or_else(|| format!("the lender's session {session} is gone"))?;
                let hosted =
                    self.host_lender_ranks(deployment, (epoch, memory), region, classes)?;
                ranks.extend(hosted.into_iter().map(|(part, rank)| LentRank {
                    region: region.clone(),
                    part,
                    endpoint: rank.endpoint,
                    runs: rank.runs,
                    layout: rank.layout,
                    host_part: rank.host_part,
                }));
            } else {
                ranks.extend(
                    self.ranks(deployment, lender_epoch, region, memory)
                        .into_iter()
                        .map(|(part, rank)| LentRank {
                            region: region.clone(),
                            part,
                            endpoint: rank.endpoint.clone(),
                            runs: rank.runs.clone(),
                            layout: rank.layout.clone(),
                            host_part: rank.host_part.clone(),
                        }),
                );
            }
        }
        Ok(ranks)
    }

    /// See [`storage::protocol::Request::Return`], from the peer `id`.
    ///
    /// A borrow opened via [`storage::protocol::Request::Follow`] releases only the peer's
    /// follow borrow without calling `give_back` on any subsequent `Lend` (which belongs to the
    /// final non-follow import).
    pub(crate) fn return_lend(
        &mut self,
        id: ClientId,
        deployment: &str,
        (session, owner): (u32, u64),
    ) -> std::result::Result<Handling, (storage::protocol::ErrorKind, String)> {
        let named = deployment.to_owned();
        let key = (id, named.clone(), session, owner);
        let is_follow = self.persistent.peer_follow_borrows.remove(&key);
        self.follow_rank_versions.remove(&key);
        if !is_follow {
            self.persistent
                .transferred
                .remove(&(named.clone(), session, owner));
        }
        self.thread.send(move |pools| {
            pools.release_borrows(&named, id, (session, OwnerId(owner)));
            if !is_follow {
                pools.give_back(&named, session, OwnerId(owner));
            }
        });
        Ok(Handling::Response(
            storage::protocol::Response::Returned,
            Vec::new(),
        ))
    }
}

/// The lender's ranks of each region the import's `pages` read, for a transferred lend: those
/// recorded at its transfer (`regions`, [`super::TransferredLend`]), the lender's epoch having
/// retired since. A transferred lend lies in host memory as a whole, so a page read from a region
/// the record does not describe is refused.
fn transferred_sources(
    regions: &BTreeMap<String, BTreeMap<u32, Rank>>,
    pages: &[ImportPage],
) -> std::result::Result<Sources, LocalImportError> {
    let mut source: Sources = BTreeMap::new();
    for (_, read) in pages.iter().flat_map(|page| page.reads.iter()) {
        let region = region_of(read).map_err(LocalImportError::Refused)?;
        if source.contains_key(&region) {
            continue;
        }
        let ranks = regions.get(&region).ok_or_else(|| {
            LocalImportError::Refused(format!(
                "the transferred lend's blocks in region {region} were described by no rank of \
                 its lender at its transfer"
            ))
        })?;
        source.insert(
            region,
            ranks
                .iter()
                .map(|(&part, rank)| (part, Arc::new(rank.clone())))
                .collect(),
        );
    }
    Ok(source)
}

/// The request positions a block of class `class` holds on `ranks`, as their layouts state it
/// (`ArenaClass::positions`); 0 for an overwritten class, or one no rank describes, whose blocks
/// pair by their position in the table alone (`hlse_core::storage::covering` takes 0 as one).
pub(super) fn class_positions<'a>(
    ranks: impl IntoIterator<Item = &'a Arc<Rank>>,
    class: u8,
) -> u32 {
    ranks
        .into_iter()
        .find_map(|rank| {
            arena::described(rank, class)
                .map(|described| u32::try_from(described.positions).unwrap_or(u32::MAX))
        })
        .unwrap_or(0)
}

/// The lent blocks block `at` of class `class` of the importer reads: every block of the
/// lender's table that holds a request position the importing block holds, each with its
/// position in the lender's table and its pages (`lent`), when the importer's blocks hold `own`
/// positions and the lender's `lender` ([`class_positions`]; `hlse_core::storage::covering`).
/// Equal block sizes read the lent block at the importing block's own position; an importing
/// block of half a lent block's positions reads that block, one of twice as many reads two.
/// Positions past the lender's last block of the class, `last`, are past the request's end, so
/// the importer's last block may reach past the lender's: the blocks the range names past `last`
/// are not read.
///
/// # Errors
///
/// A block the range names at or before `last` that the lender does not lend, or an importing
/// block that holds no position the lender's blocks hold.
pub(super) fn covering_reads(
    (class, at): (u8, u32),
    (own, lender): (u32, u32),
    last: u32,
    lent: impl Fn(u32) -> Option<Vec<NamedPage>>,
) -> std::result::Result<Vec<(u32, Vec<NamedPage>)>, String> {
    let (first, end) = hlse_core::storage::covering(at, own, lender);
    let end = end.min(u64::from(last));
    if first > end {
        return Err(format!(
            "block {at} of class {class} holds no position of the lender's blocks, whose last is \
             {last}"
        ));
    }
    // Both bounds are at most `last`, a position of the lender's table.
    (first as u32..=end as u32)
        .map(|position| {
            lent(position).map(|pages| (position, pages)).ok_or_else(|| {
                format!(
                    "block {at} of class {class} reads the lender's block {position}, which the \
                     lend does not hold"
                )
            })
        })
        .collect()
}

/// Where each rank of a lent owner's group holds its part of each region, as this host reaches
/// it, from what the lender's Storage Server at `lender` states (`ranks`).
///
/// That server states a rank of its own host without an endpoint, and a rank of any other host
/// at the endpoint it reaches that host's Storage Server by. A group that spans hosts has ranks
/// on the importing host too, when the import's destination is a replica there: the lender
/// states them at `here`, the endpoint it names this host by, and they are this host's own
/// storage, which its Transfer Server copies from as from any storage of its own. Read as
/// another host's, they would have it ask itself for them over the network.
fn sources_of(
    ranks: impl IntoIterator<Item = LentRank>,
    lender: &str,
    here: Option<&str>,
) -> Sources {
    let mut source: Sources = BTreeMap::new();
    for LentRank {
        region,
        part,
        endpoint,
        runs,
        layout,
        host_part,
    } in ranks
    {
        let host = match endpoint {
            None => Some(lender.to_owned()),
            Some(stated) if here == Some(stated.as_str()) => None,
            Some(stated) => Some(stated),
        };
        source.entry(region).or_default().insert(
            part,
            Arc::new(Rank {
                endpoint: host,
                runs,
                layout,
                host_part,
            }),
        );
    }
    source
}

/// Computes the spans and cost of an import from its owned planning input alone, using
/// `templates` for cached 1-block handoff plans: the import planner's thread calls it
/// ([`Planner`]).
pub(super) fn compute_import_tasks(
    input: &PlanInput,
    templates: &mut arena::TemplateCache,
) -> std::result::Result<(Tasks, Cost), String> {
    let Some(transport) = storage::runtime::transport_from_code(input.transport) else {
        return Err(format!("unknown transport code {}", input.transport.0));
    };
    let calibration = &input.calibration;
    let mut placed = Vec::new();
    let mut cost = Cost::default();
    for region in &input.regions {
        // Each class's lent blocks and imported blocks, by position: a block the lend reads for
        // several of the import's is one block of the lender's.
        let mut blocks: BTreeMap<u8, arena::Blocks<'_>> = BTreeMap::new();
        for page in &region.pages {
            let class = page.class;
            // A multi-class handoff swapped to per-class switch-time host regions lists every
            // class's host region in `region.from`, while each host region describes only its own
            // class (`host_ranks`). Validate `class` strictly against the source regions that
            // `page.reads` actually references (plus the destination region).
            let mut read_regions: BTreeSet<&str> = BTreeSet::new();
            for (_, pages) in &page.reads {
                for (name, ..) in pages {
                    read_regions.insert(name.as_str());
                }
            }
            if let Some((name, part)) = region
                .from
                .iter()
                .filter(|(name, _)| read_regions.contains(name.as_str()))
                .flat_map(|(name, ranks)| ranks.iter().map(move |ranks| (name, ranks)))
                .chain(
                    region
                        .to_ranks
                        .iter()
                        .map(|ranks| (&region.to_region, ranks)),
                )
                .find(|(_, (_, rank))| arena::described(rank, class).is_none())
                .map(|(name, (part, _))| (name, part))
            {
                return Err(format!(
                    "rank {part} of {name} describes no page of class {class}, which no copy \
                     manifest then states"
                ));
            }
            let class_blocks = blocks.entry(class).or_insert_with(|| arena::Blocks {
                class,
                lent: BTreeMap::new(),
                imported: BTreeMap::new(),
            });
            for (position, pages) in &page.reads {
                class_blocks.lent.insert(*position, pages.as_slice());
            }
            class_blocks
                .imported
                .insert(page.position, page.destination.as_slice());
        }
        let blocks: Vec<arena::Blocks<'_>> = blocks.into_values().collect();
        // The import brings every position of every imported block (`ImportSpan::WholeBlocks`),
        // including zeroed tail padding relied on by hybrid arenas (`Completion::Imported` sets
        // `reset = false`).
        let plan = arena::plan_cached(
            &region.from,
            &region.to_ranks,
            &blocks,
            (arena::ImportSpan::WholeBlocks, transport),
            calibration,
            templates,
        )?;
        cost.moved += plan.moved;
        cost.minimum += plan.minimum;
        cost.bound += plan.bound;
        placed.extend(plan.spans);
    }

    let mut tasks = Tasks::new();
    for mut span in placed {
        // The host of a region another host's Storage Server holds; `None` for this host.
        let host = |region: &Region| match region {
            Region::Remote { endpoint, .. } => Some(endpoint.clone()),
            _ => None,
        };
        // Every import runs on each destination's host (receiver-side RDMA READ).
        let runs_on = host(&span.destination);
        let mut here = Here::Neither;
        let mut name = |region: Region, destination: bool| match region {
            // The host that runs the span reaches its own region as its own.
            Region::Remote {
                endpoint, region, ..
            } if runs_on.as_ref() == Some(&endpoint) => *region,
            remote @ Region::Remote { .. } => remote,
            // This host's storage, which the host that runs the span reaches by address,
            // unless the span runs here.
            region => {
                if runs_on.is_some() && !destination {
                    here = Here::Source(transport);
                }
                region
            }
        };
        span.source = name(span.source, false);
        span.destination = name(span.destination, true);
        tasks.entry(runs_on).or_default().push((span, here));
    }
    Ok((tasks, cost))
}

/// Returns every remote destination endpoint in `regions` that holds at least one importing GPU
/// lacking a measured link or cross-host READ rate in `calibration`.
fn unmeasured_remote_endpoints(
    regions: &[PlanRegion],
    calibration: &CopyCosts,
) -> BTreeSet<String> {
    let mut unmeasured = BTreeSet::new();
    for region in regions {
        let source_gpus: Vec<[u8; 16]> = region
            .from
            .values()
            .flat_map(BTreeMap::values)
            .filter_map(|rank| {
                rank.runs.iter().find_map(|run| match run.location {
                    Location::Device { gpu } => Some(gpu),
                    Location::Host { .. } => None,
                })
            })
            .collect();
        let source_host_endpoints: BTreeSet<Option<&str>> = region
            .from
            .values()
            .flat_map(BTreeMap::values)
            .filter(|rank| {
                rank.runs
                    .iter()
                    .any(|run| matches!(run.location, Location::Host { .. }))
            })
            .map(|rank| rank.endpoint.as_deref())
            .collect();
        for rank in region.to_ranks.values() {
            let Some(endpoint) = &rank.endpoint else {
                continue;
            };
            let Some(dst_gpu) = rank.runs.iter().find_map(|run| match run.location {
                Location::Device { gpu } => Some(gpu),
                Location::Host { .. } => None,
            }) else {
                continue;
            };
            let has_read = calibration.bandwidths.reads.iter().any(|read| {
                read.destination == LinkEnd::Device { gpu: dst_gpu } && read.bytes_per_second > 0
            });
            let has_h2d = calibration.bandwidths.links.iter().any(|measured| {
                measured.bytes_per_second > 0
                    && measured.link.source == LinkEnd::Host
                    && measured.link.destination == LinkEnd::Device { gpu: dst_gpu }
            });
            let gpus_covered = source_gpus.iter().all(|&src_gpu| {
                let has_link = calibration.bandwidths.links.iter().any(|measured| {
                    if measured.bytes_per_second == 0 {
                        return false;
                    }
                    let matches_source = match &measured.link.source {
                        LinkEnd::Device { gpu } => *gpu == src_gpu,
                        LinkEnd::Remote { gpu: Some(gpu), .. } => *gpu == src_gpu,
                        _ => false,
                    };
                    matches_source && measured.link.destination == LinkEnd::Device { gpu: dst_gpu }
                });
                has_link || (src_gpu != dst_gpu && has_read)
            });
            let hosts_covered = source_host_endpoints.iter().all(|&src_ep| {
                let has_remote_host_link = src_ep.is_some_and(|src_ep| {
                    calibration.bandwidths.links.iter().any(|measured| {
                        measured.bytes_per_second > 0
                            && measured.link.source
                                == LinkEnd::Remote {
                                    endpoint: src_ep.to_owned(),
                                    gpu: None,
                                }
                            && measured.link.destination == LinkEnd::Device { gpu: dst_gpu }
                    })
                });
                let same_host_h2d = src_ep == Some(endpoint.as_str()) && has_h2d;
                has_remote_host_link || same_host_h2d || has_read
            });
            if !gpus_covered || !hosts_covered {
                unmeasured.insert(endpoint.clone());
            }
        }
    }
    unmeasured
}

/// Helper thread querying a peer Storage Server's real measured [`TransferListing`] via
/// `Request::List` off the main loop before planning a cross-host import targeting GPUs there.
fn measure_peer_at(
    (notifier, secrets): (Notifier, Secrets),
    deployment: String,
    endpoint: String,
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("peer-calibration".into())
        .spawn(move || {
            let result = secrets
                .get(&deployment)
                .ok_or_else(|| {
                    storage::Error::Protocol(format!(
                        "no peer secret of {deployment} was stated, which the peer server \
                         at {endpoint} asks this host to prove"
                    ))
                })
                .and_then(|secret| Client::connect_peer(&endpoint, &deployment, &secret))
                .and_then(|mut client| client.list())
                .map_err(|error| format!("measuring peer calibration at {endpoint}: {error}"))
                .and_then(|listing| match listing.transfer {
                    Some(transfer) => Ok(transfer.bandwidths),
                    None => Err(format!(
                        "the peer Storage Server at {endpoint} has no calibrated Transfer Server"
                    )),
                });
            notifier.send(Notice::PeerCalibration { endpoint, result });
        })?;
    Ok(())
}

/// Outcome of failing to plan a local import: distinguishes benign pre-copy races (a live
/// predecessor request finished before pre-copy started) from genuine lent handoff refusals.
#[derive(Debug, PartialEq, Eq)]
enum LocalImportError {
    PreCopyOwnerGone(&'static str),
    Refused(String),
}

/// Classifies a missing local lender owner/session by whether the import was a lent handoff
/// (`lent == true`, a genuine refusal) or an update pre-copy of a live owner (`lent == false`).
fn local_missing_lender(lent: bool, reason: &'static str) -> LocalImportError {
    if lent {
        LocalImportError::Refused(reason.to_owned())
    } else {
        LocalImportError::PreCopyOwnerGone(reason)
    }
}

/// Logs the refusal of the import of `session`'s pool task `task` (`work`), for `reason`. An
/// import moves a running request's positions to the importing owner, which then computes them
/// again: every refusal is a defect of the move, logged as an error with the request's task,
/// the lender's session and owner, and the reason (a missing region states it and both layouts,
/// [`arena::spans`]). The engine counts the failed import (`hlse_request_import_failures_total`).
fn refused(session: &Session, task: PoolTask, work: &ImportWork, reason: &str) {
    tracing::error!(
        deployment = session.0,
        epoch = session.1,
        queue = ?task.0,
        request = ?task.1,
        lender_session = work.lender.session,
        lender_owner = work.lender.owner.0,
        lender_endpoint = work.lender.endpoint.as_deref(),
        %reason,
        "a handoff's import is refused"
    );
}

/// The one region the pages of a block lie in.
fn region_of(pages: &[NamedPage]) -> std::result::Result<String, String> {
    let mut region: Option<&str> = None;
    for (name, ..) in pages {
        match region {
            Some(held) if held != name => {
                return Err(format!("a handoff's pages lie in {held} and {name}"));
            }
            _ => region = Some(name),
        }
    }
    region
        .map(str::to_owned)
        .ok_or_else(|| "a handoff's pages lie in no region".to_owned())
}

struct LivePeerBorrowConn {
    generation: u64,
    connection: service::Connection,
    next_id: u64,
    left: Option<std::net::IpAddr>,
}

impl LivePeerBorrowConn {
    fn submit(&mut self, request: Request) -> io::Result<u64> {
        let id = self.next_id;
        self.next_id += 1;
        self.connection
            .send(&ClientMessage::Request { id, request })?;
        Ok(id)
    }
}

struct PendingPeerBorrow {
    number: u64,
    generation: u64,
    work: ImportWork,
    deadline: Instant,
}

struct PendingPeerReturn {
    number: u64,
    reason: BorrowRelease,
    is_standing: bool,
    deadline: Instant,
}

struct PeerBorrowLoop {
    endpoint: String,
    deployment: String,
    notifier: Notifier,
    secrets: Secrets,
    stopped: OwnedFd,
    conn: Option<LivePeerBorrowConn>,
    next_generation: u64,
    pending_borrows: HashMap<u64, PendingPeerBorrow>,
    active_borrows: HashMap<u64, u64>,
    pending_returns: HashMap<u64, PendingPeerReturn>,
}

impl PeerBorrowLoop {
    fn connect(&mut self, timeout: Duration) -> std::result::Result<(), String> {
        let secret = self.secrets.get(&self.deployment).ok_or_else(|| {
            format!(
                "no peer secret of {} was stated, which the lender's server asks this host to prove",
                self.deployment
            )
        })?;
        let client = Client::connect_remote_interruptible(
            &self.endpoint,
            Role::Peer {
                deployment: self.deployment.clone(),
            },
            &secret,
            self.stopped.as_fd(),
            timeout,
        )
        .map_err(|error| error.to_string())?;
        let left = hosts::left_from(&client).ok();
        let (connection, _version, next_id, _events) = client
            .into_connection()
            .map_err(|error| error.to_string())?;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        self.conn = Some(LivePeerBorrowConn {
            generation: self.next_generation,
            connection,
            next_id,
            left,
        });
        Ok(())
    }

    /// Drops the broken or timed-out TCP connection and settles every in-flight RPC on it.
    ///
    /// Entries in `active_borrows` keep their old `generation` so their subsequent `Release`
    /// observes the broken connection and reports `returned: false` without ever faking a
    /// `Request::Return` on a reconnected socket.
    fn drop_connection(&mut self, reason: &str) {
        self.conn = None;
        for (_, pending) in self.pending_borrows.drain() {
            self.notifier.send(Notice::Borrowed {
                number: pending.number,
                endpoint: self.endpoint.clone(),
                left: None,
                work: pending.work,
                lent: Err(format!("borrowing the lend at {}: {reason}", self.endpoint)),
            });
        }
        for (_, pending) in self.pending_returns.drain() {
            if pending.is_standing {
                tracing::warn!(
                    endpoint = self.endpoint,
                    %reason,
                    "returning a zero-copy remote lend failed; decode already holds every block"
                );
                self.notifier.send(Notice::Returned {
                    number: pending.number,
                    returned: true,
                });
            } else {
                tracing::warn!(
                    endpoint = self.endpoint,
                    %reason,
                    "returning a handoff's lend failed"
                );
                if pending.reason == BorrowRelease::Complete {
                    self.notifier.send(Notice::Returned {
                        number: pending.number,
                        returned: false,
                    });
                }
            }
        }
    }

    /// Pumps non-blocking socket reads and queued outbox writes, dispatching every completed
    /// `Response` to its matching pending `Borrow` or `Return`.
    fn pump(&mut self) {
        loop {
            let recv = match self.conn.as_mut() {
                Some(live) => live.connection.try_recv_with::<ServerMessage>(),
                None => return,
            };
            match recv {
                Ok(Some((ServerMessage::Response { id, response }, _))) => {
                    self.handle_response(id, response);
                }
                Ok(Some((ServerMessage::Event(_), _))) => {}
                Ok(Some((other, _))) => {
                    self.drop_connection(&format!("unexpected peer message {other:?}"));
                    return;
                }
                Ok(None) => return,
                Err(error) => {
                    self.drop_connection(&error.to_string());
                    return;
                }
            }
        }
    }

    fn handle_response(&mut self, id: u64, response: Response) {
        if let Some(pending) = self.pending_borrows.remove(&id) {
            let left = self.conn.as_ref().and_then(|live| live.left);
            let lent = match response {
                Response::Borrowed { lent } => {
                    self.active_borrows
                        .insert(pending.number, pending.generation);
                    Ok(lent)
                }
                Response::Error { message, .. } => Err(format!(
                    "borrowing the lend at {}: {message}",
                    self.endpoint
                )),
                other => Err(format!(
                    "borrowing the lend at {}: unexpected response {other:?}",
                    self.endpoint
                )),
            };
            self.notifier.send(Notice::Borrowed {
                number: pending.number,
                endpoint: self.endpoint.clone(),
                left: lent.is_ok().then_some(left).flatten(),
                work: pending.work,
                lent,
            });
            return;
        }
        if let Some(pending) = self.pending_returns.remove(&id) {
            let returned = match response {
                Response::Returned => true,
                Response::Error { message, .. } => {
                    tracing::warn!(
                        endpoint = self.endpoint,
                        %message,
                        "returning a handoff's lend failed"
                    );
                    false
                }
                other => {
                    tracing::warn!(
                        endpoint = self.endpoint,
                        ?other,
                        "returning a handoff's lend received an unexpected response"
                    );
                    false
                }
            };
            if pending.is_standing {
                // Decode already holds every prompt block locally from streaming follow, so the
                // zero-page final import completes even if the remote lender already exited.
                self.notifier.send(Notice::Returned {
                    number: pending.number,
                    returned: true,
                });
            } else if pending.reason == BorrowRelease::Complete {
                self.notifier.send(Notice::Returned {
                    number: pending.number,
                    returned,
                });
            }
        }
    }

    fn submit_with_reconnect(
        &mut self,
        request: Request,
    ) -> std::result::Result<(u64, u64, Duration), String> {
        let timeout = request.remote_deadline();
        let was_reused = self.conn.is_some();
        if self.conn.is_none() {
            self.connect(timeout)?;
        }
        if let Some(live) = self.conn.as_mut() {
            match live.submit(request.clone()) {
                Ok(id) => return Ok((id, live.generation, timeout)),
                Err(error) => {
                    let message = error.to_string();
                    self.drop_connection(&message);
                    if !was_reused {
                        return Err(message);
                    }
                }
            }
        }
        // Reconnect once if an idle cached TCP connection closed before the write.
        self.connect(timeout)?;
        let submitted = match self.conn.as_mut() {
            Some(live) => live.submit(request).map(|id| (id, live.generation)),
            None => return Err("peer connection closed immediately after connect".to_owned()),
        };
        match submitted {
            Ok((id, generation)) => Ok((id, generation, timeout)),
            Err(error) => {
                let message = error.to_string();
                self.drop_connection(&message);
                Err(message)
            }
        }
    }

    fn handle_command(&mut self, command: PeerBorrowCommand) {
        match command {
            PeerBorrowCommand::Borrow { number, work } => {
                let request = Request::Borrow {
                    deployment: self.deployment.clone(),
                    session: work.lender.session,
                    owner: work.lender.owner.0,
                };
                match self.submit_with_reconnect(request) {
                    Ok((id, generation, timeout)) => {
                        self.pending_borrows.insert(
                            id,
                            PendingPeerBorrow {
                                number,
                                generation,
                                work,
                                deadline: Instant::now() + timeout,
                            },
                        );
                    }
                    Err(error) => {
                        self.notifier.send(Notice::Borrowed {
                            number,
                            endpoint: self.endpoint.clone(),
                            left: None,
                            work,
                            lent: Err(format!("borrowing the lend at {}: {error}", self.endpoint)),
                        });
                    }
                }
            }
            PeerBorrowCommand::Release {
                number,
                session,
                owner,
                reason,
            } => {
                let borrowed_gen = self.active_borrows.remove(&number);
                let same_conn = borrowed_gen.is_some()
                    && self
                        .conn
                        .as_ref()
                        .is_some_and(|live| Some(live.generation) == borrowed_gen);
                if same_conn && let Some(live) = self.conn.as_mut() {
                    let request = Request::Return {
                        deployment: self.deployment.clone(),
                        session,
                        owner,
                    };
                    let timeout = request.remote_deadline();
                    match live.submit(request) {
                        Ok(id) => {
                            self.pending_returns.insert(
                                id,
                                PendingPeerReturn {
                                    number,
                                    reason,
                                    is_standing: false,
                                    deadline: Instant::now() + timeout,
                                },
                            );
                            return;
                        }
                        Err(error) => {
                            let message = error.to_string();
                            self.drop_connection(&message);
                            tracing::warn!(
                                endpoint = self.endpoint,
                                %message,
                                "returning a handoff's lend failed"
                            );
                        }
                    }
                }
                if reason == BorrowRelease::Complete {
                    self.notifier.send(Notice::Returned {
                        number,
                        returned: false,
                    });
                }
            }
            PeerBorrowCommand::ReturnStanding {
                number,
                session,
                owner,
            } => {
                let request = Request::Return {
                    deployment: self.deployment.clone(),
                    session,
                    owner,
                };
                match self.submit_with_reconnect(request) {
                    Ok((id, _generation, timeout)) => {
                        self.pending_returns.insert(
                            id,
                            PendingPeerReturn {
                                number,
                                reason: BorrowRelease::Complete,
                                is_standing: true,
                                deadline: Instant::now() + timeout,
                            },
                        );
                    }
                    Err(error) => {
                        tracing::warn!(
                            endpoint = self.endpoint,
                            session,
                            owner,
                            %error,
                            "returning a zero-copy remote lend failed; decode already holds every block"
                        );
                        self.notifier.send(Notice::Returned {
                            number,
                            returned: true,
                        });
                    }
                }
            }
        }
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.pending_borrows
            .values()
            .map(|pending| pending.deadline)
            .chain(
                self.pending_returns
                    .values()
                    .map(|pending| pending.deadline),
            )
            .min()
    }
}

fn drain_wake(wake: &OwnedFd) {
    let mut scratch = [0_u8; 64];
    while rustix::io::read(wake, &mut scratch).is_ok_and(|read| read > 0) {}
}

/// Event-driven worker loop owning one persistent multiplexed peer TCP connection for
/// `(endpoint, deployment)`.
#[expect(
    clippy::too_many_arguments,
    reason = "worker thread owns all peer channel endpoints and lifecycle flags directly"
)]
fn run_peer_borrow_channel(
    endpoint: String,
    deployment: String,
    notifier: Notifier,
    secrets: Secrets,
    rx: mpsc::Receiver<PeerBorrowCommand>,
    wake_reader: OwnedFd,
    stopped: OwnedFd,
    closing: Arc<AtomicBool>,
) {
    let mut state = PeerBorrowLoop {
        endpoint,
        deployment,
        notifier,
        secrets,
        stopped,
        conn: None,
        next_generation: 0,
        pending_borrows: HashMap::new(),
        active_borrows: HashMap::new(),
        pending_returns: HashMap::new(),
    };

    loop {
        if closing.load(Ordering::Acquire) {
            return;
        }
        state.pump();
        loop {
            if closing.load(Ordering::Acquire) {
                return;
            }
            match rx.try_recv() {
                Ok(command) => state.handle_command(command),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        }
        state.pump();

        if let Some(deadline) = state.next_deadline()
            && Instant::now() >= deadline
        {
            state.drop_connection("timed out waiting for peer storage server");
            continue;
        }

        let timeout = state.next_deadline().map(|deadline| {
            let remaining = deadline.saturating_duration_since(Instant::now());
            Timespec::try_from(remaining).unwrap_or_default()
        });
        if let Some(live) = state.conn.as_ref() {
            let conn_fd = live.connection.as_fd();
            let mut flags = PollFlags::IN;
            if live.connection.wants_write() {
                flags |= PollFlags::OUT;
            }
            let mut fds = [
                PollFd::new(&conn_fd, flags),
                PollFd::new(&wake_reader, PollFlags::IN),
            ];
            let _ = poll(&mut fds, timeout.as_ref());
        } else {
            let mut fds = [PollFd::new(&wake_reader, PollFlags::IN)];
            let _ = poll(&mut fds, None);
        }
        drain_wake(&wake_reader);
    }
}

/// Long-lived helper thread for one cross-host streaming follow (`Output::FollowRemote`):
/// connects ONCE to `endpoint`, opens ONE borrow via `Client::follow`, pumps `Event::FollowBatch`
/// and `Event::FollowEnded` notices to the main loop, and sends ONE `Client::give_back` only
/// after `stop` fires (when `Output::StopFollowRemote` signals no batch transfer reads it).
fn follow_at(
    (notifier, secrets): (Notifier, Secrets),
    (deployment, task): (String, PoolTask),
    (endpoint, session, owner): (String, u32, u64),
    stop: OwnedFd,
) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lend-follow".into())
        .spawn(move || {
            let opened: Result<(Client, Lent)> = secrets
                .get(&deployment)
                .ok_or_else(|| {
                    storage::Error::Protocol(format!(
                        "no peer secret of {deployment} was stated, which the lender's server \
                         asks this host to prove"
                    ))
                })
                .and_then(|secret| Client::connect_peer(&endpoint, &deployment, &secret))
                .and_then(|mut client| {
                    let lent = client.follow(deployment.clone(), session, owner)?;
                    Ok((client, lent))
                });
            let mut client = match opened {
                Ok((client, lent)) => {
                    notifier.send(Notice::FollowRemoteStarted {
                        deployment: deployment.clone(),
                        task,
                        endpoint: endpoint.clone(),
                        left: hosts::left_from(&client).ok(),
                        lent: Ok(lent),
                    });
                    client
                }
                Err(error) => {
                    notifier.send(Notice::FollowRemoteStarted {
                        deployment,
                        task,
                        endpoint: endpoint.clone(),
                        left: None,
                        lent: Err(format!("following the owner at {endpoint}: {error}")),
                    });
                    return;
                }
            };

            let mut lender_ended = false;
            let mut connection_broken = false;
            loop {
                match client.wait_next_event(Some(stop.as_fd()), None) {
                    Ok(Wait::Done((
                        Event::FollowBatch {
                            session: s,
                            owner: o,
                            pages,
                            ranks,
                            ..
                        },
                        _,
                    ))) if s == session && o == owner => {
                        notifier.send(Notice::FollowRemoteBatch {
                            deployment: deployment.clone(),
                            task,
                            ranks,
                            pages,
                        });
                    }
                    Ok(Wait::Done((
                        Event::FollowEnded {
                            session: s,
                            owner: o,
                            ..
                        },
                        _,
                    ))) if s == session && o == owner => {
                        lender_ended = true;
                        notifier.send(Notice::FollowRemoteEnded {
                            deployment: deployment.clone(),
                            task,
                        });
                        break;
                    }
                    Ok(Wait::Done(_)) | Ok(Wait::TimedOut) => {}
                    Ok(Wait::Interrupted) => break,
                    Err(error) => {
                        tracing::warn!(
                            endpoint,
                            %error,
                            "cross-host streaming follow connection ended before completion"
                        );
                        connection_broken = true;
                        notifier.send(Notice::FollowRemoteEnded {
                            deployment: deployment.clone(),
                            task,
                        });
                        break;
                    }
                }
            }

            // If the lender finished committing while the final batch may still be reading over
            // RDMA, keep the borrow open until `StopFollowRemote` (or quarantine stop proof)
            // explicitly writes to `stop`. Dropping `Stop` without writing (e.g. predecessor
            // switchover retirement while quarantined) delivers EOF (`read == 0`), so this thread
            // closes its TCP socket WITHOUT sending `Request::Return`, preserving lender-side
            // revocation safety while remote reads may still be in flight.
            if lender_ended && !connection_broken {
                let mut fds = [::service::readable_fd(stop.as_raw_fd())];
                let _ = ::service::wait_ready(&mut fds, None);
            }
            let explicit_stop = if connection_broken {
                false
            } else {
                let mut byte = [0_u8; 1];
                loop {
                    match rustix::io::read(&stop, &mut byte) {
                        Ok(n) => break n > 0,
                        Err(rustix::io::Errno::INTR) => continue,
                        Err(_) => break false,
                    }
                }
            };
            if explicit_stop && let Err(error) = client.give_back(deployment, session, owner) {
                tracing::warn!(endpoint, %error, "returning a cross-host follow borrow failed");
            }
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lender's group spans two hosts and the import's destination is a replica on the host
    /// that is not the lender's. The lender's server states its own ranks without an endpoint
    /// and the other host's ranks at the endpoint it names that host by. The importing host
    /// reaches the lender's ranks at the lender's endpoint and reads the ranks stated at its own
    /// endpoint as its own storage; a rank of a third host stays that host's.
    #[test]
    fn a_lenders_ranks_on_the_importing_host_are_that_hosts_own() {
        const LENDER: &str = "10.0.0.1:7000";
        const HERE: &str = "10.0.0.2:7000";
        const THIRD: &str = "10.0.0.3:7000";

        let rank = |part: u32, endpoint: Option<&str>| LentRank {
            region: "kv".to_owned(),
            part,
            endpoint: endpoint.map(str::to_owned),
            runs: Vec::new(),
            layout: None,
            host_part: None,
        };
        let lent = vec![rank(0, None), rank(1, Some(HERE)), rank(2, Some(THIRD))];

        let hosts = |here: Option<&str>| -> Vec<Option<String>> {
            sources_of(lent.clone(), LENDER, here)["kv"]
                .values()
                .map(|rank| rank.endpoint.clone())
                .collect()
        };

        assert_eq!(
            hosts(Some(HERE)),
            [Some(LENDER.to_owned()), None, Some(THIRD.to_owned())]
        );
        // A host no other host reaches is named by no endpoint: every stated rank is another's.
        assert_eq!(
            hosts(None),
            [
                Some(LENDER.to_owned()),
                Some(HERE.to_owned()),
                Some(THIRD.to_owned())
            ]
        );
    }

    #[test]
    fn missing_local_lender_distinguishes_precopy_race_from_lent_handoff_refusal() {
        assert_eq!(
            local_missing_lender(false, "the lender's owner is gone"),
            LocalImportError::PreCopyOwnerGone("the lender's owner is gone")
        );
        assert_eq!(
            local_missing_lender(false, "the lender's session is gone"),
            LocalImportError::PreCopyOwnerGone("the lender's session is gone")
        );
        assert_eq!(
            local_missing_lender(true, "the lender's owner is gone"),
            LocalImportError::Refused("the lender's owner is gone".to_owned())
        );
        assert_eq!(
            local_missing_lender(true, "the lender's session is gone"),
            LocalImportError::Refused("the lender's session is gone".to_owned())
        );
    }

    /// Regression test (`HANDOFF.md:1125-1129`):
    /// 1. When an import targets a remote importing rank whose GPU has no measured bandwidth yet,
    ///    `schedule_import_plan` does NOT fabricate a minimum-read-rate fallback; it queries that
    ///    peer Storage Server's real `TransferListing` off the main loop via `Request::List` and
    ///    then computes the copy manifest off the main loop on the import planner's thread.
    /// 2. When a peer Storage Server has no calibrated Transfer Server, the import is cleanly
    ///    refused without fabricating any link bandwidth or leaving pending state behind.
    #[test]
    fn unmeasured_remote_endpoint_is_queried_off_main_loop_and_planned_by_the_import_planner() {
        use std::os::fd::AsRawFd as _;
        use std::sync::Arc;

        use storage::manifest::Segment;
        use storage::manifest::pages::{EntryField, Part};
        use storage::manifest::region::IndexRange as Indices;
        use storage::protocol::{
            ArenaClass, ArenaPage, Key, Link, LinkBandwidth, PeerSecret, ReadBandwidth,
            Request as ServerRequest, Response as ServerResponse, Role, UnitLayout, UnitRun,
        };
        use storage::runtime::RequestId;
        use storage::{Claimant, ServerSettings};

        use crate::server::Control;
        use crate::server::tests::{bound, hello, running, server_on, transfer_server};

        let secret = PeerSecret([0x7C; 32]);
        let local_gpu = [0x21u8; 16];
        let remote_gpu = [0x32u8; 16];

        // Start a real peer Storage Server on TCP with a calibrated Transfer Server reporting
        // a real cross-host `ReadBandwidth` for `remote_gpu`.
        let dir = tempfile::tempdir().unwrap();
        let peer_sock = dir.path().join("peer.sock");
        let (peer_listener, peer_lock) = bound(&peer_sock);
        let peer_tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer_server = server_on(peer_listener);
        let peer_endpoint = match peer_server.listen_tcp(peer_tcp).unwrap() {
            ::service::Endpoint::Tcp { host, port } => format!("{host}:{port}"),
            other => panic!("expected TCP endpoint, got {other:?}"),
        };
        let peer_transfer_stream = transfer_server(&mut peer_server);
        let peer_control = Arc::new(Control::new().unwrap());
        let peer_thread = running(peer_server, Arc::clone(&peer_control), peer_lock);

        let mut peer_transfer = hello(peer_transfer_stream);
        let (resp, _) = peer_transfer
            .call(
                &ServerRequest::Measured {
                    bandwidths: storage::protocol::Bandwidths {
                        links: vec![LinkBandwidth {
                            link: Link {
                                source: LinkEnd::Device { gpu: remote_gpu },
                                destination: LinkEnd::Device { gpu: remote_gpu },
                            },
                            bytes_per_second: 100_000_000_000,
                        }],
                        ends: Vec::new(),
                        reads: vec![ReadBandwidth {
                            destination: LinkEnd::Device { gpu: remote_gpu },
                            bytes_per_second: 12_500_000_000,
                        }],
                        pools: Vec::new(),
                        rows: Vec::new(),
                    },
                    contexts: Vec::new(),
                    platform: None,
                    granularities: vec![(remote_gpu, 1024)],
                },
                &[],
            )
            .unwrap();
        assert!(matches!(resp, ServerResponse::Noted));

        let mut peer_head = Client::connect(
            &peer_sock,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let _ = peer_head
            .claim(Claimant::Head, 0, Vec::new(), Vec::new())
            .unwrap();
        peer_head.admit_peers(secret).unwrap();

        // Build minimal valid 1-layer 2-head attention layouts: lender 1 local rank (2 heads) ->
        // importer 2 ranks (rank 0 local on `local_gpu`, rank 1 remote on `remote_gpu`).
        let make_rank = |key_byte: u8,
                         gpu: [u8; 16],
                         endpoint: Option<&str>,
                         head_start: u64,
                         head_count: u64| {
            let class = ArenaClass {
                class: 0,
                positions: 4,
                pages: vec![ArenaPage {
                    bytes: 256,
                    parts: vec![Part {
                        offset: 0,
                        per_page: 4,
                        entry_bytes: head_count * 16,
                        fields: vec![EntryField {
                            tensor: "kv/0/keys/0".into(),
                            dtype: "bfloat16".into(),
                            element: 2,
                            offset: 0,
                            entry: vec![2, 8],
                            dims: vec!["h".into(), "d".into()],
                            units: vec![1, 0],
                            held: vec![
                                vec![Segment {
                                    span: Indices::range(head_start, head_count),
                                    local: 0,
                                }],
                                vec![Segment {
                                    span: Indices::range(0, 8),
                                    local: 0,
                                }],
                            ],
                            strides: vec![8, 1],
                        }],
                        scaled: false,
                        local: false,
                    }],
                }],
                scales: Vec::new(),
            };
            Rank {
                endpoint: endpoint.map(str::to_owned),
                runs: vec![UnitRun {
                    field: "arena/0".into(),
                    key: Key([key_byte; 32]),
                    location: Location::Device { gpu },
                    first: 0,
                    count: 4,
                    offset: 0,
                    bytes: 512,
                }],
                layout: Some(UnitLayout { paged: vec![class] }),
                host_part: None,
            }
        };

        let make_region = |endpoint: &str| {
            let mut from_ranks = BTreeMap::new();
            from_ranks.insert(0, Arc::new(make_rank(1, local_gpu, None, 0, 2)));
            let mut to_ranks = BTreeMap::new();
            to_ranks.insert(0, Arc::new(make_rank(2, local_gpu, None, 0, 1)));
            to_ranks.insert(1, Arc::new(make_rank(3, remote_gpu, Some(endpoint), 1, 1)));
            PlanRegion {
                to_region: "kv".into(),
                from: [("kv".to_owned(), from_ranks)].into(),
                to_ranks,
                pages: vec![ImportPage {
                    class: 0,
                    position: 0,
                    reads: vec![(0, vec![("kv".into(), 0, 256)])],
                    destination: vec![("kv".into(), 0, 256)],
                }],
            }
        };

        let mut sessions = Sessions::new(&ServerSettings::default()).unwrap();
        sessions.secrets.set("model", secret);

        // Local calibration only knows `local_gpu`, NOT `remote_gpu`.
        let local_bandwidths = Bandwidths {
            links: vec![LinkBandwidth {
                link: Link {
                    source: LinkEnd::Device { gpu: local_gpu },
                    destination: LinkEnd::Device { gpu: local_gpu },
                },
                bytes_per_second: 100_000_000_000,
            }],
            reads: vec![ReadBandwidth {
                destination: LinkEnd::Device { gpu: local_gpu },
                bytes_per_second: 5_000_000_000,
            }],
            ..Bandwidths::default()
        };
        let local_cal = &Arc::new(CopyCosts {
            bandwidths: local_bandwidths,
            task_ns: None,
        });

        let dummy_work = ImportWork {
            memory: "kv".into(),
            lender: Lender {
                endpoint: None,
                session: 1,
                owner: OwnerId(1),
            },
            lender_memory: Some("kv".into()),
            lender_epoch: None,
            pages: Vec::new(),
            lent: true,
            follow: false,
            transport: TransportCode(0),
        };
        let session = ("model".to_owned(), 2);
        let task = ((2, 0), RequestId(1));
        let number = 10;
        sessions
            .in_flight
            .running
            .insert(number, Running::new(session.clone(), task, Vec::new()));

        // Scheduling the import must NOT block or fabricate a link: it parks the plan and starts
        // an off-main-loop `peer-calibration` query against `peer_endpoint`.
        sessions.schedule_import_plan(
            number,
            PendingImportPlan {
                session: session.clone(),
                task,
                work: dummy_work.clone(),
                priority: Priority::Request,
                local_heads: None,
                waiting: None,
            },
            vec![make_region(&peer_endpoint)],
            local_cal,
        );
        assert!(sessions.in_flight.measuring_peers.contains(&peer_endpoint));
        assert!(
            sessions
                .in_flight
                .pending_plans
                .get(&number)
                .unwrap()
                .is_waiting_calibration()
        );
        assert!(!sessions.peer_weights_idle());

        // Pump notices from `sessions.wake()` until `Notice::ImportPlanned` produces a transfer.
        let wait_notice = |sessions: &Sessions| {
            let mut fds = [::service::readable_fd(sessions.wake().as_raw_fd())];
            ::service::wait_ready(&mut fds, Some(Duration::from_secs(5))).unwrap();
            sessions.take_notices()
        };

        let mut dispatch = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while dispatch.is_none() && Instant::now() < deadline {
            for pending in wait_notice(&sessions) {
                if let Some(d) = sessions.prepare_notice(pending, false, local_cal, None) {
                    dispatch = Some(d);
                }
            }
        }
        assert!(
            sessions.peer_calibrations.contains_key(&peer_endpoint),
            "peer calibration must be populated from peer TransferListing"
        );
        match dispatch.expect("off-main-loop planning must yield Dispatch::Transfer") {
            Dispatch::Transfer {
                number: dispatched,
                local,
                remote,
                ..
            } => {
                assert_eq!(dispatched, number);
                assert!(local.is_some_and(|spans| !spans.is_empty()));
                assert!(
                    remote
                        .0
                        .iter()
                        .any(|(ep, spans)| ep == &peer_endpoint && !spans.is_empty()),
                    "remote importing rank must produce spans routed to {peer_endpoint}"
                );
            }
            _ => panic!("expected Dispatch::Transfer"),
        }
        assert!(sessions.peer_weights_idle());

        // Negative case: a peer server with NO Transfer Server must refuse the import cleanly
        // without fabricating any link bandwidth.
        let uncal_sock = dir.path().join("uncal.sock");
        let (uncal_listener, uncal_lock) = bound(&uncal_sock);
        let uncal_tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut uncal_server = server_on(uncal_listener);
        let uncal_endpoint = match uncal_server.listen_tcp(uncal_tcp).unwrap() {
            ::service::Endpoint::Tcp { host, port } => format!("{host}:{port}"),
            other => panic!("expected TCP endpoint, got {other:?}"),
        };
        let uncal_control = Arc::new(Control::new().unwrap());
        let uncal_thread = running(uncal_server, Arc::clone(&uncal_control), uncal_lock);
        let mut uncal_head = Client::connect(
            &uncal_sock,
            Role::Head {
                deployment: "model".into(),
                epoch: 0,
                generation: 0,
                claim: None,
            },
        )
        .unwrap();
        let _ = uncal_head
            .claim(Claimant::Head, 0, Vec::new(), Vec::new())
            .unwrap();
        uncal_head.admit_peers(secret).unwrap();

        let number_fail = 11;
        let task_fail = ((2, 0), RequestId(2));
        sessions.in_flight.running.insert(
            number_fail,
            Running::new(session.clone(), task_fail, Vec::new()),
        );
        sessions.schedule_import_plan(
            number_fail,
            PendingImportPlan {
                session,
                task: task_fail,
                work: dummy_work,
                priority: Priority::Request,
                local_heads: None,
                waiting: None,
            },
            vec![make_region(&uncal_endpoint)],
            local_cal,
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while !sessions.peer_weights_idle() && Instant::now() < deadline {
            for pending in wait_notice(&sessions) {
                assert!(
                    sessions
                        .prepare_notice(pending, false, local_cal, None)
                        .is_none(),
                    "uncalibrated peer import must be refused, not dispatched"
                );
            }
        }
        assert!(sessions.peer_weights_idle());
        assert!(!sessions.in_flight.running.contains_key(&number_fail));
        assert!(!sessions.peer_calibrations.contains_key(&uncal_endpoint));

        drop(uncal_head);
        uncal_control.stop();
        assert!(!uncal_thread.join().unwrap().0);
        drop(peer_head);
        drop(peer_transfer);
        peer_control.stop();
        assert!(!peer_thread.join().unwrap().0);
    }

    /// A transferred lend's import reads the regions its transfer recorded, by part, and refuses
    /// a page of a region the record does not describe: the lender's epoch, which placed it,
    /// retired.
    #[test]
    fn a_transferred_lend_is_read_from_its_recorded_ranks() {
        let part = arena::host_rank("switch", 0, None, (8, 512), Vec::new());
        let regions: BTreeMap<String, BTreeMap<u32, Rank>> = [(
            "switch".to_owned(),
            [(0, part.clone())].into_iter().collect(),
        )]
        .into_iter()
        .collect();
        let page = |region: &str| ImportPage {
            class: 0,
            position: 0,
            reads: vec![(0, vec![(region.to_owned(), 0, 512)])],
            destination: vec![("arena".to_owned(), 0, 512)],
        };

        let source = transferred_sources(&regions, &[page("switch")]).unwrap();
        assert_eq!(*source["switch"][&0], part);

        let refused = transferred_sources(&regions, &[page("arena 1")]).unwrap_err();
        assert!(
            matches!(&refused, LocalImportError::Refused(reason) if reason.contains("arena 1")),
            "{refused:?}"
        );
    }

    /// An importing block reads the lent blocks that hold its request positions: the block at
    /// its own position when both sides' blocks hold as many positions (an overwritten class's
    /// too), the one block holding it when the importer's blocks are smaller, every block it
    /// spans when they are larger, none past the lender's last block, and a refusal when a block
    /// it needs before that is not lent.
    #[test]
    fn importing_blocks_read_the_lent_blocks_holding_their_positions() {
        let page = |position: u32| vec![("kv".to_owned(), u64::from(position) * 1024, 1024)];
        let lent = |held: &'static [u32]| {
            move |position: u32| held.contains(&position).then(|| page(position))
        };
        let read = |at: u32, sizes: (u32, u32), last: u32, held: &'static [u32]| {
            covering_reads((0, at), sizes, last, lent(held)).map(|reads| {
                reads
                    .into_iter()
                    .map(|(position, _)| position)
                    .collect::<Vec<_>>()
            })
        };
        // Equal sizes, and an overwritten class (0 positions a block on both sides).
        assert_eq!(read(5, (64, 64), 9, &[5]), Ok(vec![5]));
        assert_eq!(read(1, (0, 0), 1, &[1]), Ok(vec![1]));
        // Blocks of 32 from blocks of 64: blocks 6 and 7 both read block 3.
        assert_eq!(read(6, (32, 64), 4, &[3]), Ok(vec![3]));
        assert_eq!(read(7, (32, 64), 4, &[3]), Ok(vec![3]));
        // Blocks of 64 from blocks of 32: block 3 reads blocks 6 and 7, and a last block past
        // the lender's last one reads what the lender holds of it.
        assert_eq!(read(3, (64, 32), 9, &[6, 7]), Ok(vec![6, 7]));
        assert_eq!(read(4, (64, 32), 8, &[8]), Ok(vec![8]));
        // A block past the lender's last one, and a lent block missing inside the range.
        assert!(read(5, (64, 32), 9, &[]).is_err());
        assert!(read(3, (64, 32), 9, &[6]).is_err());
    }

    /// Regression test: a multi-class handoff swapped to per-class switch-time host regions
    /// (`host kv 0` describing class 0, `host kv 1` describing class 1) places all host regions in
    /// `PlanRegion::from` while each `ImportPage` reads only its own class's host region.
    /// `compute_import_tasks` must validate `page.class` only against the source regions that
    /// `page.reads` references (and the destination region), while still refusing an `ImportPage`
    /// that genuinely reads from a source region lacking its class.
    #[test]
    fn compute_import_tasks_accepts_per_class_host_regions_in_multi_class_handoff() {
        use storage::manifest::Segment;
        use storage::manifest::pages::{EntryField, Part};
        use storage::manifest::region::IndexRange as Indices;
        use storage::protocol::{
            ArenaClass, ArenaPage, Key, Link, LinkBandwidth, ReadBandwidth, UnitLayout, UnitRun,
        };

        let gpu = [0x44u8; 16];
        let make_class = |class: u8, tensor: &str| ArenaClass {
            class,
            positions: 4,
            pages: vec![ArenaPage {
                bytes: 256,
                parts: vec![Part {
                    offset: 0,
                    per_page: 4,
                    entry_bytes: 32,
                    fields: vec![EntryField {
                        tensor: tensor.into(),
                        dtype: "bfloat16".into(),
                        element: 2,
                        offset: 0,
                        entry: vec![2, 8],
                        dims: vec!["h".into(), "d".into()],
                        units: vec![1, 0],
                        held: vec![
                            vec![Segment {
                                span: Indices::range(0, 2),
                                local: 0,
                            }],
                            vec![Segment {
                                span: Indices::range(0, 8),
                                local: 0,
                            }],
                        ],
                        strides: vec![8, 1],
                    }],
                    scaled: false,
                    local: false,
                }],
            }],
            scales: Vec::new(),
        };

        let host_rank = |key_byte: u8, class: u8, tensor: &str| Rank {
            endpoint: None,
            runs: vec![UnitRun {
                field: format!("host/{class}"),
                key: Key([key_byte; 32]),
                location: Location::Host { numa_node: Some(0) },
                first: 0,
                count: 4,
                offset: 0,
                bytes: 256,
            }],
            layout: Some(UnitLayout {
                paged: vec![make_class(class, tensor)],
            }),
            host_part: Some(format!("host kv {class}")),
        };

        let dest_rank = Rank {
            endpoint: None,
            runs: vec![UnitRun {
                field: "arena/0".into(),
                key: Key([9u8; 32]),
                location: Location::Device { gpu },
                first: 0,
                count: 8,
                offset: 0,
                bytes: 256,
            }],
            layout: Some(UnitLayout {
                paged: vec![make_class(0, "kv/0/keys/0"), make_class(1, "kv/1/keys/0")],
            }),
            host_part: None,
        };

        let from: arena::Lender = [
            (
                "host kv 0".to_owned(),
                [(0, Arc::new(host_rank(1, 0, "kv/0/keys/0")))].into(),
            ),
            (
                "host kv 1".to_owned(),
                [(0, Arc::new(host_rank(2, 1, "kv/1/keys/0")))].into(),
            ),
        ]
        .into();
        let to_ranks: arena::RankMap = [(0, Arc::new(dest_rank))].into();
        let calibration = Arc::new(CopyCosts {
            bandwidths: Bandwidths {
                links: vec![LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Host,
                        destination: LinkEnd::Device { gpu },
                    },
                    bytes_per_second: 50_000_000_000,
                }],
                reads: vec![ReadBandwidth {
                    destination: LinkEnd::Device { gpu },
                    bytes_per_second: 50_000_000_000,
                }],
                ..Bandwidths::default()
            },
            task_ns: None,
        });

        let ok_input = PlanInput {
            regions: vec![PlanRegion {
                to_region: "kv".into(),
                from: from.clone(),
                to_ranks: to_ranks.clone(),
                pages: vec![
                    ImportPage {
                        class: 0,
                        position: 0,
                        reads: vec![(0, vec![("host kv 0".into(), 0, 256)])],
                        destination: vec![("kv".into(), 0, 256)],
                    },
                    ImportPage {
                        class: 1,
                        position: 0,
                        reads: vec![(0, vec![("host kv 1".into(), 0, 256)])],
                        destination: vec![("kv".into(), 256, 256)],
                    },
                ],
            }],
            transport: TransportCode(0),
            calibration: Arc::clone(&calibration),
        };
        let mut templates = arena::TemplateCache::default();
        let (tasks, cost) = compute_import_tasks(&ok_input, &mut templates)
            .expect("per-class switch-time host regions must plan cleanly for both classes");
        assert!(
            tasks.get(&None).is_some_and(|spans| spans.len() >= 2),
            "expected local host->device copy spans for both classes, got {tasks:?}"
        );
        assert!(cost.moved > 0);

        // Reading class 0 from `host kv 1` (which describes only class 1) must still be refused.
        let bad_input = PlanInput {
            regions: vec![PlanRegion {
                to_region: "kv".into(),
                from,
                to_ranks,
                pages: vec![ImportPage {
                    class: 0,
                    position: 0,
                    reads: vec![(0, vec![("host kv 1".into(), 0, 256)])],
                    destination: vec![("kv".into(), 0, 256)],
                }],
            }],
            transport: TransportCode(0),
            calibration,
        };
        let err = compute_import_tasks(&bad_input, &mut templates)
            .expect_err("reading class 0 from a host region describing only class 1 must fail");
        assert!(
            err.contains("host kv 1") && err.contains("class 0"),
            "unexpected error: {err}"
        );
    }

    /// Regression: when `follow_at` fails to open a cross-host follow (`Err`),
    /// `follow_remote_started` immediately removes the dead `RemoteFollowState` from
    /// `SessionsInFlight::remote_follows` so `Sessions::prove_empty()` is never blocked, and
    /// `Sessions::in_flight_summary()` reports the exact non-empty sub-field while active.
    #[test]
    fn follow_remote_started_error_clears_remote_follows_immediately() {
        use storage::runtime::RequestId;

        let mut sessions = Sessions::new(&storage::ServerSettings::default()).unwrap();
        let task = ((1, 0), RequestId(42));
        let (stop, _stopped) = hosts::Stop::new().unwrap();
        sessions.in_flight.remote_follows.insert(
            ("model".to_owned(), task),
            RemoteFollowState {
                endpoint: "127.0.0.1:9000".to_owned(),
                here: None,
                source: BTreeMap::new(),
                pages: BTreeMap::new(),
                stop,
                stop_requested: false,
            },
        );
        assert!(sessions.prove_empty().is_none());
        assert_eq!(
            sessions.in_flight_summary().as_deref(),
            Some("sessions(remote_follows=1)")
        );

        sessions.follow_remote_started(
            "model".to_owned(),
            task,
            ("127.0.0.1:9000".to_owned(), None),
            Err("no running owner stands to follow".to_owned()),
        );
        assert!(
            sessions.prove_empty().is_some(),
            "failed follow open must remove the dead RemoteFollowState immediately"
        );
        assert_eq!(sessions.in_flight_summary(), None);

        // A late `StopFollowRemote` notice is idempotent.
        sessions.stop_follow_remote("model".to_owned(), task);
        assert!(sessions.prove_empty().is_some());
    }

    /// Regression (E02 multi-host `tp8 -> dp4tep2`):
    /// 1. `host_lender_ranks` must preserve each placed rank's `endpoint` (local `None` for head
    ///    host ranks `0..4`, remote `Some(WORKER)` for peer host ranks `4..8`) so when `WORKER`
    ///    borrows the lend, `sources_of` resolves `0..4` to `Some(HEAD)` (RDMA READ from head)
    ///    and `4..8` to `None` (local H2D on `WORKER`), never asking `HEAD` to expose ranks
    ///    `4..8`.
    /// 2. `transfer_host_lends` must return `0` for a multi-host epoch (`rank.endpoint.is_some()`)
    ///    so peer worker-host `host kv` parts stay alive until active lends return.
    #[test]
    fn multi_host_lender_preserves_peer_host_part_endpoints_and_skips_host_transfer() {
        use std::collections::BTreeSet;
        use storage::manifest::Segment;
        use storage::manifest::pages::{EntryField, Part};
        use storage::manifest::region::IndexRange as Indices;
        use storage::protocol::{ArenaClass, ArenaPage, Key, UnitLayout, UnitRun};

        const HEAD: &str = "10.0.0.1:7000";
        const WORKER: &str = "10.0.0.2:7000";

        let mut sessions = Sessions::new(&storage::ServerSettings::default()).unwrap();
        let class0 = ArenaClass {
            class: 0,
            positions: 64,
            pages: vec![ArenaPage {
                bytes: 256,
                parts: vec![Part {
                    offset: 0,
                    per_page: 64,
                    entry_bytes: 4,
                    fields: vec![EntryField {
                        tensor: "kv/0/keys".into(),
                        dtype: "bfloat16".into(),
                        element: 2,
                        offset: 0,
                        entry: vec![2],
                        dims: vec!["h".into()],
                        units: vec![1],
                        held: vec![vec![Segment {
                            span: Indices::range(0, 2),
                            local: 0,
                        }]],
                        strides: vec![1],
                    }],
                    scaled: false,
                    local: false,
                }],
            }],
            scales: Vec::new(),
        };

        sessions.persistent.host_regions.insert(
            ("dep".to_owned(), "host kv 0".to_owned()),
            crate::server::sessions::HostRegionRecord {
                limit: 16,
                unit_bytes: 256,
                part_bytes: 256,
                retiring: false,
                parts: BTreeMap::new(),
                reservations: BTreeMap::new(),
                active: None,
                created_by_epoch: None,
                admission_failed: false,
            },
        );

        for part in 0..8u32 {
            let endpoint = (part >= 4).then(|| WORKER.to_owned());
            let rank = Rank {
                endpoint,
                runs: vec![UnitRun {
                    field: format!("arena/{part}"),
                    key: Key([part as u8 + 1; 32]),
                    location: storage::Location::Device {
                        gpu: [part as u8 + 1; 16],
                    },
                    first: 0,
                    count: 16,
                    offset: 0,
                    bytes: 256,
                }],
                layout: Some(UnitLayout {
                    paged: vec![class0.clone()],
                }),
                host_part: None,
            };
            sessions.places.insert(
                (
                    "dep".to_owned(),
                    Some(1),
                    "kv".to_owned(),
                    "kv".to_owned(),
                    part,
                ),
                Arc::new(rank),
            );
        }

        let host_ranks = sessions
            .host_lender_ranks("dep", (1, "kv"), "host kv 0", &BTreeSet::from([0]))
            .expect("host_lender_ranks must resolve all 8 distributed ranks");
        assert_eq!(host_ranks.len(), 8);
        for part in 0..4u32 {
            assert_eq!(host_ranks[&part].endpoint, None);
            assert_eq!(host_ranks[&part].host_part.as_deref(), Some("host kv 0"));
        }
        for part in 4..8u32 {
            assert_eq!(host_ranks[&part].endpoint.as_deref(), Some(WORKER));
            assert_eq!(host_ranks[&part].host_part.as_deref(), Some("host kv 0"));
        }

        let lent: Vec<LentRank> = host_ranks
            .into_iter()
            .map(|(part, rank)| LentRank {
                region: "host kv 0".to_owned(),
                part,
                endpoint: rank.endpoint,
                runs: rank.runs,
                layout: rank.layout,
                host_part: rank.host_part,
            })
            .collect();
        let worker_sources = sources_of(lent, HEAD, Some(WORKER));
        let resolved = &worker_sources["host kv 0"];
        for part in 0..4u32 {
            assert_eq!(
                resolved[&part].endpoint.as_deref(),
                Some(HEAD),
                "worker must read head host parts 0..4 over RDMA from HEAD"
            );
        }
        for part in 4..8u32 {
            assert_eq!(
                resolved[&part].endpoint, None,
                "worker must read its own host parts 4..8 locally without asking HEAD"
            );
        }

        assert_eq!(
            sessions.transfer_host_lends("dep", 1, 2),
            0,
            "multi-host epoch with remote ranks must not transfer host lends away prematurely"
        );
    }

    fn mock_peer_accept(
        listener: &std::net::TcpListener,
        secret: &storage::protocol::PeerSecret,
    ) -> service::Connection {
        use storage::protocol::Welcome;

        const NONCE: [u8; 32] = [0x42; 32];
        let (stream, _) = listener.accept().expect("accept peer borrow connection");
        let mut conn = service::Connection::new(stream).expect("wrap tcp connection");
        let ClientMessage::Hello(hello) = conn
            .recv(Duration::from_secs(5))
            .expect("recv hello")
            .expect("hello frame")
        else {
            panic!("expected Hello");
        };
        conn.send(&ServerMessage::Challenge { nonce: NONCE })
            .expect("send challenge");
        let ClientMessage::Proof(proof) = conn
            .recv(Duration::from_secs(5))
            .expect("recv proof")
            .expect("proof frame")
        else {
            panic!("expected Proof");
        };
        assert!(
            proof.matches(&hello.proof(secret, &NONCE).expect("compute proof")),
            "peer secret proof mismatch"
        );
        conn.send(&ServerMessage::Welcome(Welcome::Accepted))
            .expect("send welcome");
        conn
    }

    fn dummy_import_work(endpoint: &str, session: u32, owner: u64) -> ImportWork {
        ImportWork {
            memory: "kv".to_owned(),
            lender: Lender {
                endpoint: Some(endpoint.to_owned()),
                session,
                owner: OwnerId(owner),
            },
            lent: true,
            follow: false,
            transport: TransportCode(0),
            pages: Vec::new(),
            lender_memory: None,
            lender_epoch: None,
        }
    }

    #[test]
    fn peer_borrow_pool_reuses_one_connection_and_multiplexes_concurrent_borrows_and_returns() {
        use std::sync::atomic::AtomicUsize;
        use storage::protocol::PeerSecret;

        let secret = PeerSecret([0xA5; 32]);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let endpoint = listener.local_addr().expect("local addr").to_string();
        let accepts = Arc::new(AtomicUsize::new(0));
        let server_accepts = Arc::clone(&accepts);

        let server = std::thread::spawn(move || {
            let mut conn = mock_peer_accept(&listener, &secret);
            server_accepts.fetch_add(1, Ordering::SeqCst);

            // Read two concurrent `Request::Borrow` frames before replying to either, then reply
            // out of order to verify true request-ID multiplexing on one TCP socket.
            let ClientMessage::Request {
                id: id1,
                request: Request::Borrow { owner: o1, .. },
            } = conn
                .recv(Duration::from_secs(5))
                .expect("recv borrow 1")
                .expect("borrow 1")
            else {
                panic!("expected first Borrow");
            };
            let ClientMessage::Request {
                id: id2,
                request: Request::Borrow { owner: o2, .. },
            } = conn
                .recv(Duration::from_secs(5))
                .expect("recv borrow 2")
                .expect("borrow 2")
            else {
                panic!("expected second Borrow");
            };
            assert_eq!((o1, o2), (10, 20));

            let empty_lent = Lent {
                ranks: Vec::new(),
                pages: Vec::new(),
            };
            conn.send(&ServerMessage::Response {
                id: id2,
                response: Response::Borrowed {
                    lent: empty_lent.clone(),
                },
            })
            .expect("reply borrow 2");
            conn.send(&ServerMessage::Response {
                id: id1,
                response: Response::Borrowed { lent: empty_lent },
            })
            .expect("reply borrow 1");

            // Now receive both `Return`s and a standing `Return` on the exact same TCP socket.
            let mut returned_owners = Vec::new();
            for _ in 0..3 {
                let ClientMessage::Request {
                    id,
                    request: Request::Return { owner, .. },
                } = conn
                    .recv(Duration::from_secs(5))
                    .expect("recv return")
                    .expect("return frame")
                else {
                    panic!("expected Return");
                };
                returned_owners.push(owner);
                conn.send(&ServerMessage::Response {
                    id,
                    response: Response::Returned,
                })
                .expect("reply return");
            }
            returned_owners
        });

        let sessions = Sessions::new(&storage::ServerSettings::default()).unwrap();
        let notifier = sessions.thread.notifier();
        let secrets = Secrets::of(vec![("dep".to_owned(), secret)]);

        let mut buffered: std::collections::VecDeque<Notice> = std::collections::VecDeque::new();
        let mut recv_notice = || -> Notice {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(notice) = buffered.pop_front() {
                    return notice;
                }
                for notice in sessions.thread.notices() {
                    if let crate::server::sessions::SessionNotice::Pool(notice) = notice {
                        buffered.push_back(notice);
                    }
                }
                if let Some(notice) = buffered.pop_front() {
                    return notice;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !remaining.is_zero(),
                    "timed out waiting for peer borrow notice"
                );
                let wake = sessions.thread.wake();
                let mut fds = [PollFd::new(&wake, PollFlags::IN)];
                let spec = Timespec::try_from(remaining).unwrap_or_default();
                let _ = poll(&mut fds, Some(&spec));
            }
        };

        let mut pool = PeerBorrowPool::default();
        let h1 = pool
            .borrow(
                (&notifier, &secrets),
                1,
                (&endpoint, "dep"),
                dummy_import_work(&endpoint, 1, 10),
            )
            .expect("submit borrow 1");
        let h2 = pool
            .borrow(
                (&notifier, &secrets),
                2,
                (&endpoint, "dep"),
                dummy_import_work(&endpoint, 1, 20),
            )
            .expect("submit borrow 2");

        let mut borrowed_order = Vec::new();
        for _ in 0..2 {
            match recv_notice() {
                Notice::Borrowed { number, lent, .. } => {
                    assert!(lent.is_ok(), "borrow {number} failed: {lent:?}");
                    borrowed_order.push(number);
                }
                _ => panic!("expected Notice::Borrowed"),
            }
        }
        assert_eq!(
            borrowed_order,
            vec![2, 1],
            "out-of-order responses must complete without head-of-line blocking"
        );

        h1.release(BorrowRelease::Complete);
        h2.release(BorrowRelease::Reclaimed);
        pool.return_standing((&notifier, &secrets), 3, (&endpoint, "dep"), (1, 30))
            .expect("submit standing return");

        let mut returned_numbers = Vec::new();
        for _ in 0..2 {
            match recv_notice() {
                Notice::Returned { number, returned } => {
                    assert!(returned, "return {number} should succeed");
                    returned_numbers.push(number);
                }
                _ => panic!("expected Notice::Returned"),
            }
        }
        returned_numbers.sort_unstable();
        assert_eq!(
            returned_numbers,
            vec![1, 3],
            "Complete and ReturnStanding emit Notice::Returned; Reclaimed stays silent"
        );

        let returned_owners = server.join().expect("server thread");
        assert_eq!(returned_owners, vec![10, 20, 30]);
        assert_eq!(
            accepts.load(Ordering::SeqCst),
            1,
            "all concurrent Borrows and Returns must reuse a single persistent TCP connection"
        );
    }

    #[test]
    fn peer_borrow_pool_rejects_return_after_disconnect_and_reconnects_for_new_borrow() {
        use std::sync::atomic::AtomicUsize;
        use storage::protocol::PeerSecret;

        let secret = PeerSecret([0x5C; 32]);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let endpoint = listener.local_addr().expect("local addr").to_string();
        let accepts = Arc::new(AtomicUsize::new(0));
        let server_accepts = Arc::clone(&accepts);

        let server = std::thread::spawn(move || {
            // Generation 1: accept borrow 1, then abruptly close TCP before it returns.
            let mut conn1 = mock_peer_accept(&listener, &secret);
            server_accepts.fetch_add(1, Ordering::SeqCst);
            let ClientMessage::Request {
                id: id1,
                request: Request::Borrow { owner: o1, .. },
            } = conn1
                .recv(Duration::from_secs(5))
                .expect("recv borrow 1")
                .expect("borrow 1")
            else {
                panic!("expected Borrow 1");
            };
            assert_eq!(o1, 100);
            conn1
                .send(&ServerMessage::Response {
                    id: id1,
                    response: Response::Borrowed {
                        lent: Lent {
                            ranks: Vec::new(),
                            pages: Vec::new(),
                        },
                    },
                })
                .expect("reply borrow 1");
            let _ = conn1.flush();
            drop(conn1);

            // Generation 2: accept reconnect for borrow 2 and verify ONLY owner 200 returns here.
            let mut conn2 = mock_peer_accept(&listener, &secret);
            server_accepts.fetch_add(1, Ordering::SeqCst);
            let ClientMessage::Request {
                id: id2,
                request: Request::Borrow { owner: o2, .. },
            } = conn2
                .recv(Duration::from_secs(5))
                .expect("recv borrow 2")
                .expect("borrow 2")
            else {
                panic!("expected Borrow 2");
            };
            assert_eq!(o2, 200);
            conn2
                .send(&ServerMessage::Response {
                    id: id2,
                    response: Response::Borrowed {
                        lent: Lent {
                            ranks: Vec::new(),
                            pages: Vec::new(),
                        },
                    },
                })
                .expect("reply borrow 2");

            let ClientMessage::Request {
                id: ret_id,
                request:
                    Request::Return {
                        owner: ret_owner, ..
                    },
            } = conn2
                .recv(Duration::from_secs(5))
                .expect("recv return 2")
                .expect("return 2")
            else {
                panic!("expected Return 2");
            };
            assert_eq!(
                ret_owner, 200,
                "stale borrow from dropped connection generation must never fake Return on conn2"
            );
            conn2
                .send(&ServerMessage::Response {
                    id: ret_id,
                    response: Response::Returned,
                })
                .expect("reply return 2");
        });

        let sessions = Sessions::new(&storage::ServerSettings::default()).unwrap();
        let notifier = sessions.thread.notifier();
        let secrets = Secrets::of(vec![("dep".to_owned(), secret)]);

        let mut buffered: std::collections::VecDeque<Notice> = std::collections::VecDeque::new();
        let mut recv_notice = || -> Notice {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(notice) = buffered.pop_front() {
                    return notice;
                }
                for notice in sessions.thread.notices() {
                    if let crate::server::sessions::SessionNotice::Pool(notice) = notice {
                        buffered.push_back(notice);
                    }
                }
                if let Some(notice) = buffered.pop_front() {
                    return notice;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !remaining.is_zero(),
                    "timed out waiting for peer borrow notice"
                );
                let wake = sessions.thread.wake();
                let mut fds = [PollFd::new(&wake, PollFlags::IN)];
                let spec = Timespec::try_from(remaining).unwrap_or_default();
                let _ = poll(&mut fds, Some(&spec));
            }
        };

        let mut pool = PeerBorrowPool::default();
        let h1 = pool
            .borrow(
                (&notifier, &secrets),
                1,
                (&endpoint, "dep"),
                dummy_import_work(&endpoint, 1, 100),
            )
            .expect("submit borrow 1");
        match recv_notice() {
            Notice::Borrowed {
                number: 1, lent, ..
            } => assert!(lent.is_ok()),
            _ => panic!("expected Borrowed 1"),
        }

        // Open borrow 2; the channel detects EOF from `drop(conn1)` and reconnects transparently.
        let h2 = pool
            .borrow(
                (&notifier, &secrets),
                2,
                (&endpoint, "dep"),
                dummy_import_work(&endpoint, 1, 200),
            )
            .expect("submit borrow 2");
        match recv_notice() {
            Notice::Borrowed {
                number: 2, lent, ..
            } => assert!(lent.is_ok()),
            _ => panic!("expected Borrowed 2"),
        }

        // Releasing borrow 1 (opened on dropped gen 1) MUST report `returned: false`.
        h1.release(BorrowRelease::Complete);
        match recv_notice() {
            Notice::Returned {
                number: 1,
                returned,
            } => assert!(
                !returned,
                "borrow from dropped TCP generation must report returned=false"
            ),
            _ => panic!("expected Returned 1"),
        }

        // Releasing borrow 2 (opened on live gen 2) succeeds cleanly.
        h2.release(BorrowRelease::Complete);
        match recv_notice() {
            Notice::Returned {
                number: 2,
                returned,
            } => assert!(returned, "borrow on live TCP generation must succeed"),
            _ => panic!("expected Returned 2"),
        }

        server.join().expect("server thread");
        assert_eq!(accepts.load(Ordering::SeqCst), 2);
    }
}
