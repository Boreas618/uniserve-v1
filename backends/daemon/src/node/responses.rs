//! The responses the daemon drives for the requests a handler framed (`super::bridge`): a
//! compute request's events formatted by a serving engine as they come, a subscription to the
//! observation store's events, and an operation on the job records.
//!
//! Every response is registered in [`ActiveStreams`] while it runs, so that a daemon exec's pause
//! reaches it: it checkpoints itself at its next clean event boundary ([`StreamSnapshot`]), and
//! the next image (or this one, when the exec does not happen) resumes it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tracing::warn;

use super::checkpoint::StreamSnapshot;
use super::choices::{ChoiceSnapshot, Choices};
use crate::clock;
use crate::connections::ConnectionManager;
use crate::leader::Leader;
use crate::observation::record::{self, Recorder};

type PauseTx = tokio::sync::oneshot::Sender<tokio::sync::oneshot::Sender<Option<StreamSnapshot>>>;
pub(super) type PauseRx =
    tokio::sync::oneshot::Receiver<tokio::sync::oneshot::Sender<Option<StreamSnapshot>>>;

/// Error message sent in HTTP 504 responses when a request expires before its response head leaves.
pub(super) const HEAD_TIMEOUT_MESSAGE: &str = "Request timed out before response head was sent";

/// Resumes in this image a response an exec that did not happen had checkpointed.
pub(crate) type Resume = Arc<dyn Fn(&Arc<ActiveStreams>, StreamSnapshot) + Send + Sync>;

/// One in-flight compute response: where an exec's pause reaches it, and its task.
struct ActiveStream {
    pause: PauseTx,
    task: tokio::task::JoinHandle<()>,
}

/// Registry of in-flight response tasks and concurrent compute-request admissions.
///
/// Tracks every active response so an in-place daemon `exec` or leader switchover can pause
/// compute responses at a clean event boundary (`pause_all`) and resume them (`resume_paused`) if
/// the transition does not complete, while also bounding concurrent compute requests and
/// signalling graceful shutdown once all in-flight compute tasks finish (`drained`).
pub(crate) struct ActiveStreams {
    /// `Some(entries)` while accepting responses; `None` once frozen by [`Self::pause_all`] until
    /// [`Self::resume_paused`] re-opens the registry.
    entries: Mutex<Option<BTreeMap<u64, ActiveStream>>>,
    /// Monotonic identity for each registered response so pipelined responses on one connection
    /// never collide.
    next: AtomicU64,
    /// Number of admitted in-flight compute responses.
    in_flight: AtomicUsize,
    /// Signalled whenever `in_flight` transitions to zero.
    drained: tokio::sync::Notify,
    /// What resumes the responses a failed exec had handed over; installed while a deployment
    /// serves.
    resume: Mutex<Option<Resume>>,
}

impl Default for ActiveStreams {
    fn default() -> Self {
        Self {
            entries: Mutex::new(Some(BTreeMap::new())),
            next: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            drained: tokio::sync::Notify::new(),
            resume: Mutex::new(None),
        }
    }
}

/// Single RAII permit owned by an active response task: releases its [`ActiveStreams`] entry (if
/// spawned) and decrements the in-flight compute counter (if admitted) on drop.
pub(super) struct StreamPermit {
    streams: Arc<ActiveStreams>,
    entry_id: Option<u64>,
    counts_in_flight: bool,
}

impl Drop for StreamPermit {
    fn drop(&mut self) {
        if let Some(id) = self.entry_id
            && let Some(entries) = service::lock(&self.streams.entries).as_mut()
        {
            entries.remove(&id);
        }
        if self.counts_in_flight && self.streams.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.streams.drained.notify_waiters();
        }
    }
}

/// RAII guard returned by [`ActiveStreams::pause_guard`]: keeps [`ActiveStreams`] frozen across
/// an in-place exec or planned leader switchover and resumes the checkpointed streams on drop
/// unless explicitly disarmed via [`Self::disarm`].
pub(crate) struct ActiveStreamsPauseGuard {
    streams: Arc<ActiveStreams>,
    paused: Option<Vec<StreamSnapshot>>,
}

impl ActiveStreamsPauseGuard {
    /// Snapshot slice of the paused compute streams held by this guard.
    pub(crate) fn snapshots(&self) -> &[StreamSnapshot] {
        self.paused.as_deref().unwrap_or(&[])
    }

    /// Disarms the guard without re-opening [`ActiveStreams`] or resuming the paused streams,
    /// returning the captured [`StreamSnapshot`]s so a handing-over leader can close local client
    /// sockets and cancel detached engine requests cleanly before exiting.
    pub(crate) fn disarm(mut self) -> Vec<StreamSnapshot> {
        self.paused.take().unwrap_or_default()
    }
}

impl Drop for ActiveStreamsPauseGuard {
    fn drop(&mut self) {
        if let Some(snapshots) = self.paused.take() {
            self.streams.resume_paused(snapshots);
        }
    }
}

impl ActiveStreams {
    /// Current number of admitted in-flight compute responses.
    pub(crate) fn count(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Admits one compute response if fewer than `limit` are currently in flight.
    pub(super) fn try_admit(self: &Arc<Self>, limit: usize) -> Option<StreamPermit> {
        let mut current = self.in_flight.load(Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match self.in_flight.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(StreamPermit {
                        streams: Arc::clone(self),
                        entry_id: None,
                        counts_in_flight: true,
                    });
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Admits one already-accepted compute response (e.g. resumed after exec) past any limit.
    pub(super) fn admit_unbounded(self: &Arc<Self>) -> StreamPermit {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        StreamPermit {
            streams: Arc::clone(self),
            entry_id: None,
            counts_in_flight: true,
        }
    }

    /// Waits until every admitted in-flight compute response has dropped its permit.
    pub(crate) async fn drained(&self) {
        loop {
            let notified = self.drained.notified();
            if self.count() == 0 {
                return;
            }
            notified.await;
        }
    }

    /// Starts the response `task` makes, registered so that an exec's pause reaches it; `permit`
    /// carries any pre-acquired compute admission slot. Returns `false`, starting nothing (and
    /// releasing any `permit`), once [`Self::pause_all`] froze the registry for an exec.
    pub(super) fn spawn<F, Fut>(self: &Arc<Self>, permit: Option<StreamPermit>, task: F) -> bool
    where
        F: FnOnce(PauseRx, StreamPermit) -> Fut,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        if service::lock(&self.entries).is_none() {
            return false;
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let permit = match permit {
            Some(mut permit) => {
                permit.entry_id = Some(id);
                permit
            }
            None => StreamPermit {
                streams: Arc::clone(self),
                entry_id: Some(id),
                counts_in_flight: false,
            },
        };
        let (pause, pause_rx) = tokio::sync::oneshot::channel();
        // Built outside the lock: a task that drops its permit immediately removes its entry then.
        let future = task(pause_rx, permit);
        let mut entries = service::lock(&self.entries);
        let Some(entries) = entries.as_mut() else {
            // Release the entries mutex before dropping `future`: `future` owns `StreamPermit`
            // whose `Drop` re-acquires `self.entries`.
            drop(entries);
            drop(future);
            return false;
        };
        // Spawned under the lock: the task's registration, which its end removes, is in place
        // before it can end.
        let task = tokio::spawn(future);
        entries.insert(id, ActiveStream { pause, task });
        true
    }

    /// Installs what resumes the responses a failed exec had handed over.
    pub(crate) fn set_resume(&self, resume: Option<Resume>) {
        *service::lock(&self.resume) = resume;
    }

    /// Signals every active compute task to pause at its next clean event boundary, detach its
    /// engine streams without cancelling them, and return its serializable [`StreamSnapshot`].
    ///
    /// Every response whose request bytes were committed is accounted for: it is checkpointed, or
    /// it ended its own response. The wait for each ends on an event of the response itself, with
    /// no time bound of its own: a compute response reads the pause at every point it waits at
    /// (for an engine to admit its request, for its next event, and while a step or a document is
    /// formatted, whose events then go to the next image unformatted or as a continuation to
    /// submit), and answers it at once.
    ///
    /// A few waits run to their end first, because what they carry lives in this process alone:
    /// the formatting of a document that carries a media artifact, a job operation's answer and a
    /// refusal, each of which ends with the engine's answer or with the engine's link, which ends
    /// every operation waiting on it; and the submission of a media request with conditions (or
    /// of a job's request), which ends once an engine admits it, so it waits while the operator
    /// keeps admissions paused (`pause_generation`). The engine
    /// answers: these operations run handler code on the engine's work pool, never on its
    /// workers, so no device stall holds them; a deployment package's handler code runs under
    /// its instance budget (instructions and a wall-clock deadline that interrupts the call),
    /// the engine's own handlers are host code that returns, and the engine's control thread,
    /// which dispatches them and writes their answers, never waits for a job. An engine process
    /// that exits closes its links.
    pub(crate) async fn pause_all(self: &Arc<Self>) -> Vec<StreamSnapshot> {
        let pending: Vec<ActiveStream> = service::lock(&self.entries)
            .take()
            .map(|entries| entries.into_values().collect())
            .unwrap_or_default();
        let paused = pending.into_iter().map(|stream| async move {
            let ActiveStream { pause, task, .. } = stream;
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            if pause.send(reply_tx).is_err() {
                // The task no longer listens for the pause: it is ending its response by itself.
                let _ = task.await;
                return None;
            }
            // A task that ends without answering drops the reply's sender with its pause, having
            // ended its response by itself.
            let snapshot = reply_rx.await.ok().flatten();
            // A task returns right after it answered; its end drops what it did not hand over,
            // whose streams queue their cancellation then, before the exec flushes the engines'
            // connections ([`crate::leader::Leader::flush_engines`]).
            let _ = task.await;
            snapshot
        });
        futures::future::join_all(paused)
            .await
            .into_iter()
            .flatten()
            .collect()
    }

    /// Freezes [`ActiveStreams`], pauses every active compute stream at its next clean event
    /// boundary, and wraps the paused snapshots in an [`ActiveStreamsPauseGuard`] that resumes
    /// them automatically on drop unless disarmed via [`ActiveStreamsPauseGuard::disarm`].
    pub(crate) async fn pause_guard(self: &Arc<Self>) -> ActiveStreamsPauseGuard {
        let paused = self.pause_all().await;
        ActiveStreamsPauseGuard {
            streams: Arc::clone(self),
            paused: Some(paused),
        }
    }

    /// Re-opens the registry after a failed exec or refused switchover and resumes every
    /// checkpointed response in this image.
    pub(crate) fn resume_paused(self: &Arc<Self>, snapshots: Vec<StreamSnapshot>) {
        service::lock(&self.entries).get_or_insert_with(BTreeMap::new);
        let resume = service::lock(&self.resume).clone();
        match resume {
            Some(resume) => {
                for stream in snapshots {
                    resume(self, stream);
                }
            }
            None => {
                if !snapshots.is_empty() {
                    warn!(
                        responses = snapshots.len(),
                        "responses checkpointed for an exec that did not happen have no deployment to go on in"
                    );
                }
            }
        }
    }
}

/// Ends a response that cannot go on, whose request bytes were committed: a response whose head
/// has not left is answered with the protocol's declared restarting response; one that streams,
/// whose head left, ends with its connection's close. The caller counts an inference request it
/// ended (`Recorder::requests`).
pub(super) fn end_unfinished(
    conns: &ConnectionManager,
    conn_id: hlse_core::connections::ConnId,
    streamed: bool,
) {
    if !streamed {
        let response = conns.host_responses().format_restarting();
        conns.respond_current(conn_id, response);
    }
    conns.close_connection(conn_id);
}

/// What every response the daemon drives holds while it runs: its connection, the deployment's
/// leader and recorder, the connections it writes to, and its [`StreamPermit`] in
/// [`ActiveStreams`] with the pause an exec sends it there.
pub(super) struct Response {
    pub(super) conn_id: hlse_core::connections::ConnId,
    pub(super) leader: Arc<Leader>,
    pub(super) recorder: Recorder,
    pub(super) conns: Arc<ConnectionManager>,
    pub(super) pause: PauseRx,
    pub(super) permit: StreamPermit,
}

/// How many times one formatting is attempted again after the serving engines changed under it.
/// `Leader::wait_client_other_than` waits event-driven for a replacement serving engine, so each
/// attempt formats on a distinct live engine; the bound ends a formatting whose engines keep
/// changing (a crash loop) instead of retrying it forever.
const FORMAT_ATTEMPTS: u32 = 8;

struct FormatResult {
    session: Vec<u8>,
    finished: bool,
    failed: bool,
    live: bool,
    /// Whether the formatting wrote bytes to the connection.
    wrote: bool,
}

/// Formats a response's next bytes with `op` (`EngineOp::FormatEvents` of a compute response's
/// events, or `EngineOp::Notify` of a subscription's batch) on a serving engine and writes them
/// to `conn_id`, recording each write as a `send` of the request of trace id `trace` (none for
/// 0); `None` when no engine formats them.
async fn send_format(
    leader: &Arc<Leader>,
    recorder: &Recorder,
    conns: &Arc<ConnectionManager>,
    conn_id: hlse_core::connections::ConnId,
    op: &crate::engine::client::EngineOp,
    trace: u64,
) -> Option<FormatResult> {
    send_format_with(leader, recorder, conns, conn_id, op, None, trace).await
}

/// [`send_format`], writing `body` after the formatted bytes in the same write when the
/// response did not fail: the media a handler's response announces (`Output::Media`), whose
/// bytes the daemon holds and the engine never reads.
async fn send_format_with(
    leader: &Arc<Leader>,
    recorder: &Recorder,
    conns: &Arc<ConnectionManager>,
    conn_id: hlse_core::connections::ConnId,
    op: &crate::engine::client::EngineOp,
    body: Option<&[u8]>,
    trace: u64,
) -> Option<FormatResult> {
    // Retry across transient engine deaths (such as trial rollback or standby promotion/relaunch)
    // by awaiting a live serving client via `leader.wait_client()`. The response is written under
    // the engine generation the connections machine stated when the formatting began: when the
    // serving engines changed meanwhile the machine refuses it, nothing is written, and the same
    // events are formatted again under the engines serving now.
    let mut attempt = 0u32;
    let mut replaced: Option<Arc<crate::engine::client::EngineClient>> = None;
    loop {
        let generation = conns.serving_generation().await;
        let client = match match replaced.take() {
            Some(previous) => leader.wait_client_other_than(&previous).await,
            None => leader.wait_client().await,
        } {
            Ok(client) => client,
            Err(error) => {
                warn!(conn_id, %error, "no serving engine available to format a response");
                return None;
            }
        };
        match client.operate(op.clone()).await {
            Ok(crate::engine::client::EngineReply::FormattedEvents {
                session: next_session,
                mut response,
                finished,
                failed,
                samples,
            }) => {
                if let Some(body) = body.filter(|_| !failed) {
                    response.extend_from_slice(body);
                }
                let wrote = !response.is_empty();
                let live = if response.is_empty() {
                    conns.is_live(conn_id)
                } else if !conns.wait_writable(conn_id).await {
                    false
                } else {
                    let _send = service::span::request(service::span::Stage::Send, trace);
                    match conns.respond(conn_id, generation, response) {
                        Ok(()) => true,
                        Err(
                            hlse_core::connections::ConnectionError::StaleGeneration { .. }
                            | hlse_core::connections::ConnectionError::EngineNotAlive,
                        ) if attempt < FORMAT_ATTEMPTS => {
                            attempt += 1;
                            continue;
                        }
                        Err(fault) => {
                            if conns.is_live(conn_id) {
                                warn!(conn_id, %fault, "a formatted response was refused");
                            }
                            false
                        }
                    }
                };
                if !samples.is_empty() {
                    recorder.samples(
                        &crate::observation::Labels::new(),
                        recorder.revision(),
                        &samples,
                    );
                }
                return Some(FormatResult {
                    session: next_session,
                    finished,
                    failed,
                    live,
                    wrote: wrote && live,
                });
            }
            Err(error)
                if attempt < FORMAT_ATTEMPTS
                    && (!client.is_serving()
                        || leader
                            .any_client()
                            .is_none_or(|c| !Arc::ptr_eq(&c, &client))) =>
            {
                warn!(conn_id, attempt, %error, "formatting hit a replaced or ended engine; waiting for a live engine");
                attempt += 1;
                replaced = Some(client);
            }
            Err(error) => {
                warn!(conn_id, %error, "formatting failed on the serving engine");
                return None;
            }
            Ok(other) => {
                warn!(conn_id, ?other, "unexpected engine reply to a formatting");
                return None;
            }
        }
    }
}

/// The most events one batch of a subscription carries to the engine: as many as an admin
/// request's statement reads at once.
const BATCH_EVENTS: usize = 65_536;

/// Notifies `subscription`, whose head left on `conn_id`, of the events the observation store
/// appends: each batch is the events of its kinds appended after the previous batch (the first
/// after the event the client named in `Last-Event-ID`, or from the oldest event the store
/// keeps), which the engine's handler formats into one message, or none for no rows
/// (`EngineOp::Notify`), written as it comes; between two batches it waits for the store's next
/// append.
///
/// It ends when the client closes the connection, when the handler ends the stream (a statement
/// that failed over a batch), or, closing the connection, when no engine formats a batch. An
/// exec's pause ends it too, closing the connection: the next image's store issues identities
/// of its own, so the client reconnects naming the last event it read, which starts the stream
/// over from the oldest event that store keeps.
pub(super) async fn drive_subscription(
    response: Response,
    subscription: proto::request::wire::Subscription,
) {
    let Response {
        conn_id,
        leader,
        recorder,
        conns,
        pause: mut pause_rx,
        permit: _permit,
    } = response;

    let proto::request::wire::Subscription {
        mut session,
        after,
        kinds,
    } = subscription;
    let store = recorder.store().clone();
    // Subscribed before the first read, so that an append after the read wakes the wait.
    let mut appended = store.subscribe();
    let mut after = store.position(after);
    let closed = conns.closed(conn_id);
    tokio::pin!(closed);

    loop {
        if let Ok(reply) = pause_rx.try_recv() {
            let _ = reply.send(None);
            conns.close_connection(conn_id);
            return;
        }
        if let Some(batch) = store.batch_after(&kinds, after, BATCH_EVENTS) {
            after = batch.last;
            // A batch of none of the subscription's kinds has no rows to format.
            let Some(rows) = batch.rows else {
                continue;
            };
            let op = crate::engine::client::EngineOp::Notify {
                session,
                events_json: rows,
            };
            // An exec's pause ends the subscription while a batch is formatted too.
            let formatted = match formatting(
                &mut pause_rx,
                None,
                send_format(&leader, &recorder, &conns, conn_id, &op, 0),
            )
            .await
            {
                Formatting::Done(formatted) => formatted,
                Formatting::Terminated => unreachable!("subscriptions do not watch WAL choices"),
                Formatting::Paused(reply) => {
                    let _ = reply.send(None);
                    conns.close_connection(conn_id);
                    return;
                }
            };
            let Some(formatted) = formatted else {
                conns.close_connection(conn_id);
                return;
            };
            session = formatted.session;
            if formatted.finished {
                if formatted.live {
                    conns.drive_if_pending(conn_id);
                }
                return;
            }
            if !formatted.live {
                return;
            }
            continue;
        }

        tokio::select! {
            biased;
            Ok(reply) = &mut pause_rx => {
                let _ = reply.send(None);
                conns.close_connection(conn_id);
                return;
            }
            () = &mut closed => return,
            changed = appended.changed() => {
                // The store is gone with the node: nothing appends again.
                if changed.is_err() {
                    return;
                }
            }
        }
    }
}

/// Serves the operation on the leader's job records `job` asked for on `conn_id`, and has the
/// handler that accepted it respond (`EngineOp::FormatJob`): with the records it concerns, the
/// media whose bytes follow the response (`content`), or the refusal of the records.
///
/// A creation (`JobCreate`) records the job, submits its request on the route its task names
/// among `slot_coords`, and leaves a driver that records the request's progress and outcome
/// (`jobs::drive`) apart from the connection; a request the leader cannot submit removes the
/// record and refuses the creation. An exec's pause before the response is written closes the
/// connection; a job created before it lives in this image's records alone.
pub(super) async fn serve_job(
    response: Response,
    job: proto::request::wire::JobRequest,
    slot_coords: Vec<(u32, u32)>,
) {
    use crate::leader::jobs;
    use proto::request::wire::job_request::Kind;

    let Response {
        conn_id,
        leader,
        recorder,
        conns,
        pause: mut pause_rx,
        permit: _permit,
    } = response;

    let proto::request::wire::JobRequest { session, kind } = job;
    // A job's creation is an inference request; the other operations read or drop its records.
    let creates = matches!(kind, Some(Kind::Create(_)));
    let records = Arc::clone(leader.jobs());
    let limits = leader.server_config().video_jobs;
    let now = jobs::unix_now();

    let answered = match kind {
        Some(Kind::Create(create)) => {
            let served = tokio::select! {
                biased;
                Ok(reply) = &mut pause_rx => {
                    let _ = reply.send(None);
                    conns.close_connection(conn_id);
                    return;
                }
                created = create_job(&leader, create, &slot_coords, &limits, now) => created,
            };
            served.map(|record| (vec![record], None))
        }
        Some(Kind::Retrieve(id)) => records
            .retrieve(&id, now)
            .map(|record| (vec![record], None)),
        Some(Kind::List(_)) => Ok((records.list(now), None)),
        Some(Kind::Cancel(id)) => records.cancel(&id, now).map(|record| (vec![record], None)),
        Some(Kind::Content(id)) => records
            .content(&id, now)
            .map(|(record, media)| (vec![record], Some(media))),
        None => Err(proto::request::wire::JobFailure {
            status: 500,
            code: "server_error".to_owned(),
            message: "the handler asked for no operation on the job records".to_owned(),
            param: None,
        }),
    };
    let (op, body) = match answered {
        Ok((jobs, media)) => {
            let head = media.as_ref().map(|media| proto::request::wire::JobMedia {
                content_type: media.content_type.clone(),
                length: media.bytes.bytes().len() as u64,
            });
            let op = crate::engine::client::EngineOp::FormatJob {
                session,
                jobs,
                media: head,
                failure: None,
            };
            (op, media)
        }
        Err(failure) => {
            let op = crate::engine::client::EngineOp::FormatJob {
                session,
                jobs: Vec::new(),
                media: None,
                failure: Some(failure),
            };
            (op, None)
        }
    };

    if let Ok(reply) = pause_rx.try_recv() {
        let _ = reply.send(None);
        conns.close_connection(conn_id);
        return;
    }
    let body = body.as_ref().map(|media| media.bytes.bytes());
    // The answer is formatted to its end before an exec's pause is read again: the formatting
    // ends with the engine's answer or with its link.
    match send_format_with(&leader, &recorder, &conns, conn_id, &op, body, 0).await {
        Some(formatted) => {
            if creates {
                recorder.requests().ended(formatted.failed);
            }
            if formatted.live {
                conns.drive_if_pending(conn_id);
            }
        }
        None => {
            conns.close_connection(conn_id);
            if creates {
                recorder.requests().ended(true);
            }
        }
    }
}

/// Gives the media request `request` the containers of its conditions, `conditions` in
/// condition order as the engine's handler lowered them (`ComputeTask::conditions`): each is held
/// in a sealed memory file, which every `Submit` of the request, its first and each
/// continuation's, carries beside its frame. A token request takes none.
///
/// # Errors
///
/// Containers that do not match the request's conditions in number, or a container the kernel
/// cannot hold in a memory file.
pub(crate) fn hold_conditions(
    request: &mut proto::request::Request,
    conditions: Vec<Vec<u8>>,
) -> Result<(), String> {
    if conditions.len() != request.conditions() {
        return Err(format!(
            "the request states {} conditions and its handler lowered {} containers",
            request.conditions(),
            conditions.len()
        ));
    }
    if let proto::request::Request::Media(media) = request {
        media.containers = conditions
            .iter()
            .map(|container| proto::MappedMedia::copy(container).map(Arc::new))
            .collect::<std::io::Result<_>>()
            .map_err(|error| format!("holding a condition's container: {error}"))?;
    }
    Ok(())
}

/// Records the job `create` states and submits its request on its route among `slot_coords`,
/// leaving its driver to record what the request computes: the job's record as created.
///
/// # Errors
///
/// The refusal of the records (`max_jobs`), of a request that does not decode (400), or of a
/// request the leader cannot submit (503), whose record is removed.
pub(crate) async fn create_job(
    leader: &Arc<Leader>,
    create: proto::request::wire::JobCreate,
    slot_coords: &[(u32, u32)],
    limits: &proto::config::VideoJobs,
    now: u64,
) -> Result<proto::request::wire::JobRecord, proto::request::wire::JobFailure> {
    use crate::leader::jobs;
    use proto::request::Request as EngineRequest;
    use proto::request::wire::JobFailure;

    let refused = |status: u32, code: &str, message: String| JobFailure {
        status,
        code: code.to_owned(),
        message,
        param: None,
    };
    let proto::request::wire::JobCreate { task, record } = create;
    let (Some(task), Some(record)) = (task, record) else {
        return Err(refused(
            500,
            "server_error",
            "a job's creation states no request or no record".to_owned(),
        ));
    };
    let mut request = prost::Message::decode(&task.request[..])
        .map_err(|error| error.to_string())
        .and_then(|wire| EngineRequest::from_wire(wire).map_err(|error| error.to_string()))
        .map_err(|error| refused(400, "invalid_request_error", error))?;
    hold_conditions(&mut request, task.conditions)
        .map_err(|error| refused(500, "server_error", error))?;

    let records = Arc::clone(leader.jobs());
    let (record, cancel) = records.create(record, limits, now)?;
    let target =
        |slot: Option<u32>| slot.and_then(|index| slot_coords.get(index as usize).copied());
    let submitted = leader
        .submit_routed(request, target(task.prefill_slot), target(task.decode_slot))
        .await;
    let events = match submitted {
        Ok((events, _)) => events,
        Err(error) => {
            let _ = records.cancel(&record.id, now);
            return Err(refused(503, "server_overloaded", error.to_string()));
        }
    };

    // The driver reads the serving replicas as they stand at an exec's save, and the bounds as
    // they stand when the job ends.
    let serving = Arc::clone(leader);
    let bounds = Arc::clone(leader);
    tokio::spawn(jobs::drive(
        records,
        record.id.clone(),
        events,
        cancel,
        move || serving.replicas(),
        move || bounds.server_config().video_jobs,
    ));
    Ok(record)
}

/// Where one choice of a compute response is computed: the prefill and decode schedulers its
/// route names, as `(replica, scheduler)` coordinates; none where the schedule placed it nowhere,
/// and the leader has the schedule route it again.
type ChoiceRoute = (Option<(u32, u32)>, Option<(u32, u32)>);

/// Executes one lowered compute request through `Leader::submit_routed` (preserving multi-replica
/// routing, prefill/decode KV handoff, and mid-stream epoch migration) and streams formatted wire
/// chunks back to `conn_id` via `EngineOp::FormatEvents`.
///
/// Each choice of the response (`ComputeTask::request`, then `ComputeTask::choices`) is an
/// engine request of its own, submitted in index order on its route (`routes`); a choice that is
/// refused refuses the response. Each choice's request is recorded when it ends, from `arrived`,
/// when the response's request arrived.
pub(super) async fn drive_compute_request(
    response: Response,
    task: proto::request::wire::ComputeTask,
    routes: Vec<ChoiceRoute>,
    request_timeout: Option<Duration>,
    arrived: std::time::SystemTime,
) {
    use proto::request::{RejectionKind, Request as EngineRequest, wire};

    let Response {
        conn_id,
        leader,
        recorder,
        conns,
        pause: mut pause_rx,
        permit,
    } = response;

    // Per `ServerConfig::request_timeout`, timeout bounds time until response head is sent,
    // counted from the request's arrival, so the time its acceptance took is spent; streamed
    // requests have already sent their HTTP response head during `HandleBytes`.
    let head_deadline = (!task.streamed)
        .then(|| response_head_deadline(arrived, request_timeout))
        .flatten();
    let send_timeout_504 = |conns: &ConnectionManager| {
        let response = conns.host_responses().format_error(
            504,
            "request_timeout",
            HEAD_TIMEOUT_MESSAGE,
            None,
            true,
        );
        conns.respond_current(conn_id, response);
        conns.close_connection(conn_id);
        recorder.requests().ended(true);
    };

    let wire::ComputeTask {
        request,
        session,
        streamed,
        return_logprobs,
        choices: further,
        conditions,
        ..
    } = task;
    // The containers of a media request's conditions, which its every submission carries.
    let mut conditions = Some(conditions);
    // A refusal fails the response as its first choice's event: the engine formats it as the
    // request's failure.
    let refuse = |session: Vec<u8>, kind: RejectionKind, message: String| {
        let (leader, recorder, conns) = (Arc::clone(&leader), recorder.clone(), Arc::clone(&conns));
        refuse_compute(leader, recorder, conns, conn_id, session, kind, message)
    };

    let mut streams = Vec::with_capacity(1 + further.len());
    // The trace id the engine's handler stamped on every choice's request: the response's, which
    // its `send`s name.
    let mut trace = 0;
    let mut requests = std::iter::once(request)
        .chain(further.into_iter().map(|choice| choice.request))
        .zip(routes);
    while let Some((bytes, (prefill_target, decode_target))) = requests.next() {
        let wire_request: wire::Request = match prost::Message::decode(&bytes[..]) {
            Ok(req) => req,
            Err(error) => {
                warn!(%error, "decoding ComputeTask wire request failed");
                conns.close_connection(conn_id);
                recorder.requests().ended(true);
                return;
            }
        };
        let request = match EngineRequest::from_wire(wire_request)
            .map_err(|error| error.to_string())
            .and_then(|mut request| {
                hold_conditions(&mut request, conditions.take().unwrap_or_default())
                    .map(|()| request)
            }) {
            Ok(request) => request,
            Err(error) => {
                refuse(session, RejectionKind::Invalid, error).await;
                return;
            }
        };
        // A request with conditions carries their containers, which live in this process alone:
        // its submission runs to its end before an exec's pause is read, as a media document's
        // formatting does, and ends with the engine's answer or with its link.
        let crosses_unadmitted = request.conditions() == 0;

        trace = request.trace();
        let submit = async {
            let submit = leader.submit_routed(request, prefill_target, decode_target);
            match head_deadline {
                Some(deadline) => tokio::time::timeout_at(deadline, submit).await.ok(),
                None => Some(submit.await),
            }
        };
        // An exec's pause is answered while the request waits for an engine to admit it (at an
        // engine's admission gate, or for a replica to serve): the submission is dropped, which
        // cancels it on the engine that holds it, and the request crosses unadmitted with the
        // ones after it, for the next image to submit from their records.
        let submitted = if crosses_unadmitted {
            tokio::select! {
                biased;
                Ok(reply) = &mut pause_rx => {
                    let unadmitted = std::iter::once(bytes)
                        .chain(requests.map(|(bytes, _)| bytes))
                        .map(ChoiceSnapshot::unadmitted);
                    let mut choices = Choices::new(streams);
                    let snapshot = match choices.checkpoint(&leader.replicas()) {
                        Ok(mut snapshots) => {
                            snapshots.extend(unadmitted);
                            Some(StreamSnapshot {
                                conn_id,
                                arrival: clock::unix_nanos(arrived),
                                session,
                                streamed,
                                return_logprobs,
                                buffered_events: Vec::new(),
                                choices: snapshots,
                            })
                        }
                        Err(error) => {
                            warn!(conn_id, %error, "a response cannot be handed to the next image");
                            choices.finish("error");
                            end_unfinished(&conns, conn_id, streamed);
                            recorder.requests().ended(true);
                            None
                        }
                    };
                    let _ = reply.send(snapshot);
                    return;
                }
                submitted = submit => submitted,
            }
        } else {
            submit.await
        };
        let Some(submitted) = submitted else {
            send_timeout_504(&conns);
            return;
        };
        match submitted {
            Ok((events, served)) => {
                let request = record::Request::new(recorder.clone(), served, arrived, trace);
                streams.push((Some(events), Some(request)));
            }
            Err(error) => {
                // The choices submitted before it are cancelled as their streams drop.
                refuse(session, RejectionKind::Overloaded, error.to_string()).await;
                return;
            }
        }
    }

    run_compute_loop(
        Response {
            conn_id,
            leader,
            recorder,
            conns,
            pause: pause_rx,
            permit,
        },
        Choices::new(streams),
        session,
        streamed,
        return_logprobs,
        Vec::new(),
        head_deadline,
        arrived,
        trace,
    )
    .await;
}

/// Fails the compute response of `session` on `conn_id` with a refusal of `kind`: its first
/// choice's `Rejected` event, which the engine's handler formats as the request's failure. A
/// response delivered elsewhere (`Request::reply_to`) closes its connection after it.
pub(super) async fn refuse_compute(
    leader: Arc<Leader>,
    recorder: Recorder,
    conns: Arc<ConnectionManager>,
    conn_id: hlse_core::connections::ConnId,
    session: Vec<u8>,
    kind: proto::request::RejectionKind,
    message: String,
) {
    use proto::request::{Event, RequestId, wire};

    let (ev, _) = Event::Rejected { kind, message }.to_wire(RequestId(0));
    let op = crate::engine::client::EngineOp::FormatEvents {
        session,
        events: vec![wire::TimedEvent {
            at_ns: clock::now_unix_nanos(),
            event: Some(ev),
            choice: 0,
        }],
    };
    let _ = send_format(&leader, &recorder, &conns, conn_id, &op, 0).await;
    recorder.requests().ended(true);
    conns.response_ended(conn_id);
}

/// A compute response handed across a daemon `exec` whose choices' engine streams this image took
/// over ([`take_over_compute_request`]), ready to go on formatting ([`resume_compute_request`]).
pub(super) struct Adopted {
    choices: Choices,
    session: Vec<u8>,
    streamed: bool,
    return_logprobs: bool,
    /// The events the previous image read and had not formatted yet.
    buffered: Vec<proto::request::wire::TimedEvent>,
    arrived: std::time::SystemTime,
    trace: u64,
}

/// Takes over each choice's engine stream of the compute response `stream` handed across a daemon
/// `exec`, at the position the response consumed, on the replica the checkpoint placed it on.
///
/// The takeovers are sent before this returns. A choice taken over whose response cannot go on
/// (a later choice failed, or the response is not started) is cancelled as its stream drops, so
/// every stream handed to this image ends with a command of this image.
///
/// # Errors
///
/// Fails, naming the choice, when a choice cannot be taken over; the choices taken over before
/// it are cancelled as their streams drop.
pub(super) fn take_over_compute_request(
    leader: &Arc<Leader>,
    recorder: &Recorder,
    stream: StreamSnapshot,
) -> Result<Adopted, String> {
    use proto::request::{Request as EngineRequest, RequestId, wire};

    let arrived = std::time::UNIX_EPOCH + Duration::from_nanos(stream.arrival);

    let mut streams = Vec::with_capacity(stream.choices.len());
    // The first choice that could not be taken over. Every other choice is taken over all the
    // same, so that each stream handed to this image ends with a command of this image: the
    // streams taken over are cancelled as they drop when the response cannot go on.
    let mut refused = None;
    // The trace id the response's requests carry, as their records state it.
    let mut trace = 0;
    for choice in stream.choices {
        if choice.ended {
            streams.push((None, None));
            continue;
        }
        let record = choice.record.as_deref().and_then(|bytes| {
            let wire_req: wire::Request = prost::Message::decode(bytes).ok()?;
            EngineRequest::from_wire(wire_req).ok()
        });
        if let Some(record) = &record {
            trace = record.trace();
        }
        match leader.take_over(
            choice.replica,
            RequestId(choice.engine_request),
            choice.consumed,
            record,
            &choice.continuity,
        ) {
            Ok(events) => {
                // The previous image checkpointed the request unrecorded; this one records it.
                let at = (u32::try_from(choice.replica).unwrap_or(u32::MAX), None);
                let request = record::Request::new(recorder.clone(), at, arrived, trace);
                streams.push((Some(events), Some(request)));
            }
            Err(error) => {
                refused.get_or_insert_with(|| {
                    format!(
                        "engine request {} on replica {}: {error}",
                        choice.engine_request, choice.replica
                    )
                });
            }
        }
    }
    if let Some(refused) = refused {
        return Err(refused);
    }
    let buffered = stream
        .buffered_events
        .iter()
        .filter_map(|bytes| prost::Message::decode(&bytes[..]).ok())
        .collect();
    Ok(Adopted {
        choices: Choices::new(streams),
        session: stream.session,
        streamed: stream.streamed,
        return_logprobs: stream.return_logprobs,
        buffered,
        arrived,
        trace,
    })
}

/// Goes on formatting a compute response handed across daemon `exec` whose choices' streams
/// this image took over (`adopted`), onto `response.conn_id`.
pub(super) async fn resume_compute_request(
    response: Response,
    adopted: Adopted,
    request_timeout: Option<Duration>,
) {
    let Adopted {
        choices,
        session,
        streamed,
        return_logprobs,
        buffered,
        arrived,
        trace,
    } = adopted;
    // The previous image's deadline goes on: the time the request spent before the exec is
    // spent.
    let head_deadline = (!streamed)
        .then(|| response_head_deadline(arrived, request_timeout))
        .flatten();

    run_compute_loop(
        response,
        choices,
        session,
        streamed,
        return_logprobs,
        buffered,
        head_deadline,
        arrived,
        trace,
    )
    .await;
}

/// Formats a compute response's `choices`' events onto `conn_id` until the response ends: each
/// step of one choice as it comes when the response streams (the events the engine produced for
/// it together, [`Choices::same_step`]), every choice's events at once otherwise, each write a `send` of the request of trace id `trace`; and hands the response
/// over at an exec's pause, with `arrived`, when its request arrived.
#[expect(
    clippy::too_many_arguments,
    reason = "drives both fresh and resumed compute event loops with exec-pause handoff support"
)]
async fn run_compute_loop(
    response: Response,
    mut choices: Choices,
    mut session: Vec<u8>,
    streamed: bool,
    return_logprobs: bool,
    buffered: Vec<proto::request::wire::TimedEvent>,
    head_deadline: Option<tokio::time::Instant>,
    arrived: std::time::SystemTime,
    trace: u64,
) {
    use proto::request::{Event, RequestId, wire};

    let Response {
        conn_id,
        leader,
        recorder,
        conns,
        pause: mut pause_rx,
        permit: _permit,
    } = response;
    // A response ends once nobody can receive it: its client closed the connection, or the
    // peer of a dialed connection asked to end it. Its choices are cancelled then, which ends
    // their engine requests, whether or not an event came since the request was submitted (a
    // long prefill, or a request that waits for room, sends none for a long time).
    let listened = Arc::clone(&conns);
    let abandoned = std::pin::pin!(async move { listened.abandoned(conn_id).await });
    let mut abandoned = abandoned;
    let cancelled = |choices: &mut Choices, conns: &ConnectionManager| {
        choices.cancel();
        conns.close_connection(conn_id);
    };

    let send_timeout_504 = |conns: &ConnectionManager| {
        let response = conns.host_responses().format_error(
            504,
            "request_timeout",
            HEAD_TIMEOUT_MESSAGE,
            None,
            true,
        );
        conns.respond_current(conn_id, response);
        conns.close_connection(conn_id);
        recorder.requests().ended(true);
    };
    let timed = |choice: u32, at_ns: u64, ev: Event| wire::TimedEvent {
        at_ns,
        event: Some(ev.to_wire(RequestId(0)).0),
        choice,
    };
    // The checkpoint of the response at an exec's pause: every choice's stream on the replica
    // that serves it now, its session, and the events read but not formatted yet; `None` for a
    // response with neither an open choice nor an event left to format. A choice no handed-over
    // replica serves cannot go on in the next image: the response ends here with an error rather
    // than going on with another engine's request.
    let build_snapshot = |choices: &mut Choices,
                          session: Vec<u8>,
                          pending: Vec<wire::TimedEvent>|
     -> Option<StreamSnapshot> {
        let snapshots = match choices.checkpoint(&leader.replicas()) {
            Ok(snapshots) if pending.is_empty() && snapshots.iter().all(|choice| choice.ended) => {
                return None;
            }
            Ok(snapshots) => snapshots,
            Err(error) => {
                warn!(conn_id, %error, "a response cannot be handed to the next image");
                choices.finish("error");
                end_unfinished(&conns, conn_id, streamed);
                recorder.requests().ended(true);
                return None;
            }
        };
        let buffered_events = pending.iter().map(prost::Message::encode_to_vec).collect();
        Some(StreamSnapshot {
            conn_id,
            arrival: clock::unix_nanos(arrived),
            session,
            streamed,
            return_logprobs,
            buffered_events,
            choices: snapshots,
        })
    };

    if streamed {
        // How long the stream waits for its next event before its handler keeps the connection
        // alive (`server_config.stream_keep_alive`, none for zero): only once the response wrote
        // its head, which the response head's deadline governs until then.
        let keep_alive = Some(leader.server_config().stream_keep_alive).filter(|d| !d.is_zero());
        let mut wrote = false;
        // The step an earlier image read and handed over unformatted, formatted first: the
        // events of one step of one choice, as a batch below is.
        let mut handed = buffered;
        loop {
            if !conns.is_live(conn_id) {
                choices.cancel();
                return;
            }
            // Check whether a daemon `exec` requested a clean boundary before pulling more events.
            if let Ok(reply_tx) = pause_rx.try_recv() {
                let pending = std::mem::take(&mut handed);
                let _ = reply_tx.send(build_snapshot(&mut choices, session, pending));
                return;
            }
            let wire_events: Vec<wire::TimedEvent> = if handed.is_empty() {
                match next_event(
                    &mut choices,
                    &mut pause_rx,
                    head_deadline,
                    keep_alive.filter(|_| wrote),
                    &mut abandoned,
                )
                .await
                {
                    // A batch is the events of one step of one choice, as the engine produced
                    // them together: its tokens with their scores, and a terminal that follows
                    // them. The handler formats it as one event of the stream, and a stop string
                    // or an acknowledgement concerns that choice.
                    NextEvent::Event(Some((choice, ev))) => {
                        let mut batch = vec![timed(choice, clock::now_unix_nanos(), ev)];
                        while let Some(next_ev) = choices.same_step(choice) {
                            batch.push(timed(choice, clock::now_unix_nanos(), next_ev));
                        }
                        batch
                    }
                    // No event to format: the engine formats the handler's keep-alive, a step of
                    // no events.
                    NextEvent::Idle => Vec::new(),
                    NextEvent::Event(None) => {
                        // Every choice ended without the handler finishing the response: close
                        // the unfinished stream instead of leaving the connection open.
                        end_unfinished(&conns, conn_id, true);
                        recorder.requests().ended(true);
                        return;
                    }
                    NextEvent::Cancelled => {
                        cancelled(&mut choices, &conns);
                        return;
                    }
                    NextEvent::Paused(reply_tx) => {
                        let _ = reply_tx.send(build_snapshot(&mut choices, session, Vec::new()));
                        return;
                    }
                    NextEvent::Expired => {
                        choices.cancel();
                        send_timeout_504(&conns);
                        return;
                    }
                }
            } else {
                std::mem::take(&mut handed)
            };
            // If an untrusted trial rollback terminated a choice between pulling its tokens and
            // formatting them, discard the untrusted batch and format the terminal error instead.
            let mut wire_events = wire_events;
            let mut batch_is_error = is_terminal_error_batch(&wire_events);
            if !batch_is_error && let Some((choice, error)) = choices.take_termination() {
                wire_events = vec![timed(choice, clock::now_unix_nanos(), error)];
                batch_is_error = true;
            }
            let op = crate::engine::client::EngineOp::FormatEvents {
                session,
                events: wire_events,
            };
            // An exec's pause is answered while the step is formatted too: the formatting's
            // result is dropped unwritten, and the step goes to the next image as read but not
            // formatted, with the session it was formatted under, which formats it again.
            // Likewise, an untrusted rollback termination aborts any in-flight non-error step
            // before bytes are written so untrusted tokens never leak across engine retries.
            let formatted = match formatting(
                &mut pause_rx,
                (!batch_is_error).then_some(&choices),
                send_format(&leader, &recorder, &conns, conn_id, &op, trace),
            )
            .await
            {
                Formatting::Done(formatted) => formatted,
                Formatting::Terminated => {
                    let crate::engine::client::EngineOp::FormatEvents {
                        session: kept_session,
                        ..
                    } = op
                    else {
                        unreachable!("the step's operation is a formatting of its events");
                    };
                    session = kept_session;
                    if let Some((choice, error)) = choices.take_termination() {
                        handed = vec![timed(choice, clock::now_unix_nanos(), error)];
                    }
                    continue;
                }
                Formatting::Paused(reply_tx) => {
                    let crate::engine::client::EngineOp::FormatEvents { session, events } = op
                    else {
                        unreachable!("the step's operation is a formatting of its events");
                    };
                    let _ = reply_tx.send(build_snapshot(&mut choices, session, events));
                    return;
                }
            };
            let Some(formatted) = formatted else {
                choices.cancel();
                conns.close_connection(conn_id);
                recorder.requests().ended(true);
                return;
            };
            session = formatted.session;
            wrote |= formatted.wrote;
            if formatted.finished {
                // End every open choice when the handler finishes the response (whether normally,
                // early on a protocol stop condition, or on failure).
                choices.finish(if formatted.failed { "error" } else { "stop" });
                recorder.requests().ended(formatted.failed);
                if formatted.live {
                    conns.response_ended(conn_id);
                }
                return;
            }
            if !formatted.live {
                choices.cancel();
                return;
            }
        }
    } else {
        // Every choice's events, until every choice ended or one failed.
        let mut collected = buffered;
        // A media request's artifact, whose bytes follow the handler's response (`Output::Media`):
        // the event the engine formats states their type and length alone.
        let mut artifact: Option<std::sync::Arc<dyn proto::request::ArtifactMedia>> = None;
        loop {
            let (choice, ev) = match next_event(
                &mut choices,
                &mut pause_rx,
                head_deadline,
                None,
                &mut abandoned,
            )
            .await
            {
                NextEvent::Event(Some(next)) => next,
                NextEvent::Event(None) => break,
                NextEvent::Cancelled => {
                    cancelled(&mut choices, &conns);
                    return;
                }
                NextEvent::Paused(reply_tx) => {
                    let _ = reply_tx.send(build_snapshot(&mut choices, session, collected));
                    return;
                }
                NextEvent::Expired => {
                    choices.cancel();
                    send_timeout_504(&conns);
                    return;
                }
                // A response that is one document waits without a keep-alive.
                NextEvent::Idle => continue,
            };
            if !conns.is_live(conn_id) {
                choices.cancel();
                return;
            }
            let failed = matches!(
                ev,
                Event::Rejected { .. }
                    | Event::Error { .. }
                    | Event::Finished {
                        reason: proto::request::FinishReason::Error,
                        ..
                    }
            );
            if let Event::Artifact(produced) = &ev {
                artifact = Some(std::sync::Arc::clone(&produced.media));
            }
            collected.push(timed(choice, clock::now_unix_nanos(), ev));
            if failed {
                // The response fails with its choice: the others end with it.
                choices.finish("error");
                break;
            }
        }
        if collected.is_empty() {
            end_unfinished(&conns, conn_id, false);
            recorder.requests().ended(true);
            return;
        }
        let op = crate::engine::client::EngineOp::FormatEvents {
            session,
            events: collected,
        };
        let body = artifact.as_ref().map(|media| media.bytes());
        let format = send_format_with(&leader, &recorder, &conns, conn_id, &op, body, trace);
        // An exec's pause is answered while the document is formatted too, its events going to
        // the next image unformatted, unless they carry a media artifact: its bytes live in this
        // process alone, so the response finishes here, and the pause waits for the formatting,
        // which ends with the engine's answer or with its link.
        let formatted = if artifact.is_some() {
            format.await
        } else {
            match formatting(&mut pause_rx, None, format).await {
                Formatting::Done(formatted) => formatted,
                Formatting::Terminated => unreachable!("buffered formatting disables termination"),
                Formatting::Paused(reply_tx) => {
                    let crate::engine::client::EngineOp::FormatEvents { session, events } = op
                    else {
                        unreachable!("the document's operation is a formatting of its events");
                    };
                    let _ = reply_tx.send(build_snapshot(&mut choices, session, events));
                    return;
                }
            }
        };
        if let Some(formatted) = formatted {
            if formatted.finished {
                recorder.requests().ended(formatted.failed);
                if formatted.live {
                    conns.response_ended(conn_id);
                }
            } else {
                end_unfinished(&conns, conn_id, false);
                recorder.requests().ended(true);
            }
        } else {
            conns.close_connection(conn_id);
            recorder.requests().ended(true);
        }
    }
}

/// Whether `events` already carries a terminal error or rejection that must be formatted through
/// to the client rather than pre-empted by a WAL rollback termination.
fn is_terminal_error_batch(events: &[proto::request::wire::TimedEvent]) -> bool {
    use proto::request::wire::event::Kind;
    events.iter().any(|timed| {
        matches!(
            timed.event.as_ref().and_then(|ev| ev.kind.as_ref()),
            Some(Kind::Error(_) | Kind::Rejected(_))
        )
    })
}

/// What formatting a response's bytes ended with, or the exec's pause / WAL rollback termination
/// that came first ([`formatting`]).
enum Formatting {
    /// The formatting ended: what [`send_format`] returned.
    Done(Option<FormatResult>),
    /// An untrusted trial rollback terminated an open choice before the step wrote bytes; the
    /// formatting was dropped so the loop can format the terminal error instead.
    Terminated,
    /// An exec's pause asks for the response's checkpoint, which it receives on this sender;
    /// the formatting was dropped, its bytes unwritten.
    Paused(tokio::sync::oneshot::Sender<Option<StreamSnapshot>>),
}

/// Awaits `format`, unless an exec's pause (`pause`) or (when `choices` is `Some`) a WAL
/// untrusted-rollback termination on `choices` comes first: the formatting is then dropped before
/// it wrote anything (the bytes are written only after the engine's answer, `send_format_with`).
async fn formatting(
    pause: &mut PauseRx,
    choices: Option<&Choices>,
    format: impl std::future::Future<Output = Option<FormatResult>>,
) -> Formatting {
    let terminated = async {
        match choices {
            Some(choices) => {
                let _ = choices.terminated().await;
            }
            None => std::future::pending::<()>().await,
        }
    };
    tokio::select! {
        biased;
        Ok(reply) = &mut *pause => Formatting::Paused(reply),
        () = terminated => Formatting::Terminated,
        formatted = format => Formatting::Done(formatted),
    }
}

/// What waiting for a compute response's next event ended with ([`next_event`]).
enum NextEvent {
    /// A choice's next event, or `None` once every choice ended.
    Event(Option<(u32, proto::request::Event)>),
    /// An exec's pause asks for the response's checkpoint, which it receives on this sender.
    Paused(tokio::sync::oneshot::Sender<Option<StreamSnapshot>>),
    /// The response head's deadline passed first.
    Expired,
    /// The stream waited its keep-alive without an event.
    Idle,
    /// Nobody can receive the response any more: its connection closed, or the peer of the
    /// dialed connection it is delivered on asked to end it ([`ConnectionManager::abandoned`]).
    Cancelled,
}

/// Waits for the next event of `choices` until the response head's `deadline` (none once the
/// head left), and at most `keep_alive` when one is stated, unless an exec's pause (`pause`)
/// comes first: a pause is answered before any event already waiting, so the response stops at
/// the boundary it reached. The response's abandonment (`abandoned`: its connection closed, or
/// the peer of a response delivered elsewhere asked to end it) comes before any event too, and
/// ends the wait while no event comes.
async fn next_event(
    choices: &mut Choices,
    pause: &mut PauseRx,
    deadline: Option<tokio::time::Instant>,
    keep_alive: Option<Duration>,
    abandoned: &mut std::pin::Pin<&mut (impl std::future::Future<Output = ()> + ?Sized)>,
) -> NextEvent {
    let event = async {
        let next = async {
            match keep_alive {
                Some(keep_alive) => match tokio::time::timeout(keep_alive, choices.recv()).await {
                    Ok(next) => NextEvent::Event(next),
                    Err(_) => NextEvent::Idle,
                },
                None => NextEvent::Event(choices.recv().await),
            }
        };
        match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, next).await {
                Ok(next) => next,
                Err(_) => NextEvent::Expired,
            },
            None => next.await,
        }
    };
    tokio::select! {
        biased;
        Ok(reply) = &mut *pause => NextEvent::Paused(reply),
        () = abandoned.as_mut() => NextEvent::Cancelled,
        next = event => next,
    }
}

/// When the response head of a request that `arrived` is due under `request_timeout`
/// (`server_config.request_timeout`): the timeout after the arrival, on the runtime's clock, so
/// every stage until the head (acceptance, compute, a resumption after an exec) spends one
/// deadline; now when the timeout already elapsed. `None` when the deployment states no timeout.
pub(super) fn response_head_deadline(
    arrived: std::time::SystemTime,
    request_timeout: Option<Duration>,
) -> Option<tokio::time::Instant> {
    let timeout = request_timeout?;
    // The arrival is wall-clock time, which a successor image reads from the handoff; a clock
    // set back counts no time as elapsed.
    let elapsed = std::time::SystemTime::now()
        .duration_since(arrived)
        .unwrap_or_default();
    Some(tokio::time::Instant::now() + timeout.saturating_sub(elapsed))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::net::UnixStream;
    use tokio_util::either::Either;
    use tokio_util::sync::CancellationToken;

    use super::*;

    /// A request's response head is due `request_timeout` after its arrival whichever stage
    /// asks: what its acceptance (or the image before an exec) spent is spent, and a request
    /// past its timeout is due at once.
    #[tokio::test]
    async fn the_response_head_deadline_counts_from_the_arrival() {
        let timeout = Some(Duration::from_secs(5));
        let now = std::time::SystemTime::now();

        let accepted_late =
            response_head_deadline(now - Duration::from_secs(3), timeout).expect("a deadline");
        let left = accepted_late - tokio::time::Instant::now();
        assert!(left <= Duration::from_secs(2), "{left:?}");
        assert!(left > Duration::from_millis(1500), "{left:?}");

        let expired =
            response_head_deadline(now - Duration::from_secs(10), timeout).expect("a deadline");
        assert!(expired <= tokio::time::Instant::now());

        assert_eq!(response_head_deadline(now, None), None);
    }

    /// The checkpoint of a response on `conn_id`.
    fn snapshot(conn_id: hlse_core::connections::ConnId) -> StreamSnapshot {
        StreamSnapshot {
            conn_id,
            arrival: 0,
            session: b"session".to_vec(),
            streamed: true,
            return_logprobs: false,
            buffered_events: Vec::new(),
            choices: vec![super::super::choices::ChoiceSnapshot {
                replica: 0,
                engine_request: 7,
                consumed: 3,
                record: None,
                ended: false,
                continuity: Default::default(),
            }],
        }
    }

    /// The next frame the daemon sent on `engine`'s end of a request link that is not of the
    /// daemon's own upkeep (a cache sync), read off the runtime's threads.
    async fn next_frame(
        engine: Arc<std::sync::Mutex<service::Connection>>,
    ) -> proto::request::wire::ToEngine {
        tokio::time::timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || {
                loop {
                    let (frame, _) = service::lock(&engine)
                        .recv_next_with::<proto::request::wire::ToEngine>()
                        .expect("the daemon's frame");
                    if !matches!(
                        frame.kind,
                        Some(proto::request::wire::to_engine::Kind::CacheSync(_))
                    ) {
                        return frame;
                    }
                }
            }),
        )
        .await
        .expect("the daemon sends a frame")
        .unwrap()
    }

    /// A text request that generates `tokens` tokens, as the request interface encodes it.
    fn text_request(tokens: usize) -> Vec<u8> {
        proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
            trace: 0,
            request_id: Default::default(),
            prompt_token_ids: vec![1, 2, 3],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: tokens,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
            extras: Default::default(),
        }))
        .encode_wire()
    }

    /// A response whose request waits for an engine to admit it (the engine's admission gate
    /// holds it) is handed to the next image at an exec's pause without waiting for the gate: the
    /// request crosses as a continuation submitted from its record, and the engine that holds it
    /// is told to cancel it on this image's connection before the exec goes on.
    #[tokio::test]
    async fn a_request_waiting_at_the_gate_crosses_unadmitted_and_is_cancelled_here() {
        use proto::request::wire::{self, command, to_engine};

        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (conn_id, _client) = connection(&conns, &shutdown);
        let (holding, engine) = crate::test_support::holding_client(1);
        let engine = Arc::new(std::sync::Mutex::new(engine));
        let leader = Arc::new(crate::test_support::leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(holding)],
        ));
        let record = text_request(4);
        let task = wire::ComputeTask {
            request: record.clone(),
            session: b"session".to_vec(),
            streamed: true,
            ..Default::default()
        };

        let driving = Arc::clone(&leader);
        let recorder = crate::test_support::recorder();
        let response_conns = Arc::clone(&conns);
        assert!(streams.spawn(None, move |pause, permit| {
            let response = Response {
                conn_id,
                leader: driving,
                recorder,
                conns: response_conns,
                pause,
                permit,
            };
            // The handler routed the request to the engine's scheduler, as a schedule places it.
            drive_compute_request(
                response,
                task,
                vec![(Some((0, 0)), None)],
                None,
                std::time::SystemTime::now(),
            )
        }));
        let submitted = next_frame(Arc::clone(&engine)).await;
        let Some(to_engine::Kind::Submit(submit)) = submitted.kind else {
            panic!("the engine was given no request: {submitted:?}");
        };
        let local = submit.requests[0].id;

        let handed = streams.pause_all().await;
        assert_eq!(handed.len(), 1);
        let choices = &handed[0].choices;
        assert_eq!(choices.len(), 1);
        assert!(!choices[0].ended);
        assert_eq!(choices[0].record.as_deref(), Some(record.as_slice()));
        assert!(choices[0].continuity.migratable.is_some());

        let flushing = Arc::clone(&leader);
        tokio::task::spawn_blocking(move || flushing.flush_engines())
            .await
            .unwrap();
        let cancelled = next_frame(Arc::clone(&engine)).await;
        assert!(
            matches!(
                &cancelled.kind,
                Some(to_engine::Kind::Command(wire::Command {
                    request,
                    kind: Some(command::Kind::Cancel(_)),
                })) if *request == local
            ),
            "{cancelled:?}"
        );

        // The next image submits the request from its record and streams its tokens.
        let (generating, _) = crate::test_support::scripted_client(2, |arrival| match arrival {
            crate::test_support::Arrival::Submitted(_) => vec![
                proto::request::Event::TextToken {
                    id: 9,
                    logprob: None,
                },
                proto::request::Event::Finished {
                    reason: proto::request::FinishReason::MaxTokens,
                    stop_reason: None,
                    prompt_tokens: 3,
                    completion_tokens: 1,
                },
            ],
            crate::test_support::Arrival::TakenOver(_) => Vec::new(),
        });
        let successor = Arc::new(crate::test_support::leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(generating)],
        ));
        let mut adopted = take_over_compute_request(
            &successor,
            &crate::test_support::recorder(),
            handed.into_iter().next().unwrap(),
        )
        .expect("the next image takes the response over");
        let mut events = Vec::new();
        while let Some((_, event)) =
            tokio::time::timeout(Duration::from_secs(5), adopted.choices.recv())
                .await
                .expect("the continuation streams")
        {
            events.push(event);
        }
        assert!(
            matches!(
                events.as_slice(),
                [
                    proto::request::Event::TextToken { id: 9, .. },
                    proto::request::Event::Finished { .. }
                ]
            ),
            "{events:?}"
        );
        shutdown.cancel();
    }

    /// A response the next image cannot go on with (one of its choices names a replica the
    /// deployment does not serve) leaves no stream of it running: each choice it could take over
    /// is taken over and then cancelled on its engine.
    #[tokio::test]
    async fn a_response_the_successor_cannot_go_on_with_cancels_what_it_took_over() {
        use crate::test_support::Arrival;
        use proto::request::wire::command;

        let (client, engine) = crate::test_support::scripted_client(1, |arrival| match arrival {
            Arrival::TakenOver(_) => vec![proto::request::Event::TextToken {
                id: 1,
                logprob: None,
            }],
            Arrival::Submitted(_) => Vec::new(),
        });
        let leader = Arc::new(crate::test_support::leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::new(client)],
        ));
        let mut handed = snapshot(1);
        let mut gone = handed.choices[0].clone();
        gone.replica = 5;
        handed.choices.push(gone);

        let refused = take_over_compute_request(&leader, &crate::test_support::recorder(), handed);
        assert!(refused.is_err());
        let kinds: Vec<_> = (0..2)
            .map(|_| {
                engine
                    .commands
                    .recv_timeout(Duration::from_secs(5))
                    .expect("the engine is commanded")
                    .kind
            })
            .collect();
        assert!(
            matches!(
                kinds.as_slice(),
                [
                    Some(command::Kind::Takeover(_)),
                    Some(command::Kind::Cancel(_))
                ]
            ),
            "{kinds:?}"
        );
    }

    /// A response that answers an exec's pause with its snapshot.
    async fn checkpointing(
        conn_id: hlse_core::connections::ConnId,
        pause: PauseRx,
        _permit: StreamPermit,
    ) {
        if let Ok(reply) = pause.await {
            let _ = reply.send(Some(snapshot(conn_id)));
        }
    }

    /// A connection served by `conns`, and its client.
    fn connection(
        conns: &Arc<ConnectionManager>,
        shutdown: &CancellationToken,
    ) -> (hlse_core::connections::ConnId, UnixStream) {
        let (server, client) = UnixStream::pair().unwrap();
        let id = conns
            .accept_stream_on(
                crate::connections::CLIENT_LISTENER,
                Either::Right(server),
                shutdown.clone(),
            )
            .unwrap();
        (id, client)
    }

    /// An exec that does not happen gives the responses it paused back: the registry takes
    /// responses again, and each one handed over goes on in this image.
    #[tokio::test]
    async fn a_failed_exec_resumes_the_responses_it_handed_over() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (id, _client) = connection(&conns, &shutdown);
        let resumed = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&resumed);
        streams.set_resume(Some(Arc::new(
            move |_streams: &Arc<ActiveStreams>, stream: StreamSnapshot| {
                service::lock(&seen).push(stream.conn_id);
            },
        )));

        assert!(streams.spawn(None, move |pause, permit| {
            checkpointing(id, pause, permit)
        }));
        let handed = streams.pause_all().await;
        assert_eq!(handed.len(), 1);
        assert!(!streams.spawn(None, |_pause, _permit| async {}));

        streams.resume_paused(handed);
        assert_eq!(*service::lock(&resumed), vec![id]);
        assert!(streams.spawn(None, |_pause, _permit| async {}));
        shutdown.cancel();
    }

    /// Dropping an armed [`ActiveStreamsPauseGuard`] re-opens the registry and resumes every
    /// paused stream, whereas calling [`ActiveStreamsPauseGuard::disarm`] keeps the registry
    /// frozen and never invokes the resume callback (preventing death-rattle stream restarts on a
    /// handing-over or shutting-down leader).
    #[tokio::test]
    async fn active_streams_pause_guard_resumes_on_drop_and_stays_frozen_when_disarmed() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (id1, _client1) = connection(&conns, &shutdown);
        let resumed = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&resumed);
        streams.set_resume(Some(Arc::new(
            move |_streams: &Arc<ActiveStreams>, stream: StreamSnapshot| {
                service::lock(&seen).push(stream.conn_id);
            },
        )));

        // 1. Armed drop resumes paused streams and re-opens the registry.
        assert!(streams.spawn(None, move |pause, permit| {
            checkpointing(id1, pause, permit)
        }));
        let guard = streams.pause_guard().await;
        assert_eq!(guard.snapshots().len(), 1);
        assert!(!streams.spawn(None, |_pause, _permit| async {}));
        drop(guard);
        assert_eq!(*service::lock(&resumed), vec![id1]);
        assert!(streams.spawn(None, |_pause, _permit| async {}));

        // 2. Disarmed guard returns snapshots, never invokes resume, and keeps registry frozen.
        let (id2, _client2) = connection(&conns, &shutdown);
        service::lock(&resumed).clear();
        assert!(streams.spawn(None, move |pause, permit| {
            checkpointing(id2, pause, permit)
        }));
        let guard = streams.pause_guard().await;
        let disarmed_snapshots = guard.disarm();
        assert_eq!(disarmed_snapshots.len(), 1);
        assert_eq!(disarmed_snapshots[0].conn_id, id2);
        assert!(
            service::lock(&resumed).is_empty(),
            "disarmed guard must never resume streams"
        );
        assert!(
            !streams.spawn(None, |_pause, _permit| async {}),
            "disarmed guard must keep ActiveStreams frozen"
        );
        shutdown.cancel();
    }

    /// Regression test: if `pause_all` freezes `ActiveStreams::entries` after `spawn`'s initial
    /// check and before registration, dropping the unspawned future (which owns `StreamPermit`)
    /// must not re-acquire `self.entries` under the same lock or leak the in-flight permit.
    #[tokio::test]
    async fn spawn_racing_with_pause_all_releases_permit_without_deadlock() {
        let streams = Arc::new(ActiveStreams::default());

        let permit = streams.try_admit(1).expect("admit one compute slot");
        assert_eq!(streams.count(), 1);

        let racing_streams = Arc::clone(&streams);
        let spawned = streams.spawn(Some(permit), move |_pause, held_permit| {
            // Deterministically simulate `pause_all` freezing `entries` while `task` builds its
            // future outside the lock.
            service::lock(&racing_streams.entries).take();
            async move {
                let _keep = held_permit;
            }
        });

        assert!(
            !spawned,
            "spawn must reject registration once entries is frozen"
        );
        assert_eq!(
            streams.count(),
            0,
            "dropped future must release its StreamPermit in-flight slot"
        );
    }

    /// Regression test: while `run_compute_loop` is awaiting `FormatEvents` for a non-error batch
    /// of tokens on a stalled/dying engine, an untrusted WAL rollback must abort the in-flight
    /// formatting before writing any bytes, drop the untrusted tokens, and immediately format the
    /// terminal `Event::Error` on the live engine.
    #[tokio::test]
    async fn streamed_formatting_aborts_untrusted_batch_and_emits_error_on_wal_rollback() {
        use std::os::unix::net::UnixStream as StdUnixStream;
        use std::path::Path;

        use proto::request::wire::{self, engine_command, from_engine, operated, to_engine};
        use service::Connection;
        use tokio::io::AsyncReadExt;

        use crate::leader::wal::TrialScope;

        let (daemon_sock, engine_sock) = StdUnixStream::pair().unwrap();
        let reader = Connection::new(daemon_sock.try_clone().unwrap()).unwrap();
        let writer = Connection::new(daemon_sock).unwrap();
        let mut engine_end = Connection::new(engine_sock).unwrap();
        let client = Arc::new(
            crate::engine::client::EngineClient::new(
                reader,
                writer,
                29,
                crate::test_support::engine_info(),
                crate::engine::client::EngineState::Serving,
                Box::new(|_| {}),
                crate::engine::client::EngineProcess {
                    engine: 29,
                    processes: crate::engine::ProcessSocket::new(
                        service::Endpoint::unix(Path::new("/nonexistent/test.sock")),
                        "test".to_owned(),
                    ),
                    control: None,
                },
            )
            .unwrap(),
        );
        let leader = Arc::new(crate::test_support::leader_over(
            crate::test_support::SERVED_MODEL.to_owned(),
            vec![Arc::clone(&client)],
        ));
        let wal = leader.wal();

        // Fake engine:
        // 1. Accepts the request and emits two `TextToken`s (id=10, then id=20).
        // 2. Replies normally to the first `FormatEvents` (token 10).
        // 3. Holds the second `FormatEvents` (token 20) unanswered until the test triggers WAL
        //    untrusted rollback, proving that the stalled untrusted token batch is aborted and
        //    never written, and that the subsequent `Event::Error` formatting is answered and
        //    delivered to the client.
        let (stalled_tx, stalled_rx) = tokio::sync::oneshot::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let engine_thread = std::thread::spawn(move || {
            let mut stalled_tx = Some(stalled_tx);
            let mut format_calls = 0usize;
            while let Ok(Some(frame)) = engine_end.recv::<wire::ToEngine>(Duration::from_secs(5)) {
                match frame.kind {
                    Some(to_engine::Kind::Submit(sub)) => {
                        let req_id = sub.requests[0].id;
                        engine_end
                            .deliver(&wire::FromEngine {
                                kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                                    request: req_id,
                                    scheduler: 0,
                                    engine_request: req_id,
                                    session: None,
                                    owner: None,
                                    endpoint: None,
                                })),
                            })
                            .unwrap();
                        for tok in [10u32, 20u32] {
                            let (ev, _) = proto::request::Event::TextToken {
                                id: tok,
                                logprob: None,
                            }
                            .to_wire(proto::request::RequestId(req_id));
                            engine_end
                                .deliver(&wire::FromEngine {
                                    kind: Some(from_engine::Kind::Events(wire::Events {
                                        events: vec![ev],
                                    })),
                                })
                                .unwrap();
                        }
                    }
                    Some(to_engine::Kind::Engine(wire::EngineCommand {
                        kind: Some(engine_command::Kind::FormatEvents(fmt)),
                    })) => {
                        format_calls += 1;
                        let has_error = fmt.events.iter().any(|timed| {
                            matches!(
                                timed.event.as_ref().and_then(|e| e.kind.as_ref()),
                                Some(wire::event::Kind::Error(_))
                            )
                        });
                        if !has_error && format_calls == 2 {
                            // Stall the untrusted second token batch; do NOT reply to it.
                            if let Some(tx) = stalled_tx.take() {
                                let _ = tx.send(());
                            }
                            continue;
                        }
                        let payload = if has_error {
                            b"ERROR_FRAME\n".to_vec()
                        } else {
                            b"TOKEN_10\n".to_vec()
                        };
                        engine_end
                            .deliver(&wire::FromEngine {
                                kind: Some(from_engine::Kind::Operated(wire::Operated {
                                    id: fmt.id,
                                    error: String::new(),
                                    reports: Some(operated::Reports::FormattedEvents(
                                        wire::FormattedEvents {
                                            session: fmt.session,
                                            response: payload,
                                            finished: has_error,
                                            failed: has_error,
                                            samples: Vec::new(),
                                        },
                                    )),
                                })),
                            })
                            .unwrap();
                        if has_error {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let _ = done_rx.recv();
        });

        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let (conn_id, mut client_sock) = connection(&conns, &shutdown);
        let streams = Arc::new(ActiveStreams::default());
        let task = proto::request::wire::ComputeTask {
            request: text_request(8),
            session: b"session".to_vec(),
            streamed: true,
            ..Default::default()
        };

        let driving = Arc::clone(&leader);
        let recorder = crate::test_support::recorder();
        let response_conns = Arc::clone(&conns);
        assert!(streams.spawn(None, move |pause, permit| {
            drive_compute_request(
                Response {
                    conn_id,
                    leader: driving,
                    recorder,
                    conns: response_conns,
                    pause,
                    permit,
                },
                task,
                vec![(Some((0, 0)), None)],
                None,
                std::time::SystemTime::now(),
            )
        }));

        // Wait until token 20 is actively stalled inside `send_format`, then trigger WAL rollback.
        tokio::time::timeout(Duration::from_secs(3), stalled_rx)
            .await
            .expect("second FormatEvents call stalled")
            .unwrap();
        let terminated = wal.terminate_untrusted_streams(
            33,
            TrialScope::Epoch { epoch: 29 },
            "rollback during FormatEvents",
        );
        assert_eq!(terminated.len(), 1);

        // Wait for the compute task to finish formatting the terminal error frame.
        tokio::time::timeout(Duration::from_secs(3), streams.drained())
            .await
            .expect("compute loop must abort stalled formatting and emit terminal error");

        let mut received = String::new();
        let mut buf = [0u8; 256];
        while !received.contains("ERROR_FRAME\n") {
            let n = tokio::time::timeout(Duration::from_secs(2), client_sock.read(&mut buf))
                .await
                .expect("client receives both first token and terminal error frame")
                .unwrap();
            assert!(n > 0, "unexpected EOF before ERROR_FRAME: {received:?}");
            received.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        assert!(
            received.contains("TOKEN_10\n") && received.contains("ERROR_FRAME\n"),
            "expected first token followed immediately by terminal error frame, got {received:?}"
        );

        let _ = done_tx.send(());
        client.detach();
        let _ = engine_thread.join();
        shutdown.cancel();
    }
}
