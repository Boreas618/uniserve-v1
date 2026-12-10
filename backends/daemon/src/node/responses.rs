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

/// How long an exec waits for each compute response to reach a clean event boundary and checkpoint
/// itself; one that does not by then is stopped and ended with an error response.
const PAUSE_GRACE: Duration = Duration::from_secs(2);

/// Resumes in this image a response an exec that did not happen had checkpointed.
pub(crate) type Resume = Arc<dyn Fn(&Arc<ActiveStreams>, StreamSnapshot) + Send + Sync>;

/// One in-flight compute response: its connection, whether it streams (its head left with its
/// request's commit), where an exec's pause reaches it, and its task.
struct ActiveStream {
    conn_id: hlse_core::connections::ConnId,
    streamed: bool,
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

    /// Starts the response `task` makes for `conn_id`, registered so that an exec's pause
    /// reaches it; `streamed` says whether its head already left, and `permit` carries any
    /// pre-acquired compute admission slot. Returns `false`, starting nothing (and releasing any
    /// `permit`), once [`Self::pause_all`] froze the registry for an exec.
    pub(super) fn spawn<F, Fut>(
        self: &Arc<Self>,
        conn_id: hlse_core::connections::ConnId,
        streamed: bool,
        permit: Option<StreamPermit>,
        task: F,
    ) -> bool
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
        entries.insert(
            id,
            ActiveStream {
                conn_id,
                streamed,
                pause,
                task,
            },
        );
        true
    }

    /// Installs what resumes the responses a failed exec had handed over.
    pub(crate) fn set_resume(&self, resume: Option<Resume>) {
        *service::lock(&self.resume) = resume;
    }

    /// Signals every active compute task to pause at its next clean event boundary, detach its
    /// engine streams without cancelling them, and return its serializable [`StreamSnapshot`].
    ///
    /// Every response whose request bytes were committed is accounted for: it is checkpointed,
    /// or it ended its own response, or, when it does not reach a boundary within
    /// [`PAUSE_GRACE`], it is stopped before it writes again and ended here with an error
    /// response (or, when its head already left, with the connection's close).
    pub(crate) async fn pause_all(
        self: &Arc<Self>,
        conns: &Arc<ConnectionManager>,
    ) -> Vec<StreamSnapshot> {
        let pending: Vec<ActiveStream> = service::lock(&self.entries)
            .take()
            .map(|entries| entries.into_values().collect())
            .unwrap_or_default();
        let paused = pending.into_iter().map(|stream| async move {
            let ActiveStream {
                conn_id,
                streamed,
                pause,
                mut task,
            } = stream;
            let (reply_tx, mut reply_rx) = tokio::sync::oneshot::channel();
            // A task that no longer listens for the pause has the grace to end by itself.
            let listening = pause.send(reply_tx).is_ok();
            let answered = tokio::time::timeout(PAUSE_GRACE, async {
                if listening {
                    (&mut reply_rx).await.ok()
                } else {
                    let _ = (&mut task).await;
                    None
                }
            })
            .await;
            match answered {
                Ok(Some(snapshot)) => snapshot,
                // The task ended its response without checkpointing it.
                Ok(None) if listening || task.is_finished() => None,
                Ok(None) | Err(_) => {
                    // Past the grace: the task stops at its next await, before it writes again,
                    // unless it checkpointed itself meanwhile.
                    task.abort();
                    let ended = (&mut task).await.is_ok();
                    match reply_rx.try_recv() {
                        Ok(snapshot) => snapshot,
                        Err(_) if ended => None,
                        Err(_) => {
                            end_unfinished(conns, conn_id, streamed);
                            None
                        }
                    }
                }
            }
        });
        futures::future::join_all(paused)
            .await
            .into_iter()
            .flatten()
            .collect()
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

pub(super) fn http_error_response(
    status: u16,
    reason: &str,
    code: &str,
    message: &str,
    retry_after_secs: Option<u64>,
    close: bool,
) -> Vec<u8> {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": serde_json::Value::Null,
            "code": code,
        }
    })
    .to_string();
    let retry_hdr = retry_after_secs
        .map(|secs| format!("retry-after: {secs}\r\n"))
        .unwrap_or_default();
    let close_hdr = if close { "connection: close\r\n" } else { "" };
    format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\n{retry_hdr}{close_hdr}content-length: {}\r\n\r\n{body}",
        body.len(),
    )
    .into_bytes()
}

/// Ends a response that cannot go on, whose request bytes were committed: a response whose head
/// has not left is answered with a 503 its client retries; one that streams, whose head left,
/// ends with its connection's close. The caller counts an inference request it ended
/// (`Recorder::requests`).
pub(super) fn end_unfinished(
    conns: &ConnectionManager,
    conn_id: hlse_core::connections::ConnId,
    streamed: bool,
) {
    if !streamed {
        let response = http_error_response(
            503,
            "Service Unavailable",
            "server_restarting",
            "The server restarted before the response was ready; retry the request",
            Some(1),
            true,
        );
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
    op: crate::engine::client::EngineOp,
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
    op: crate::engine::client::EngineOp,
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
                } else {
                    let _send = service::span::request(service::span::Stage::Send, trace);
                    match conns.respond(conn_id, generation, response) {
                        Ok(()) => true,
                        Err(
                            hlse_core::connections::ConnectionFault::StaleGeneration { .. }
                            | hlse_core::connections::ConnectionFault::EngineNotAlive,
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
            let Some(formatted) = send_format(&leader, &recorder, &conns, conn_id, op, 0).await
            else {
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
    match send_format_with(&leader, &recorder, &conns, conn_id, op, body, 0).await {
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
        Ok((events, (replica, _))) => (events, replica as usize),
        Err(error) => {
            let _ = records.cancel(&record.id, now);
            return Err(refused(503, "server_overloaded", error.to_string()));
        }
    };

    // The driver reads the bounds as they stand when the job ends.
    let bounds = Arc::clone(leader);
    tokio::spawn(jobs::drive(
        records,
        record.id.clone(),
        events,
        cancel,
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
        pause: pause_rx,
        permit,
    } = response;

    // Per `ServerConfig::request_timeout`, timeout bounds time until response head is sent,
    // counted from the request's arrival, so the time its acceptance took is spent; streamed
    // requests have already sent their HTTP response head during `HandleBytes`.
    let head_deadline = (!task.streamed)
        .then(|| response_head_deadline(arrived, request_timeout))
        .flatten();
    let send_timeout_504 = |conns: &ConnectionManager| {
        let response = http_error_response(
            504,
            "Gateway Timeout",
            "request_timeout",
            "Request timed out before response head was sent",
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
    let requests = std::iter::once(request).chain(further.into_iter().map(|choice| choice.request));
    for (bytes, (prefill_target, decode_target)) in requests.zip(routes) {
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

        trace = request.trace();
        let submit = leader.submit_routed(request, prefill_target, decode_target);
        let submitted = match head_deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, submit).await {
                Ok(result) => result,
                Err(_) => {
                    send_timeout_504(&conns);
                    return;
                }
            },
            None => submit.await,
        };
        match submitted {
            Ok((events, served)) => {
                let replica = prefill_target.map_or(0, |(r, _)| r as usize);
                let request = record::Request::new(recorder.clone(), served, arrived, trace);
                streams.push((Some(events), replica, Some(request)));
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
    let _ = send_format(&leader, &recorder, &conns, conn_id, op, 0).await;
    recorder.requests().ended(true);
    conns.response_ended(conn_id);
}

/// Resumes an in-flight compute response handed across daemon `exec` by taking over each of its
/// choices' engine streams at the position the response consumed, and continuing formatting
/// onto `stream.conn_id`.
pub(super) async fn resume_compute_request(
    response: Response,
    stream: StreamSnapshot,
    request_timeout: Option<Duration>,
) {
    use proto::request::{Request as EngineRequest, RequestId, wire};

    let Response {
        conn_id,
        leader,
        recorder,
        conns,
        pause: pause_rx,
        permit,
    } = response;

    let arrived = std::time::UNIX_EPOCH + Duration::from_nanos(stream.arrival);

    // A response of one choice states its stream in the snapshot's own fields.
    let snapshots = if stream.choices.is_empty() {
        vec![ChoiceSnapshot {
            replica: stream.replica,
            engine_request: stream.engine_request,
            consumed: stream.consumed,
            record: stream.record.clone(),
            ended: false,
            continuity: stream.continuity.clone(),
        }]
    } else {
        stream.choices.clone()
    };
    let mut streams = Vec::with_capacity(snapshots.len());
    // The trace id the response's requests carry, as their records state it.
    let mut trace = 0;
    for choice in snapshots {
        if choice.ended {
            streams.push((None, choice.replica, None));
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
                streams.push((Some(events), choice.replica, Some(request)));
            }
            Err(error) => {
                warn!(
                    conn_id,
                    engine_request = choice.engine_request,
                    %error,
                    "taking over in-flight compute stream after exec failed"
                );
                conns.close_connection(conn_id);
                recorder.requests().ended(true);
                return;
            }
        }
    }
    let buffered: Vec<wire::TimedEvent> = stream
        .buffered_events
        .iter()
        .filter_map(|bytes| prost::Message::decode(&bytes[..]).ok())
        .collect();
    // The previous image's deadline goes on: the time the request spent before the exec is
    // spent.
    let head_deadline = (!stream.streamed)
        .then(|| response_head_deadline(arrived, request_timeout))
        .flatten();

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
        stream.session,
        stream.streamed,
        stream.return_logprobs,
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
    mut buffered: Vec<proto::request::wire::TimedEvent>,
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
        let response = http_error_response(
            504,
            "Gateway Timeout",
            "request_timeout",
            "Request timed out before response head was sent",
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
    // The checkpoint of the response at an exec's pause: its choices' streams, its session, and
    // the events read but not formatted yet. A response of several choices states every choice;
    // one of one states its stream in the snapshot's own fields.
    let build_snapshot = |choices: &mut Choices,
                          session: Vec<u8>,
                          pending: Vec<wire::TimedEvent>|
     -> Option<StreamSnapshot> {
        let mut snapshots = choices.checkpoint()?;
        let buffered_events = pending.iter().map(prost::Message::encode_to_vec).collect();
        let first = if snapshots.len() == 1 {
            snapshots.pop().unwrap_or_default()
        } else {
            ChoiceSnapshot::default()
        };
        Some(StreamSnapshot {
            conn_id,
            arrival: clock::unix_nanos(arrived),
            replica: first.replica,
            engine_request: first.engine_request,
            consumed: first.consumed,
            record: first.record,
            continuity: first.continuity,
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
        // The event an earlier image read and handed over unformatted, formatted first.
        let mut lookahead: Option<(u32, u64, Event)> =
            buffered.drain(..).next().and_then(|timed| {
                let choice = timed.choice;
                let (_, ev) = timed.event.and_then(|ev| Event::from_wire(ev, None).ok())?;
                Some((choice, timed.at_ns, ev))
            });
        loop {
            if !conns.is_live(conn_id) {
                choices.cancel();
                return;
            }
            // Check whether a daemon `exec` requested a clean boundary before pulling more events.
            if let Ok(reply_tx) = pause_rx.try_recv() {
                let pending = lookahead
                    .take()
                    .map(|(choice, at_ns, ev)| timed(choice, at_ns, ev))
                    .into_iter()
                    .collect();
                let _ = reply_tx.send(build_snapshot(&mut choices, session, pending));
                return;
            }
            let (choice, at_ns, ev) = match lookahead.take() {
                Some(next) => next,
                None => match next_event(
                    &mut choices,
                    &mut pause_rx,
                    head_deadline,
                    keep_alive.filter(|_| wrote),
                    &mut abandoned,
                )
                .await
                {
                    NextEvent::Event(Some((choice, ev))) => (choice, clock::now_unix_nanos(), ev),
                    NextEvent::Idle => {
                        // No event to format: the engine formats the handler's keep-alive.
                        let op = crate::engine::client::EngineOp::FormatEvents {
                            session,
                            events: Vec::new(),
                        };
                        let Some(formatted) =
                            send_format(&leader, &recorder, &conns, conn_id, op, trace).await
                        else {
                            choices.cancel();
                            conns.close_connection(conn_id);
                            recorder.requests().ended(true);
                            return;
                        };
                        session = formatted.session;
                        if !formatted.live {
                            choices.cancel();
                            return;
                        }
                        continue;
                    }
                    NextEvent::Event(None) => return,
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
                },
            };
            // A batch is the events of one step of one choice, as the engine produced them
            // together: its tokens with their scores, and a terminal that follows them. The
            // handler formats it as one event of the stream, and a stop string or an
            // acknowledgement concerns that choice.
            let mut batch = vec![(at_ns, ev)];
            while let Some(next_ev) = choices.same_step(choice) {
                batch.push((clock::now_unix_nanos(), next_ev));
            }
            let wire_events: Vec<wire::TimedEvent> = batch
                .into_iter()
                .map(|(at_ns, ev)| timed(choice, at_ns, ev))
                .collect();
            let op = crate::engine::client::EngineOp::FormatEvents {
                session,
                events: wire_events,
            };
            let Some(formatted) = send_format(&leader, &recorder, &conns, conn_id, op, trace).await
            else {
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
            return;
        }
        let op = crate::engine::client::EngineOp::FormatEvents {
            session,
            events: collected,
        };
        let body = artifact.as_ref().map(|media| media.bytes());
        if let Some(formatted) =
            send_format_with(&leader, &recorder, &conns, conn_id, op, body, trace).await
        {
            recorder.requests().ended(formatted.failed);
            if formatted.live {
                conns.response_ended(conn_id);
            }
        } else {
            conns.close_connection(conn_id);
            recorder.requests().ended(true);
        }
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

    use tokio::io::AsyncReadExt as _;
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
            replica: 0,
            engine_request: 7,
            consumed: 3,
            record: None,
            continuity: Default::default(),
            session: b"session".to_vec(),
            streamed: true,
            return_logprobs: false,
            buffered_events: Vec::new(),
            choices: Vec::new(),
        }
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

    /// Every response whose request bytes were committed is accounted for at an exec's pause:
    /// one that hands itself over is in the handover, and one that reaches no clean boundary
    /// within the grace is stopped and ended with an error response, never left without one.
    #[tokio::test]
    async fn a_response_that_does_not_pause_is_ended_with_an_error() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (slow, mut slow_client) = connection(&conns, &shutdown);
        let (quick, _quick_client) = connection(&conns, &shutdown);

        // Its response waits on something that never ends (a submission or a formatting
        // call), never reaching a boundary at which it reads the pause.
        assert!(
            streams.spawn(slow, false, None, |pause, permit| async move {
                let _held = (pause, permit);
                std::future::pending::<()>().await;
            })
        );
        assert!(streams.spawn(quick, true, None, move |pause, permit| {
            checkpointing(quick, pause, permit)
        }));
        let handed = streams.pause_all(&conns).await;

        assert_eq!(handed.len(), 1);
        assert_eq!(handed[0].conn_id, quick);
        let mut response = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(5),
            slow_client.read_to_end(&mut response),
        )
        .await
        .expect("the stopped response's connection closes")
        .unwrap();
        let response = String::from_utf8_lossy(&response);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "{response}"
        );
        assert!(!conns.is_live(slow));
        assert!(conns.is_live(quick));
        shutdown.cancel();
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

        assert!(streams.spawn(id, true, None, move |pause, permit| {
            checkpointing(id, pause, permit)
        }));
        let handed = streams.pause_all(&conns).await;
        assert_eq!(handed.len(), 1);
        assert!(!streams.spawn(id, true, None, |_pause, _permit| async {}));

        streams.resume_paused(handed);
        assert_eq!(*service::lock(&resumed), vec![id]);
        assert!(streams.spawn(id, true, None, |_pause, _permit| async {}));
        shutdown.cancel();
    }

    /// Regression test: if `pause_all` freezes `ActiveStreams::entries` after `spawn`'s initial
    /// check and before registration, dropping the unspawned future (which owns `StreamPermit`)
    /// must not re-acquire `self.entries` under the same lock or leak the in-flight permit.
    #[tokio::test]
    async fn spawn_racing_with_pause_all_releases_permit_without_deadlock() {
        let shutdown = CancellationToken::new();
        let conns = ConnectionManager::new(64 * 1024);
        let streams = Arc::new(ActiveStreams::default());
        let (id, _client) = connection(&conns, &shutdown);

        let permit = streams.try_admit(1).expect("admit one compute slot");
        assert_eq!(streams.count(), 1);

        let racing_streams = Arc::clone(&streams);
        let spawned = streams.spawn(id, false, Some(permit), move |_pause, held_permit| {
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
        shutdown.cancel();
    }
}
