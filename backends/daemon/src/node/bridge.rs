//! The socket bridge: the consumer of the client and admin connections' bytes while a
//! deployment serves.
//!
//! The daemon parses no protocol and runs no package code. Each handler call of the connections
//! machine hands a connection's unread bytes to a serving engine (`EngineOp::HandleBytes`), whose
//! protocol handler frames the request and answers what to do with it: wait for more bytes,
//! answer and commit them, or start a response the daemon drives (a compute request routed
//! through `Leader::submit_routed`, a subscription to the observation store's events, or an
//! operation on the job records; `super::responses`). The bridge holds no state of a request
//! beyond the call: the bytes stay unread in the machine until the handler commits them, so a
//! call that an engine's end interrupts is made again, with the same bytes, on the engine that
//! replaces it.

use std::sync::{Arc, Weak};
use std::time::SystemTime;

use hlse_core::connections::ConnId;
use tokio::time::error::Elapsed;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use super::checkpoint::StreamSnapshot;
use super::responses::{
    ActiveStreams, Response, Resume, StreamPermit, drive_compute_request, drive_subscription,
    end_unfinished, refuse_compute, response_head_deadline, resume_compute_request, serve_job,
    take_over_compute_request,
};
use crate::config::ServerConfig;
use crate::connections::{ADMIN_LISTENER, ByteDecision, ConnectionManager, Consumer, StreamStart};
use crate::engine::client::{EngineClient, EngineOp, EngineReply};
use crate::leader::Leader;
use crate::observation::record::Recorder;

/// The consumer of a serving deployment's connections ([`Bridge::consumer`]).
pub(super) struct Bridge {
    leader: Arc<Leader>,
    recorder: Recorder,
    /// Weak: the connections own their consumer, and so this bridge.
    connections: Weak<ConnectionManager>,
    /// Where the responses the bridge starts are registered (so an exec's pause reaches them) and
    /// where in-flight compute admissions are bounded by `server_config.max_concurrent_requests`.
    streams: Arc<ActiveStreams>,
    /// What ends the connections the bridge dials to deliver a response elsewhere
    /// (`ComputeTask::reply_to`): the deployment's outbound connections' token.
    dialed: CancellationToken,
    /// What resolves the media the deployment's video requests name by URL (`media_config`).
    media: Arc<crate::media::Connector>,
}

/// What every handler call of one request states, whichever engine takes it.
struct Call {
    conn_id: ConnId,
    /// Whether the connection is the admin listener's.
    admin: bool,
    api_key: Option<String>,
    max_request_body: u64,
    max_request_head: u64,
    /// The longest client `X-Request-Id` the request's handler reads
    /// (`server_config.max_request_id`).
    max_request_id: u64,
    /// Whether every response head states the ID the request runs under
    /// (`server_config.request_id_headers`).
    request_id_headers: bool,
    /// When the request's response head is due (`server_config.request_timeout`, counted from
    /// its arrival): the acceptance, a retry on a replacement engine and the compute after it all
    /// spend this one deadline. The admin socket's requests have none.
    deadline: Option<tokio::time::Instant>,
    /// The trace id the daemon gave the request the bytes may complete, which the engine's
    /// handling of them and every request it lowers name (`service::span`).
    trace: u64,
}

/// A handler's answer to a framed request (`EngineReply::HandledBytes` without `need_more`): it
/// consumed `consumed` bytes and answers with `response` (closing the connection after it when
/// `close_after`), or names a response the daemon drives with it.
struct Handled {
    consumed: usize,
    response: Vec<u8>,
    close_after: bool,
    compute: Option<proto::request::wire::ComputeTask>,
    subscription: Option<proto::request::wire::Subscription>,
    job: Option<proto::request::wire::JobRequest>,
}

/// What a handler call answered: the `(replica, scheduler)` coordinates of the routing slots it
/// was handed, by slot index, and the engine's reply, or the deadline's elapse.
type Accepted = (
    Vec<(u32, u32)>,
    Result<Result<EngineReply, String>, Elapsed>,
);

impl Bridge {
    pub(super) fn new(
        leader: Arc<Leader>,
        recorder: Recorder,
        connections: &Arc<ConnectionManager>,
        streams: Arc<ActiveStreams>,
        dialed: CancellationToken,
        media: Arc<crate::media::Connector>,
    ) -> Arc<Self> {
        if let Some(responses) = leader
            .replicas()
            .into_iter()
            .filter_map(|replica| replica.client())
            .find_map(|client| client.host_responses())
        {
            connections.set_host_responses(responses);
        }
        Arc::new(Self {
            leader,
            recorder,
            connections: Arc::downgrade(connections),
            streams,
            dialed,
            media,
        })
    }

    /// The connections' consumer that hands every handler call to [`Self::handle`].
    pub(super) fn consumer(self: &Arc<Self>) -> Consumer {
        let bridge = Arc::clone(self);
        Consumer::Async(Arc::new(move |conn_id, _generation, bytes| {
            let bridge = Arc::clone(&bridge);
            Box::pin(async move { bridge.handle(conn_id, bytes).await })
        }))
    }

    /// What resumes, in this image, a compute response an exec handed over: as an accepted
    /// response is, registered so that the next exec's pause reaches it, and counted among the
    /// responses in flight past any concurrency limit, since its request was admitted already.
    pub(super) fn resume(&self) -> Resume {
        let leader = Arc::clone(&self.leader);
        let recorder = self.recorder.clone();
        let connections = Weak::clone(&self.connections);
        Arc::new(
            move |streams: &Arc<ActiveStreams>, stream: StreamSnapshot| {
                // The node's connections outlive every deployment it serves, and this resumption is
                // installed only while one serves.
                let Some(conns) = connections.upgrade() else {
                    return;
                };
                let (conn_id, streamed) = (stream.conn_id, stream.streamed);
                // The takeovers go out here, before the response's task starts: a response that
                // does not start cancels the streams it took over as they drop.
                let adopted = match take_over_compute_request(&leader, &recorder, stream) {
                    Ok(adopted) => adopted,
                    Err(error) => {
                        warn!(conn_id, %error, "taking over in-flight compute stream after exec failed");
                        conns.close_connection(conn_id);
                        recorder.requests().ended(true);
                        return;
                    }
                };
                let response_conns = Arc::clone(&conns);
                let leader = Arc::clone(&leader);
                let unfinished = recorder.clone();
                let recorder = recorder.clone();
                let permit = streams.admit_unbounded();
                let request_timeout = leader.server_config().request_timeout;
                let started = streams.spawn(Some(permit), |pause, permit| {
                    let response = Response {
                        conn_id,
                        leader,
                        recorder,
                        conns: response_conns,
                        pause,
                        permit,
                    };
                    resume_compute_request(response, adopted, request_timeout)
                });
                if !started {
                    end_unfinished(&conns, conn_id, streamed);
                    unfinished.requests().ended(true);
                }
            },
        )
    }

    /// Follows the engines that serve the deployment until `stop`, and moves the connections
    /// machine to the next engine generation when they change (`ConnectionManager::
    /// restart_engine`); when only an engine arrived beside the serving ones, the connections
    /// whose bytes wait are driven again (`drive_pending`).
    ///
    /// The machine's engine generation is the set of serving engine processes: a process that
    /// left ends it (its handler calls and the responses it formatted are refused from then on),
    /// and the processes serving then start the next. While none serves, the bridge answers by
    /// itself ([`service_unavailable`]) under a generation of its own, which the first process
    /// that serves again ends: a call the bridge answered meanwhile, one that left a client's
    /// request unread among them, is refused, and its bytes are handed to the engine.
    pub(super) fn follow_engines(&self, stop: CancellationToken) -> tokio::task::JoinHandle<()> {
        fn live_clients(leader: &Leader) -> Vec<Weak<EngineClient>> {
            leader
                .replicas()
                .into_iter()
                .filter_map(|replica| replica.client())
                .filter(|client| client.is_alive())
                .map(|client| Arc::downgrade(&client))
                .collect()
        }

        fn response_watchers(
            clients: &[Weak<EngineClient>],
        ) -> Vec<tokio::sync::watch::Receiver<Option<Arc<hlse::handler::HostResponses>>>> {
            clients
                .iter()
                .filter_map(Weak::upgrade)
                .map(|client| {
                    let mut rx = client.host_responses_changes();
                    let _ = rx.borrow_and_update();
                    rx
                })
                .collect()
        }

        async fn wait_any_response_change(
            watchers: &mut [tokio::sync::watch::Receiver<
                Option<Arc<hlse::handler::HostResponses>>,
            >],
        ) -> (usize, bool) {
            if watchers.is_empty() {
                std::future::pending::<(usize, bool)>().await
            } else {
                let futs = watchers
                    .iter_mut()
                    .map(|rx| Box::pin(async move { rx.changed().await.is_ok() }));
                let (ok, index, _) = futures::future::select_all(futs).await;
                (index, ok)
            }
        }

        let mut changes = self.leader.status_changes();
        let leader = Arc::downgrade(&self.leader);
        let connections = Weak::clone(&self.connections);
        let mut previous = live_clients(&self.leader);
        let mut watchers = response_watchers(&previous);
        tokio::spawn(async move {
            loop {
                enum Wake {
                    Status,
                    Responses(usize, bool),
                }
                let wake = tokio::select! {
                    () = stop.cancelled() => break,
                    () = changes.changed() => Wake::Status,
                    (idx, ok) = wait_any_response_change(&mut watchers) => Wake::Responses(idx, ok),
                };
                let (Some(leader), Some(connections)) = (leader.upgrade(), connections.upgrade())
                else {
                    break;
                };

                match wake {
                    Wake::Responses(idx, ok) => {
                        if ok {
                            if let Some(responses) = watchers
                                .get_mut(idx)
                                .and_then(|rx| rx.borrow_and_update().clone())
                            {
                                connections.set_host_responses(responses);
                            }
                        } else if idx < watchers.len() {
                            watchers.swap_remove(idx);
                        }
                    }
                    Wake::Status => {
                        let current = live_clients(&leader);
                        if let Some(responses) = current
                            .iter()
                            .filter_map(Weak::upgrade)
                            .find_map(|client| client.host_responses())
                        {
                            connections.set_host_responses(responses);
                        }
                        let had_serving = !previous.is_empty();
                        let departed = previous
                            .iter()
                            .any(|old| !current.iter().any(|now| old.ptr_eq(now)));
                        let arrived = current
                            .iter()
                            .any(|now| !previous.iter().any(|old| old.ptr_eq(now)));
                        if departed || (arrived && !had_serving) {
                            connections.restart_engine();
                        } else if arrived {
                            connections.drive_pending();
                        }
                        if departed || arrived {
                            watchers = response_watchers(&current);
                        }
                        previous = current;
                    }
                }
            }
        })
    }

    /// Counts a request of `call` its handler failed to answer (it timed out, or the engine's
    /// call failed or answered otherwise) as a failed inference request when it arrived on the
    /// client listener: what it asked is unknown, and the API failed it. The admin listener's
    /// requests are never inference requests.
    fn unanswered(&self, call: &Call) {
        if !call.admin {
            self.recorder.requests().ended(true);
        }
    }

    fn host_responses(&self) -> Arc<hlse::handler::HostResponses> {
        self.connections
            .upgrade()
            .map(|conns| conns.host_responses())
            .unwrap_or_else(|| Arc::new(hlse::handler::HostResponses::default()))
    }

    /// Decides what happens to `bytes`, the unread bytes of connection `conn_id`.
    async fn handle(&self, conn_id: ConnId, bytes: Vec<u8>) -> ByteDecision {
        // When the request arrived, as the `request` events of the engine requests it lowers to
        // state it (`record::Request`).
        let arrived = SystemTime::now();
        // Every request is traced: the bytes of each handler call are given a trace id, which a
        // call that completes no request leaves unused, and the request they complete is received
        // from this call on (`receive`, nanoseconds of the host's `CLOCK_REALTIME`).
        let trace = crate::observation::spans::next_trace();
        let received = service::span::now();

        // No engine serves now (while a crashed engine is replaced, or after a rollback could not
        // start the previous epoch again; an epoch update moves the hold from one epoch's engine
        // to the next directly, so its switch leaves no such interval): the node answers by itself.
        let Some(client) = self.serving_client(None) else {
            let closed = self.leader.closed_reason();
            return service_unavailable(&self.connections, conn_id, &bytes, closed.as_deref());
        };
        let conns = self.connections.upgrade();
        let admin =
            conns.as_ref().and_then(|conns| conns.listener_of(conn_id)) == Some(ADMIN_LISTENER);

        // The unread buffer holds the largest request any route takes (a video submission's
        // media allowance included); the engine's HTTP framing holds each route to its own limit.
        let server = self.leader.server_config();
        if let Some(conns) = &conns {
            conns.set_max_buffer_bytes(proto::config::request_buffer_bytes(
                &server,
                &self.leader.media_config(),
            ));
        }

        let call = Call {
            conn_id,
            admin,
            api_key: server.api_key.clone(),
            max_request_body: u64::try_from(server.max_request_body).unwrap_or(u64::MAX),
            max_request_head: u64::try_from(server.max_request_head).unwrap_or(u64::MAX),
            max_request_id: u64::try_from(server.max_request_id).unwrap_or(u64::MAX),
            request_id_headers: server.request_id_headers,
            deadline: (!admin)
                .then(|| response_head_deadline(arrived, server.request_timeout))
                .flatten(),
            trace,
        };
        let Some((client, (slots, reply))) =
            self.accept(&call, client, bytes, conns.as_ref()).await
        else {
            // The engine was replaced before the bytes could be handed again, and none are
            // unread now: the next read calls the handler again.
            return ByteDecision::NeedMore;
        };
        let Ok(reply) = reply else {
            warn!(conn_id, "HandleBytes timed out before response head");
            self.unanswered(&call);
            return ByteDecision::Close {
                response: self.host_responses().format_error(
                    504,
                    "request_timeout",
                    super::responses::HEAD_TIMEOUT_MESSAGE,
                    None,
                    true,
                ),
            };
        };
        // The bytes framed a request: its receipt ends with its handler's answer.
        if let Ok(EngineReply::HandledBytes {
            need_more: false, ..
        }) = &reply
        {
            service::span::interval(
                service::span::Stage::Receive,
                trace,
                received,
                service::span::now(),
            );
        }
        match reply {
            Ok(EngineReply::HandledBytes {
                need_more: true,
                need_bytes,
                ..
            }) => match need_bytes {
                0 => ByteDecision::NeedMore,
                total => ByteDecision::NeedBytes { total },
            },
            Ok(EngineReply::HandledBytes {
                need_more: false,
                need_bytes: _,
                consumed,
                response,
                close_after,
                compute,
                subscription,
                job,
            }) => {
                if let Some(task) = compute.as_ref()
                    && let Some(reply_to) = task.reply_to.clone()
                    && let Some(task) = compute
                {
                    return self.reply_elsewhere(
                        &call, &server, conns, slots, consumed, response, task, reply_to, arrived,
                    );
                }
                let handled = Handled {
                    consumed,
                    response,
                    close_after,
                    compute,
                    subscription,
                    job: job.map(|job| *job),
                };
                self.decide(&call, &server, conns, slots, handled, arrived)
            }
            Ok(other) => {
                warn!(?other, conn_id, "unexpected engine reply to HandleBytes");
                self.unanswered(&call);
                ByteDecision::Close {
                    response: self.host_responses().format_error(
                        500,
                        "internal_error",
                        "Unexpected engine response",
                        None,
                        true,
                    ),
                }
            }
            Err(error) => {
                warn!(%error, conn_id, "engine HandleBytes failed");
                // An engine that ended or stopped serving during the call leaves the bytes
                // unread, for the engine that replaces it.
                let engine_lost = !client.is_alive()
                    || !self
                        .serving_client(None)
                        .is_some_and(|current| Arc::ptr_eq(&current, &client));
                if engine_lost {
                    ByteDecision::NeedMore
                } else {
                    self.unanswered(&call);
                    ByteDecision::Close {
                        response: self.host_responses().format_error(
                            500,
                            "internal_error",
                            &error,
                            None,
                            true,
                        ),
                    }
                }
            }
        }
    }

    /// A live engine of the deployment that serves now, other than `except`.
    fn serving_client(&self, except: Option<&Arc<EngineClient>>) -> Option<Arc<EngineClient>> {
        self.leader.any_client().filter(|candidate| {
            candidate.is_alive() && except.is_none_or(|except| !Arc::ptr_eq(candidate, except))
        })
    }

    /// Hands `bytes` to the handler of `client`, and hands the connection's unread bytes again to
    /// the engine that replaces it when it is replaced during the call or its call fails while a
    /// replacement serves: the bytes stay unread until a handler commits them, so the happy path
    /// clones none. Returns the engine that answered and what it answered; `None` when a
    /// replacement came and no bytes are unread to hand it.
    async fn accept(
        &self,
        call: &Call,
        client: Arc<EngineClient>,
        bytes: Vec<u8>,
        conns: Option<&Arc<ConnectionManager>>,
    ) -> Option<(Arc<EngineClient>, Accepted)> {
        let unread = || {
            conns
                .map(|conns| conns.unread_bytes(call.conn_id))
                .filter(|unread| !unread.is_empty())
        };

        let replaced = {
            let mut status_changes = self.leader.status_changes();
            let watched = Arc::clone(&client);
            async move {
                loop {
                    if let Some(replacement) = self.serving_client(Some(&watched)) {
                        return replacement;
                    }
                    status_changes.changed().await;
                }
            }
        };
        let mut client = client;
        let mut accepted = tokio::select! {
            accepted = self.hand(call, &client, bytes) => accepted,
            replacement = replaced => {
                let retry = unread()?;
                client = replacement;
                self.hand(call, &client, retry).await
            }
        };

        // The engine ended or switched during the call and a replacement already serves: the
        // bytes, still uncommitted, are handed to it once.
        if let (_, Ok(Err(_))) = &accepted
            && let Some(replacement) = self.serving_client(Some(&client))
            && let Some(retry) = unread()
        {
            client = replacement;
            accepted = self.hand(call, &client, retry).await;
        }
        Some((client, accepted))
    }

    /// One handler call of `target` on `input`, bounded by the request's deadline.
    ///
    /// The handler of every request is handed the same inputs, whatever its target: the served
    /// model's and adapters' names, the deployment's capabilities and its routing slots. It reads
    /// the observation store's tables it needs through cursors (`fetch_session`), the ones its
    /// listener admits.
    async fn hand(&self, call: &Call, target: &EngineClient, input: Vec<u8>) -> Accepted {
        let mut models = vec![self.leader.served_model_name().to_string()];
        models.extend(self.leader.adapter_names());

        let slots = self.leader.routing_slots();
        let coordinates = slots
            .iter()
            .map(|slot| (slot.replica, slot.scheduler))
            .collect();
        let work = target.operate(EngineOp::HandleBytes {
            connection: call.conn_id,
            input,
            models,
            capabilities: self.leader.capabilities(),
            stats_json: Vec::new(),
            slots,
            is_admin: call.admin,
            api_key: call.api_key.clone(),
            max_request_body: call.max_request_body,
            max_request_head: call.max_request_head,
            max_request_id: call.max_request_id,
            request_id_headers: call.request_id_headers,
            trace: call.trace,
            store: Some(self.recorder.store().clone()),
            media: Some(Arc::clone(&self.media)),
        });
        let reply = match call.deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, work).await,
            None => Ok(work.await),
        };
        (coordinates, reply)
    }

    /// The decision a framed request's `HandledBytes` states: an answer of the handler's own, or
    /// a response the daemon drives (a subscription, a job operation, a compute request),
    /// started once the machine committed the request's bytes. `slots` are the coordinates of the
    /// routing slots the handler was handed, which a compute request's and a job's routes name
    /// by index.
    fn decide(
        &self,
        call: &Call,
        server: &ServerConfig,
        conns: Option<Arc<ConnectionManager>>,
        slots: Vec<(u32, u32)>,
        handled: Handled,
        arrived: SystemTime,
    ) -> ByteDecision {
        let conn_id = call.conn_id;
        let Handled {
            consumed,
            response,
            close_after,
            compute,
            subscription,
            job,
        } = handled;

        if let Some(subscription) = subscription {
            let Some(conns) = conns else {
                return ByteDecision::NeedMore;
            };
            return self.stream(
                conns,
                conn_id,
                true,
                false,
                None,
                consumed,
                response,
                move |response| drive_subscription(response, subscription),
            );
        }

        if let Some(job) = job {
            let Some(conns) = conns else {
                return ByteDecision::NeedMore;
            };
            // Only a job's creation is an inference request.
            let creates = matches!(
                job.kind,
                Some(proto::request::wire::job_request::Kind::Create(_))
            );
            return self.stream(
                conns,
                conn_id,
                false,
                creates,
                None,
                consumed,
                Vec::new(),
                move |response| serve_job(response, job, slots),
            );
        }

        let Some(task) = compute else {
            // The handler answered by itself without computing (the metrics, the model list, a
            // client error): no inference request, and not counted.
            return if consumed == 0 && close_after {
                ByteDecision::Close { response }
            } else {
                ByteDecision::Commit {
                    consumed,
                    response,
                    close_after,
                }
            };
        };

        let max_in_flight = max_in_flight_limit(server);
        let Some(permit) = self.streams.try_admit(max_in_flight) else {
            self.recorder.requests().ended(true);
            return ByteDecision::Commit {
                consumed,
                response: self.host_responses().format_error(
                    503,
                    "server_overloaded",
                    "Too many concurrent requests",
                    Some(server.retry_after.as_secs().max(1)),
                    false,
                ),
                close_after: false,
            };
        };

        // Each choice's route, from the slots `HandleBytes` stated.
        let routes = compute_routes(&task, &slots);
        let Some(conns) = conns else {
            return ByteDecision::NeedMore;
        };
        let request_timeout = server.request_timeout;
        self.stream(
            conns,
            conn_id,
            task.streamed,
            true,
            Some(permit),
            consumed,
            response,
            move |response| drive_compute_request(response, task, routes, request_timeout, arrived),
        )
    }

    /// The decision on a compute request whose response the handler delivers elsewhere
    /// (`ComputeTask::reply_to`). Returns [`ByteDecision::Stream`] so no outbound dial, preamble
    /// write, or compute submission occurs until `hlse_core::connections::Connections` commits the
    /// request's `consumed` bytes and issues its [`hlse_core::connections::Delivered`] permit.
    ///
    /// Once committed, the spawned task dials `reply_to.address` (admitted by the live
    /// `server_config.egress`), writes `reply_to.preamble` there, writes `ack` on the request's
    /// connection, resumes any pipelined requests buffered on it, and streams the compute response
    /// to the dialed connection (which closes once finished).
    ///
    /// A dial or preamble write that fails closes the request's connection with nothing written so
    /// the client learns at once that the request was not taken. Beyond
    /// `server_config.max_concurrent_requests` the response is the handler's refusal (`Rejected`
    /// of kind `Overloaded`), written to the dialed connection.
    #[expect(
        clippy::too_many_arguments,
        reason = "a request's call, its decision's inputs and where its response goes"
    )]
    fn reply_elsewhere(
        &self,
        call: &Call,
        server: &ServerConfig,
        conns: Option<Arc<ConnectionManager>>,
        slots: Vec<(u32, u32)>,
        consumed: usize,
        ack: Vec<u8>,
        task: proto::request::wire::ComputeTask,
        reply_to: proto::request::wire::ReplyTo,
        arrived: SystemTime,
    ) -> ByteDecision {
        let Some(conns) = conns else {
            return ByteDecision::NeedMore;
        };
        let request_conn_id = call.conn_id;
        let admin = call.admin;
        let max_in_flight = max_in_flight_limit(server);
        let egress = server.egress.clone();
        let request_timeout = server.request_timeout;
        let routes = compute_routes(&task, &slots);
        let streams = Arc::clone(&self.streams);
        let leader = Arc::clone(&self.leader);
        let recorder = self.recorder.clone();
        let dialed_token = self.dialed.clone();

        // All side effects (egress dial, preamble, ack, compute submission) execute strictly after
        // `Connections` commits the request bytes and hands over its `Delivered` permit.
        let start: StreamStart = Box::new(move |_delivered| {
            let permit = streams.try_admit(max_in_flight);
            let overloaded = permit.is_none();
            let spawn_conns = Arc::clone(&conns);
            let spawn_recorder = recorder.clone();
            let started = streams.spawn(permit, move |mut pause, permit| async move {
                let dial_outcome = tokio::select! {
                    biased;
                    Ok(reply) = &mut pause => {
                        let _ = reply.send(None);
                        spawn_conns.close_connection(request_conn_id);
                        if !admin {
                            spawn_recorder.requests().ended(true);
                        }
                        return;
                    }
                    result = spawn_conns.dial(
                        &reply_to.address,
                        &egress,
                        crate::connections::egress::DIAL_TIMEOUT,
                        dialed_token,
                    ) => result,
                };
                let dialed = match dial_outcome {
                    Ok(dialed) => dialed,
                    Err(error) => {
                        warn!(
                            conn_id = request_conn_id,
                            address = reply_to.address,
                            %error,
                            "a response delivered elsewhere could not be dialed; the request is not taken"
                        );
                        spawn_conns.close_connection(request_conn_id);
                        if !admin {
                            spawn_recorder.requests().ended(true);
                        }
                        return;
                    }
                };
                if let Err(error) = spawn_conns.send(dialed, reply_to.preamble) {
                    warn!(conn_id = request_conn_id, %error, "a response's preamble was not written");
                    spawn_conns.close_connection(dialed);
                    spawn_conns.close_connection(request_conn_id);
                    if !admin {
                        spawn_recorder.requests().ended(true);
                    }
                    return;
                }
                if !ack.is_empty() {
                    spawn_conns.respond_current(request_conn_id, ack);
                }
                // Release the request connection for any pipelined requests immediately.
                spawn_conns.drive_if_pending(request_conn_id);

                let response = Response {
                    conn_id: dialed,
                    leader,
                    recorder: spawn_recorder,
                    conns: spawn_conns,
                    pause,
                    permit,
                };
                if !overloaded {
                    drive_compute_request(response, task, routes, request_timeout, arrived).await;
                } else {
                    let Response {
                        conn_id,
                        leader,
                        recorder,
                        conns,
                        ..
                    } = response;
                    refuse_compute(
                        leader,
                        recorder,
                        conns,
                        conn_id,
                        task.session,
                        proto::request::RejectionKind::Overloaded,
                        "Too many concurrent requests".to_owned(),
                    )
                    .await;
                }
            });
            if !started {
                // An exec's pause keeps the response from starting: end without sending `ack`.
                conns.close_connection(request_conn_id);
                if !admin {
                    recorder.requests().ended(true);
                }
            }
        });
        ByteDecision::Stream {
            consumed,
            initial: Vec::new(),
            start,
        }
    }

    /// A response the daemon drives on `conn_id`: `initial` (its head, when `streamed`) is
    /// written with the commit of `consumed` bytes, and `response` starts only once the machine
    /// committed them. It is registered then, within the handler call an exec waits for before it
    /// pauses the responses, so the pause reaches every response whose bytes were committed; one
    /// an exec's pause keeps from starting is ended at once ([`end_unfinished`]), and counted as
    /// a failed inference request when `inference` states it is one.
    #[expect(
        clippy::too_many_arguments,
        reason = "a response's connection, its commit and the response that follows it"
    )]
    fn stream<F, Fut>(
        &self,
        conns: Arc<ConnectionManager>,
        conn_id: ConnId,
        streamed: bool,
        inference: bool,
        permit: Option<StreamPermit>,
        consumed: usize,
        initial: Vec<u8>,
        response: F,
    ) -> ByteDecision
    where
        F: FnOnce(Response) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let streams = Arc::clone(&self.streams);
        let (leader, recorder) = (Arc::clone(&self.leader), self.recorder.clone());
        let unfinished = self.recorder.clone();
        let start: StreamStart = Box::new(move |_delivered| {
            let response_conns = Arc::clone(&conns);
            let started = streams.spawn(permit, |pause, permit| {
                response(Response {
                    conn_id,
                    leader,
                    recorder,
                    conns: response_conns,
                    pause,
                    permit,
                })
            });
            if !started {
                end_unfinished(&conns, conn_id, streamed);
                if inference {
                    unfinished.requests().ended(true);
                }
            }
        });
        ByteDecision::Stream {
            consumed,
            initial,
            start,
        }
    }
}

/// How long the dial of a response's delivery address may take
/// (`ComputeTask::reply_to`): the peer that sent the request listens for it.
/// Admission limit derived from `server_config.max_concurrent_requests`.
fn max_in_flight_limit(server: &ServerConfig) -> usize {
    server.max_concurrent_requests.map_or(usize::MAX, |limit| {
        usize::try_from(limit.get()).unwrap_or(usize::MAX)
    })
}

type SlotRoute = (Option<(u32, u32)>, Option<(u32, u32)>);

/// Resolves each choice's `(prefill, decode)` routing pair from the slot coordinates reported to
/// the protocol handler.
fn compute_routes(
    task: &proto::request::wire::ComputeTask,
    slots: &[(u32, u32)],
) -> Vec<SlotRoute> {
    let target = |slot: Option<u32>| slot.and_then(|index| slots.get(index as usize).copied());
    std::iter::once((task.prefill_slot, task.decode_slot))
        .chain(
            task.choices
                .iter()
                .map(|choice| (choice.prefill_slot, choice.decode_slot)),
        )
        .map(|(prefill, decode)| (target(prefill), target(decode)))
        .collect()
}

/// The node's own answer to `bytes`, the unread bytes of connection `conn_id` of `connections`,
/// while no engine of its deployment serves them. `closed` is why no engine will serve until
/// the next package ([`Leader::closed_reason`]), which an admin answer states.
///
/// Framing, status codes, retry delay, and per-route messages come strictly from the protocol
/// packages' compiled [`hlse::handler::HostResponses`] stored on `connections`, so the daemon
/// hardcodes no client wire protocol or route paths.
pub(super) fn service_unavailable(
    connections: &std::sync::Weak<ConnectionManager>,
    conn_id: hlse_core::connections::ConnId,
    bytes: &[u8],
    closed: Option<&str>,
) -> ByteDecision {
    let Some(conns) = connections.upgrade() else {
        return ByteDecision::NeedMore;
    };
    let admin = conns.listener_of(conn_id) == Some(crate::connections::ADMIN_LISTENER);
    let responses = conns.host_responses();
    match responses.format_unavailable(bytes, admin, closed) {
        Some((consumed, response)) => ByteDecision::Commit {
            consumed,
            response,
            close_after: true,
        },
        None => ByteDecision::NeedMore,
    }
}
