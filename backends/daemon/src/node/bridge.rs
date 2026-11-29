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

use evoserve_core::connections::ConnId;
use tokio::time::error::Elapsed;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use super::handoff::StreamHandoff;
use super::responses::{
    ActiveStreams, Response, Resume, drive_compute_request, drive_subscription, end_unfinished,
    refuse_compute, response_head_deadline, resume_compute_request, serve_job,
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
    /// Where the responses the bridge starts are registered, so that an exec's pause reaches
    /// them.
    streams: Arc<ActiveStreams>,
    /// The compute responses in flight, bounded by `server_config.max_concurrent_requests`.
    in_flight: Arc<InFlightTracker>,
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
    /// When the request's response head is due (`server_config.request_timeout`, counted from
    /// its arrival): the acceptance, a retry on a replacement engine and the compute after it all
    /// spend this one deadline. The admin socket's requests have none.
    deadline: Option<tokio::time::Instant>,
    /// The trace id the daemon gave the request the bytes may complete, which the engine's
    /// handling of them and every request it lowers name (`docs/profiling.md`).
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
        in_flight: Arc<InFlightTracker>,
        dialed: CancellationToken,
        media: Arc<crate::media::Connector>,
    ) -> Arc<Self> {
        Arc::new(Self {
            leader,
            recorder,
            connections: Arc::downgrade(connections),
            streams,
            in_flight,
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
        let in_flight = Arc::clone(&self.in_flight);
        Arc::new(move |streams: &Arc<ActiveStreams>, stream: StreamHandoff| {
            // The node's connections outlive every deployment it serves, and this resumption is
            // installed only while one serves.
            let Some(conns) = connections.upgrade() else {
                return;
            };
            let (conn_id, streamed) = (stream.conn_id, stream.streamed);
            let response_conns = Arc::clone(&conns);
            let leader = Arc::clone(&leader);
            let unfinished = recorder.clone();
            let recorder = recorder.clone();
            let permit = in_flight.acquire_unbounded();
            let request_timeout = leader.server_config().request_timeout;
            let started = streams.spawn(conn_id, streamed, |pause, registration| {
                let response = Response {
                    conn_id,
                    leader,
                    recorder,
                    conns: response_conns,
                    pause,
                    registration,
                };
                resume_compute_request(response, stream, permit, request_timeout)
            });
            if !started {
                end_unfinished(&conns, conn_id, streamed);
                unfinished.requests().ended(true);
            }
        })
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

        let mut changes = self.leader.status_changes();
        let leader = Arc::downgrade(&self.leader);
        let connections = Weak::clone(&self.connections);
        let mut previous = live_clients(&self.leader);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    () = stop.cancelled() => break,
                    () = changes.changed() => {}
                }
                let (Some(leader), Some(connections)) = (leader.upgrade(), connections.upgrade())
                else {
                    break;
                };

                let current = live_clients(&leader);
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
                previous = current;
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

        // No engine serves now (between two epochs, or while a crashed engine is replaced): the
        // node answers by itself.
        let Some(client) = self.serving_client(None) else {
            return service_unavailable(&self.connections, conn_id, &bytes);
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
                response: http_error_response(
                    504,
                    "Gateway Timeout",
                    "request_timeout",
                    "Request timed out before response head was sent",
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
                    return self
                        .reply_elsewhere(
                            &call, &server, conns, slots, consumed, response, task, reply_to,
                            arrived,
                        )
                        .await;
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
                    response: http_error_response(
                        500,
                        "Internal Server Error",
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
                        response: http_error_response(
                            500,
                            "Internal Server Error",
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

        // An engine of an interface before `proto::METRICS` reads the exported series of a
        // `/metrics` request with the request.
        let stats_json = match target.interface() {
            Some(version)
                if version < proto::METRICS && request_path_prefix(&input) == Some("/metrics") =>
            {
                self.recorder.store().prometheus_snapshot_json()
            }
            _ => Vec::new(),
        };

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
            stats_json,
            slots,
            is_admin: call.admin,
            api_key: call.api_key.clone(),
            max_request_body: call.max_request_body,
            max_request_head: call.max_request_head,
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

        let max_in_flight = server.max_concurrent_requests.map_or(usize::MAX, |limit| {
            usize::try_from(limit.get()).unwrap_or(usize::MAX)
        });
        let Some(permit) = self.in_flight.try_acquire(max_in_flight) else {
            self.recorder.requests().ended(true);
            return ByteDecision::Commit {
                consumed,
                response: http_error_response(
                    503,
                    "Service Unavailable",
                    "server_overloaded",
                    "Too many concurrent requests",
                    Some(server.retry_after.as_secs().max(1)),
                    false,
                ),
                close_after: false,
            };
        };

        // Each choice's route, from the slots `HandleBytes` stated.
        let target = |slot: Option<u32>| slot.and_then(|index| slots.get(index as usize).copied());
        let routes = std::iter::once((task.prefill_slot, task.decode_slot))
            .chain(
                task.choices
                    .iter()
                    .map(|choice| (choice.prefill_slot, choice.decode_slot)),
            )
            .map(|(prefill, decode)| (target(prefill), target(decode)))
            .collect();
        let Some(conns) = conns else {
            return ByteDecision::NeedMore;
        };
        let request_timeout = server.request_timeout;
        self.stream(
            conns,
            conn_id,
            task.streamed,
            true,
            consumed,
            response,
            move |response| {
                drive_compute_request(response, task, routes, permit, request_timeout, arrived)
            },
        )
    }

    /// The decision on a compute request whose response the handler delivers elsewhere
    /// (`ComputeTask::reply_to`). The daemon dials `reply_to.address`, admitted by the live
    /// `server_config.egress`, and writes `reply_to.preamble` there; then it commits the
    /// request's `consumed` bytes with `ack` (the handler's first response) and leaves the
    /// request's connection free for its next request, while the response is computed and
    /// written to the dialed connection, which closes once it finished (`response_ended`).
    ///
    /// A dial that fails closes the request's connection with nothing written: the client learns
    /// at once that the request was not taken, where an acknowledgement would leave it waiting
    /// for a response that never comes. Beyond `server_config.max_concurrent_requests` the
    /// response is the handler's refusal (`Rejected` of kind `Overloaded`), written where it is
    /// delivered.
    #[expect(
        clippy::too_many_arguments,
        reason = "a request's call, its decision's inputs and where its response goes"
    )]
    async fn reply_elsewhere(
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
        let dialed = match conns
            .dial(
                &reply_to.address,
                &server.egress,
                REPLY_DIAL_TIMEOUT,
                self.dialed.clone(),
            )
            .await
        {
            Ok(dialed) => dialed,
            Err(error) => {
                warn!(
                    conn_id = call.conn_id,
                    address = reply_to.address,
                    %error,
                    "a response delivered elsewhere could not be dialed; the request is not taken"
                );
                self.unanswered(call);
                return ByteDecision::Close {
                    response: Vec::new(),
                };
            }
        };
        if let Err(error) = conns.send(dialed, reply_to.preamble) {
            warn!(conn_id = call.conn_id, %error, "a response's preamble was not written");
            conns.close_connection(dialed);
            self.unanswered(call);
            return ByteDecision::Close {
                response: Vec::new(),
            };
        }

        let max_in_flight = server.max_concurrent_requests.map_or(usize::MAX, |limit| {
            usize::try_from(limit.get()).unwrap_or(usize::MAX)
        });
        let permit = self.in_flight.try_acquire(max_in_flight);
        let target = |slot: Option<u32>| slot.and_then(|index| slots.get(index as usize).copied());
        let routes = std::iter::once((task.prefill_slot, task.decode_slot))
            .chain(
                task.choices
                    .iter()
                    .map(|choice| (choice.prefill_slot, choice.decode_slot)),
            )
            .map(|(prefill, decode)| (target(prefill), target(decode)))
            .collect();
        let (leader, recorder) = (Arc::clone(&self.leader), self.recorder.clone());
        let response_conns = Arc::clone(&conns);
        let request_timeout = server.request_timeout;
        let started = self
            .streams
            .spawn(dialed, task.streamed, |pause, registration| {
                let response = Response {
                    conn_id: dialed,
                    leader,
                    recorder,
                    conns: response_conns,
                    pause,
                    registration,
                };
                async move {
                    match permit {
                        Some(permit) => {
                            drive_compute_request(
                                response,
                                task,
                                routes,
                                permit,
                                request_timeout,
                                arrived,
                            )
                            .await;
                        }
                        None => {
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
                    }
                }
            });
        if !started {
            // An exec's pause keeps the response from starting: it ends at once.
            conns.close_connection(dialed);
            self.unanswered(call);
            return ByteDecision::Close {
                response: Vec::new(),
            };
        }
        ByteDecision::Commit {
            consumed,
            response: ack,
            close_after: false,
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
            let started = streams.spawn(conn_id, streamed, |pause, registration| {
                response(Response {
                    conn_id,
                    leader,
                    recorder,
                    conns: response_conns,
                    pause,
                    registration,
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
const REPLY_DIAL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Unconditional in-flight compute-task tracker enforcing optional concurrency limits and
/// signalling graceful shutdown once all active responder tasks finish.
#[derive(Default)]
pub(super) struct InFlightTracker {
    count: std::sync::atomic::AtomicUsize,
    drained: tokio::sync::Notify,
}

impl InFlightTracker {
    pub(super) fn count(&self) -> usize {
        self.count.load(std::sync::atomic::Ordering::Acquire)
    }

    fn try_acquire(self: &Arc<Self>, limit: usize) -> Option<InFlightGuard> {
        let mut current = self.count.load(std::sync::atomic::Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match self.count.compare_exchange_weak(
                current,
                current + 1,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => return Some(InFlightGuard(Arc::clone(self))),
                Err(observed) => current = observed,
            }
        }
    }

    pub(super) fn acquire_unbounded(self: &Arc<Self>) -> InFlightGuard {
        self.count.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        InFlightGuard(Arc::clone(self))
    }

    pub(super) async fn drained(&self) {
        loop {
            let notified = self.drained.notified();
            if self.count() == 0 {
                return;
            }
            notified.await;
        }
    }
}

pub(super) struct InFlightGuard(Arc<InFlightTracker>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self
            .0
            .count
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            self.0.drained.notify_waiters();
        }
    }
}

/// Extracts the HTTP request target path from the first line when complete enough to inspect
/// routing hints without parsing headers or body in the daemon.
fn request_path_prefix(bytes: &[u8]) -> Option<&str> {
    let line_end = bytes
        .iter()
        .position(|&b| b == b'\r' || b == b'\n')
        .unwrap_or(bytes.len().min(256));
    let line = std::str::from_utf8(&bytes[..line_end]).ok()?;
    let mut parts = line.split(' ');
    let _method = parts.next()?;
    let target = parts.next()?;
    if !target.starts_with('/') {
        return None;
    }
    Some(target.split_once('?').map_or(target, |(path, _)| path))
}

/// The `Retry-After` delay-seconds (RFC 9110, section 10.2.3) of the node's own `503`: how soon a
/// client asks again while no engine of the deployment serves, an engine's start or the switch
/// between two epochs being seconds away.
const RETRY_AFTER: u64 = 1;

/// The node's own answer to `bytes`, the unread bytes of connection `conn_id` of `connections`,
/// while no engine of its deployment serves them: as the deployment comes up, between two epochs
/// and as it comes down.
///
/// Every response comes from a package of the deployment (the client API's from its protocol
/// packages, `/admin/query`'s from its query package, `sql-query`), which only a serving engine
/// runs, so a request is answered at once, once its head arrived, with `503 Service Unavailable`
/// (RFC 9110, section 15.6.4) and a `Retry-After` of [`RETRY_AFTER`]: on the admin socket with an
/// error naming the reason, on the client listener with the error code `no_deployment`. Its
/// connection then closes, which leaves the daemon no request body to frame. Until the head
/// arrived the bytes stay unread.
pub(super) fn service_unavailable(
    connections: &std::sync::Weak<ConnectionManager>,
    conn_id: evoserve_core::connections::ConnId,
    bytes: &[u8],
) -> ByteDecision {
    let Some(head) = bytes.windows(4).position(|window| window == b"\r\n\r\n") else {
        return ByteDecision::NeedMore;
    };
    let admin = connections
        .upgrade()
        .and_then(|connections| connections.listener_of(conn_id))
        == Some(crate::connections::ADMIN_LISTENER);

    let (code, message) = if admin {
        let message = match request_path_prefix(bytes) {
            Some("/admin/query") => "the deployment's query package (sql-query) is not serving: \
                                     no engine of the deployment serves now"
                .to_owned(),
            Some(path) => {
                format!("no engine of the deployment serves now, so no package answers {path}")
            }
            None => "no engine of the deployment serves now".to_owned(),
        };
        ("service_unavailable", message)
    } else {
        (
            "no_deployment",
            "no deployment serves this node now: no engine of the deployment serves".to_owned(),
        )
    };
    ByteDecision::Commit {
        consumed: head + 4,
        response: http_error_response(
            503,
            "Service Unavailable",
            code,
            &message,
            Some(RETRY_AFTER),
            true,
        ),
        close_after: true,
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
