//! The daemon's service thread: the process interface it serves, on the
//! leader to engines and other nodes' daemons, on every other node to the
//! leader.
//!
//! The leader replies to an engine's request for its own node itself and
//! forwards a request for another node to that node's daemon, tagged with
//! the connection that asked; the reply and the node's exits come back the
//! same way. A member daemon serves the leader's forwarded requests until the
//! leader's connection closes, and then ends its processes.
//!
//! One thread does all of it. It blocks until something it can act on
//! happens: a connection's bytes or close, a listener's pending connection,
//! a supervised process's exit (each process's pidfd turns readable), or the
//! service's waker, which every other thread fires once it passed the thread
//! work (a command, a request, an ended preparation, a stop). No request
//! waits behind another node's, and nothing is observed by a clock.
//!
//! Every connection of the leader's process socket is known by the identity
//! the service gives it when it accepts it, which never changes; what the
//! connection is follows from its hello alone ([`Role`]): an engine's process
//! link, which commands reach by the engine number it states, an engine's
//! request link, or a client of the socket.
//!
//! An exec of the daemon's process stops the thread between two rounds and
//! hands everything it serves to the next image: its listeners and
//! connections as descriptors, with the bytes each received and has not
//! taken, its pending stops, its processes, its storage server and its claim
//! ([`ServiceHandoff`]). The next image's thread goes on from there; no peer
//! sees a connection close.

use std::collections::HashMap;
use std::net::IpAddr;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};

use anyhow::Context as _;
use prost::Message as _;
use proto::process::refusal::Reason;
use proto::process::{
    self, Downstream, Event, Exited, Forwarded, FromMember, HandoverDone, HandoverPart,
    HandoverReply, HandoverStatus, Heartbeat, Hello, Interface, MemberExec, MemberExecCommit,
    MemberExecReply, MemberExecRollback, Node, NodeSpans, NodesKnown, Redirect, Refusal, Released,
    Renewal, Replied, Reply, Request, SourceCopied, Spawned, Stopped, StorageConfigured, ToMember,
    TransfersThrottled, Unnumbered, Unserved, Upstream, UsageReport, Welcome, downstream, event,
    from_member, hello, reply, request, to_member, upstream,
};
use service::{Connection, Listener, SocketHandoff, Waker};

use crate::supervision::claims::{self, ClaimHolder};
use crate::supervision::lease::Lease;
use crate::supervision::supervisor::{Asker, Owner, ProcessesHandoff, Reaped, Supervisor};
use crate::supervision::{Greeting, Start};

/// What the service thread reads its stop from, and the waker every other thread fires once it
/// passed the thread work.
pub(crate) struct Stop {
    pub(crate) requested: Arc<AtomicBool>,
    /// Set to stop for an exec: the thread hands what it serves over
    /// instead of ending its processes.
    pub(crate) handoff: Arc<AtomicBool>,
    /// Fired by a stop, a command or request the daemon sends, and a preparation that ended.
    pub(crate) waker: Waker,
}

impl Stop {
    pub(crate) fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    fn handoff(&self) -> bool {
        self.handoff.load(Ordering::Acquire)
    }
}

/// The local part of the process interface: the supervisor and the claims
/// of this node.
pub(crate) struct Local {
    pub(crate) supervisor: Supervisor,
    pub(crate) claims: ClaimHolder,
    /// This node's address other nodes reach; `None` on a single node.
    pub(crate) address: Option<IpAddr>,
    /// Cached end-sorted span snapshots so multi-page `Spans` queries read the daemon and
    /// Storage Server rings once instead of on every page.
    pub(crate) span_pager: service::span::Pager,
}

impl Local {
    /// This node's local part: its supervisor and claims, and its address other nodes reach
    /// (`None` on a single node).
    pub(crate) fn new(
        supervisor: Supervisor,
        claims: ClaimHolder,
        address: Option<IpAddr>,
    ) -> Self {
        Self {
            supervisor,
            claims,
            address,
            span_pager: service::span::Pager::new(),
        }
    }

    /// Hands the supervisor's processes and the claims over: their state,
    /// and their descriptors appended to `descriptors`.
    ///
    /// # Errors
    ///
    /// Fails when a descriptor cannot be made. The supervisor then keeps every process, and the
    /// claims are taken back from their handoff, so the service goes on serving them; a claim
    /// whose own handoff failed is closed, which the error states.
    fn hand_over(&mut self, descriptors: &mut Vec<OwnedFd>) -> anyhow::Result<LocalHandoff> {
        let (claims, claim_descriptors) = self.claims.handoff()?;
        let (processes, process_descriptors) = match self.supervisor.hand_over() {
            Ok(handed) => handed,
            Err(error) => {
                // The supervisor changed nothing; the claims go on from their handoff, as the
                // next image would take them.
                let node = self.supervisor.host().to_owned();
                match ClaimHolder::adopt(node, self.address, claims, claim_descriptors) {
                    Ok(claims) => self.claims = claims,
                    Err(again) => {
                        return Err(anyhow::Error::new(error).context(format!(
                            "handing the processes over; the claims were not taken back: \
                             {again:#}"
                        )));
                    }
                }
                return Err(anyhow::Error::new(error).context("handing the processes over"));
            }
        };
        let handoff = LocalHandoff {
            claims,
            claim_descriptors: claim_descriptors.len(),
            processes,
            process_descriptors: process_descriptors.len(),
            address: self.address,
        };
        descriptors.extend(claim_descriptors);
        descriptors.extend(process_descriptors);
        Ok(handoff)
    }

    /// Has the other nodes reach this node at `address` from now on, as a leader that begins to
    /// lead several nodes ([`super::Network`]): the sockets it reserves for a world that spans
    /// hosts are bound there, and its Storage Server is reached there.
    fn reach(&mut self, address: IpAddr) {
        self.address = Some(address);
        self.claims.reach(address);
    }

    /// Goes on with the handoff of [`Local::hand_over`], taking its
    /// descriptors from `descriptors`.
    fn adopt(
        host: String,
        handoff: LocalHandoff,
        descriptors: &mut std::vec::IntoIter<OwnedFd>,
        adopted_launches: &[proto::config::EngineArgs],
    ) -> anyhow::Result<Self> {
        let claims: Vec<OwnedFd> = descriptors
            .by_ref()
            .take(handoff.claim_descriptors)
            .collect();
        let processes: Vec<OwnedFd> = descriptors
            .by_ref()
            .take(handoff.process_descriptors)
            .collect();
        anyhow::ensure!(
            claims.len() == handoff.claim_descriptors
                && processes.len() == handoff.process_descriptors,
            "the service's handoff lacks descriptors"
        );
        let mut supervisor = Supervisor::adopt(host.clone(), handoff.processes, processes)?;
        let mut claims = ClaimHolder::adopt(host, handoff.address, handoff.claims, claims)?;
        if supervisor.has_unaccounted_gpus() {
            let retained = claims.retained_device_epochs();
            supervisor.reconstruct_adopted(adopted_launches, retained.as_ref());
        }
        Ok(Self::new(supervisor, claims, handoff.address))
    }

    /// Replies to one request for this node, served for `owner` as `asker` asked: a launch's exit
    /// report goes to its asker.
    ///
    /// `None` for a stop, which is replied to once the processes it ended were reaped: its reply
    /// then comes from [`Supervisor::stopped`].
    fn reply(&mut self, owner: Owner, asker: Asker, request: &Request) -> Option<Reply> {
        let mut reply = Reply {
            id: request.id,
            ..Reply::default()
        };
        match &request.kind {
            Some(request::Kind::Spawn(spawn)) => match self.supervisor.spawn(owner, asker, spawn) {
                Ok(pid) => reply.kind = Some(reply::Kind::Spawned(Spawned { pid })),
                Err(error) => reply.error = error,
            },
            Some(request::Kind::Stop(stop)) => {
                self.supervisor
                    .stop(owner, asker, (&stop.group, stop.generation), request.id);
                return None;
            }
            Some(request::Kind::Reserve(reserve)) => {
                // A reservation is filed under the engine that will spawn the process inheriting
                // it, when the request states one: the asking connection may be the deployment's
                // own client, and it may be re-established between the reservation and the
                // launch without changing whose socket it is.
                let owner = reserve.engine.map_or(owner, Owner::Engine);
                match self.supervisor.reserve(owner, reserve, self.address) {
                    Ok(reserved) => reply.kind = Some(reply::Kind::Reserved(reserved)),
                    Err(error) => reply.error = error,
                }
            }
            Some(request::Kind::Claim(claim)) => match self.claims.claim(owner.claimant(), claim) {
                Ok(claimed) => {
                    // What the claim retired or stopped naming keeps no GPU of the deployment
                    // from here on. A claim that failed records nothing, so whatever the server
                    // ended before its failure keeps its GPUs held until a later claim or the
                    // daemon's stop: held longer, never shared.
                    self.supervisor.storage_claimed(owner.claimant(), claim);
                    reply.kind = Some(reply::Kind::Claimed(claimed));
                }
                Err(error) => reply.error = format!("{error:#}"),
            },
            Some(request::Kind::PublishEpochs(publish)) => {
                match self
                    .claims
                    .publish_epochs(&publish.deployment, &publish.epochs)
                {
                    Ok(()) => {
                        reply.kind = Some(reply::Kind::EpochsPublished(
                            proto::process::EpochsPublished {},
                        ))
                    }
                    Err(error) => reply.error = format!("{error:#}"),
                }
            }
            Some(request::Kind::KeepWeights(keep)) => {
                match self.claims.keep_weights(
                    &keep.deployment,
                    &keep.epochs,
                    keep.to_host,
                    &keep.cache_keys,
                ) {
                    Ok(kept) => reply.kind = Some(reply::Kind::WeightsKept(kept)),
                    Err(error) => reply.error = format!("{error:#}"),
                }
            }
            Some(request::Kind::Usage(query)) => match self
                .claims
                .usage(&query.deployment)
                .and_then(|usage| Ok(storage::protocol::encode(&usage)?))
            {
                Ok(usage) => reply.kind = Some(reply::Kind::Usage(UsageReport { usage })),
                Err(error) => reply.error = format!("{error:#}"),
            },
            Some(request::Kind::ThrottleTransfers(throttle)) => {
                match self.claims.throttle(&throttle.deployment, throttle.halve) {
                    Ok(()) => {
                        reply.kind = Some(reply::Kind::TransfersThrottled(TransfersThrottled {}));
                    }
                    Err(error) => reply.error = format!("{error:#}"),
                }
            }
            Some(request::Kind::ConfigureStorage(configure)) => {
                // The service waits while the server takes the settings, which the engines'
                // requests reach meanwhile on their own connections.
                let configured = configure
                    .storage
                    .as_ref()
                    .context("the request states no settings")
                    .and_then(|stated| {
                        storage::Settings::try_from(stated)
                            .map_err(anyhow::Error::msg)
                            .context("reading the Storage Server settings")
                    })
                    .and_then(|settings| self.claims.configure(&configure.deployment, settings));
                match configured {
                    Ok(()) => {
                        reply.kind = Some(reply::Kind::StorageConfigured(StorageConfigured {}));
                    }
                    Err(error) => reply.error = format!("{error:#}"),
                }
            }
            // A page of the node's spans: this daemon's own and its Storage Server's, served from
            // a single bounded snapshot cached across pages so Storage Server is queried once per
            // read instead of once per page.
            Some(request::Kind::Spans(query)) => {
                const STREAM_SPAN_PAGE_BYTES: usize = 1 << 20;
                let page_bytes = STREAM_SPAN_PAGE_BYTES.min(proto::SPAN_PAGE_BYTES);
                let paged = if query.deployment != self.claims.deployment() {
                    Err(anyhow::anyhow!(
                        "this node's daemon serves deployment {}, not {}",
                        self.claims.deployment(),
                        query.deployment
                    ))
                } else if let Some(cached) = self.span_pager.take_page(query.since, page_bytes) {
                    cached
                        .map(|(spans, next)| NodeSpans { spans, next })
                        .map_err(anyhow::Error::from)
                } else {
                    let cutoff = service::span::now();
                    self.claims
                        .spans(&query.deployment, query.since)
                        .and_then(|mut spans| {
                            let mut daemon = service::span::spans_in(
                                &service::span::records(),
                                query.since,
                                Some(cutoff),
                            );
                            spans.append(&mut daemon);
                            let (spans, next) = self.span_pager.start_snapshot(
                                spans,
                                query.since,
                                cutoff,
                                page_bytes,
                            )?;
                            Ok(NodeSpans { spans, next })
                        })
                };
                match paged {
                    Ok(spans) => reply.kind = Some(reply::Kind::Spans(spans)),
                    Err(error) => reply.error = format!("{error:#}"),
                }
            }
            // A request for the leader's own node carries no files: its copy is the one it keeps
            // as it reads the package. Another node writes the copy the leader sends.
            Some(request::Kind::CopySource(copy)) => {
                let copied = crate::package::copy::keep_copy(copy);
                match copied {
                    Ok(()) => reply.kind = Some(reply::Kind::SourceCopied(SourceCopied {})),
                    Err(error) => reply.error = format!("{error:#}"),
                }
            }
            Some(request::Kind::Nodes(_)) => {
                reply.error = "the leader replies for the deployment's nodes".to_owned();
            }
            None => reply.error = "an empty request".to_owned(),
        }
        Some(reply)
    }

    /// The descriptors whose readiness this node's part acts on: one per supervised process,
    /// readable once it exited.
    fn descriptors(&self) -> impl Iterator<Item = RawFd> + '_ {
        self.supervisor.exit_descriptors()
    }
}

/// A member daemon as the leader holds it.
pub(crate) struct Membership {
    pub(crate) node_rank: u32,
    pub(crate) host: String,
    /// The address the member declared in its join (`proto::process::Join::address`).
    pub(crate) address: String,
    /// The version of the engine interface the member's connection agreed on at its join.
    pub(crate) version: u32,
    pub(crate) connection: Connection,
    /// The requests forwarded to the member that it has not replied to, by asker and request id:
    /// a member that is lost replies to none of them, so the leader fails each with the node's
    /// loss. A daemon's next image starts with none, and a request forwarded before an exec
    /// ends with its asker's connection when its node is lost: no preparation runs across an
    /// exec, which waits for the update in flight to end.
    pub(crate) forwarded: Vec<(Asker, u64)>,
    /// The launches the member replied it started and has not reported ended, each as
    /// [`InDoubt`] names it: they become in doubt when the member is lost.
    pub(crate) started: Vec<InDoubt>,
    /// The term of the lease the member runs its processes under (`admin_config.node_lease`,
    /// [`super::lease`]); `None` for a member whose join agreed on a version before
    /// `proto::LEASES`, which holds none.
    pub(crate) lease: Option<std::time::Duration>,
    /// When the leader last heard the member's heartbeat, or its join (`CLOCK_MONOTONIC`, in
    /// nanoseconds): its lease's expiry runs from here once it is lost.
    pub(crate) heard: u64,
    /// Handover outcome reported in the member's `Join` hello (`(revision, taken, refused)`),
    /// if the member restarted after answering a handover (`Leadership.tla::Resume`).
    pub(crate) rejoin_handover: Option<(u64, bool, String)>,
    /// Whether this member daemon handles `ToMember::MemberExec` in-place upgrades and rollbacks.
    pub(crate) supports_exec: bool,
}

/// A launch whose processes run on a node the leader lost: the node's daemon may run on (a
/// partition, an expired keepalive) and end them only once it sees its connection fail too, or
/// once its lease runs out ([`super::lease`]). Until the node's lease expired (`expires`), whether
/// they ended is unknown, and no stop proves it; from then on the lease proves them ended. A node
/// that held no lease keeps them in doubt for as long as the leader serves.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct InDoubt {
    /// The node the launch ran on.
    pub(crate) host: String,
    /// The worker group, rank and launch generation of the process.
    pub(crate) group: String,
    pub(crate) rank: u32,
    pub(crate) generation: u64,
    /// When the lost node's lease expired (`CLOCK_MONOTONIC`, in nanoseconds), from which the
    /// launch counts as ended; `None` while its node is not lost, and for a node that held no
    /// lease.
    #[serde(default)]
    pub(crate) expires: Option<u64>,
}

impl InDoubt {
    /// The launch `spawn` started.
    fn of(spawn: &process::Spawn) -> Self {
        Self {
            host: spawn.host.clone(),
            group: spawn.group.clone(),
            rank: spawn.rank,
            generation: spawn.generation,
            expires: None,
        }
    }

    /// Whether a stop of `group`, of launch generation `generation` when it names one, would
    /// end this launch.
    fn stopped_by(&self, group: &str, generation: Option<u64>) -> bool {
        self.group == group && generation.is_none_or(|generation| generation == self.generation)
    }
}

impl Membership {
    /// The deployment's node this member is, as engines learn it.
    fn node(&self) -> Node {
        Node {
            node_rank: self.node_rank,
            host: self.host.clone(),
            address: self.address.clone(),
            storage_tcp: String::new(),
        }
    }
}

/// The leader's address members join at, and the connections that have not
/// said hello yet.
pub(crate) struct Joins {
    listener: Listener,
    connecting: Vec<Connection>,
    /// The lease a member that agreed on `proto::LEASES` or later runs its processes under
    /// (`admin_config.node_lease`).
    lease: std::time::Duration,
    /// How long a request for a node that has not joined waits for its join ([`Held`]).
    wait: std::time::Duration,
    /// The deployment served, used to answer `HandoverQuery` probes from a restarted old leader.
    deployment: Option<String>,
}

impl Joins {
    pub(crate) fn new(
        listener: Listener,
        lease: std::time::Duration,
        wait: std::time::Duration,
        deployment: Option<String>,
    ) -> Self {
        Self {
            listener,
            connecting: Vec::new(),
            lease,
            wait,
            deployment,
        }
    }

    /// Accepts the connections waiting and replies to every hello that
    /// arrived: a member of a node rank other than the leader's and every
    /// member's in `members` joins, in the newest version of the engine
    /// interface both speak, a `HandoverQuery` is answered from this node's
    /// durable handover record, and any other hello is refused. Returns the
    /// members that joined.
    ///
    /// # Errors
    ///
    /// Fails when the listener cannot accept.
    pub(crate) fn admit(&mut self, members: &[Membership]) -> anyhow::Result<Vec<Membership>> {
        while let Some(connection) = self.listener.try_accept()? {
            self.connecting.push(connection);
        }
        let mut joined = Vec::new();
        let mut index = 0;
        while index < self.connecting.len() {
            let hello = match self.connecting[index].try_recv::<Hello>() {
                Ok(Some(hello)) => hello,
                Ok(None) => {
                    index += 1;
                    continue;
                }
                Err(_) => {
                    self.connecting.swap_remove(index);
                    continue;
                }
            };
            let mut connection = self.connecting.swap_remove(index);
            if let Some(hello::Peer::HandoverQuery(query)) = &hello.peer {
                let agreed =
                    agreement(&hello, |peer| matches!(peer, hello::Peer::HandoverQuery(_)));
                let status = agreed.as_ref().ok().map(|_| {
                    let answer = self
                        .deployment
                        .as_deref()
                        .filter(|deployment| *deployment == query.deployment)
                        .and_then(|deployment| crate::package::revision::directory(deployment).ok())
                        .and_then(|dir| crate::package::revision::Revisions::open(dir).ok())
                        .and_then(|revs| revs.handover_answer().ok().flatten());
                    match answer {
                        Some(answer) if answer.revision == query.revision => match answer.outcome {
                            crate::package::revision::HandoverOutcome::Taken => HandoverStatus {
                                revision: query.revision,
                                known: true,
                                taken: true,
                                refused: String::new(),
                            },
                            crate::package::revision::HandoverOutcome::Refused { reason } => {
                                HandoverStatus {
                                    revision: query.revision,
                                    known: true,
                                    taken: false,
                                    refused: reason,
                                }
                            }
                        },
                        _ => HandoverStatus {
                            revision: query.revision,
                            known: false,
                            taken: false,
                            refused: String::new(),
                        },
                    }
                });
                let welcome = Welcome {
                    build: proto::BUILD.to_owned(),
                    refusal: agreed.err(),
                    nodes: Vec::new(),
                    version: agreed.unwrap_or_default(),
                    lease_ms: 0,
                    handover_status: status,
                };
                let _ = connection.deliver(&welcome);
                continue;
            }
            let member = match &hello.peer {
                Some(hello::Peer::Join(join)) => Some(join.clone()),
                _ => None,
            };
            let agreed = agreement(&hello, |peer| matches!(peer, hello::Peer::Join(_))).and_then(
                |version| {
                    let taken = member.as_ref().is_some_and(|member| {
                        member.node_rank == 0
                            || members
                                .iter()
                                .chain(&joined)
                                .any(|known| known.node_rank == member.node_rank)
                    });
                    match &member {
                        Some(member) if taken => {
                            Err(Refusal::because(Reason::RankTaken(member.node_rank)))
                        }
                        _ => Ok(version),
                    }
                },
            );
            // A member that speaks leases runs its processes under one from its join on.
            let lease = agreed
                .as_ref()
                .is_ok_and(|version| *version >= proto::LEASES)
                .then_some(self.lease);
            let welcome = Welcome {
                build: proto::BUILD.to_owned(),
                refusal: agreed.err(),
                nodes: Vec::new(),
                version: agreed.unwrap_or_default(),
                lease_ms: lease.map_or(0, |lease| {
                    u64::try_from(lease.as_millis()).unwrap_or(u64::MAX)
                }),
                handover_status: None,
            };
            let sent = connection.deliver(&welcome).is_ok();
            if let (Ok(version), Some(member), true) = (agreed, member, sent) {
                let rejoin_handover = (member.handover_revision != 0).then_some((
                    member.handover_revision,
                    member.handover_taken,
                    member.handover_refused,
                ));
                tracing::info!(node_rank = member.node_rank, host = %member.host, address = %member.address, version, ?lease, "a node joined");
                joined.push(Membership {
                    node_rank: member.node_rank,
                    host: member.host,
                    address: member.address,
                    version,
                    connection,
                    forwarded: Vec::new(),
                    started: Vec::new(),
                    lease,
                    heard: super::lease::monotonic_ns(),
                    rejoin_handover,
                    supports_exec: member.supports_exec,
                });
            }
        }
        Ok(joined)
    }

    /// The descriptors a wait for joins polls: the listener, readable while a connection waits,
    /// and every connection whose hello has not arrived.
    pub(crate) fn poll_fds(&self) -> impl Iterator<Item = libc::pollfd> + '_ {
        std::iter::once(readable(self.listener.as_raw_fd())).chain(
            self.connecting
                .iter()
                .flat_map(|connection| connection.poll_fds()),
        )
    }

    /// Hands the join listener to the next daemon image across an exec.
    pub(crate) fn hand_over(self) -> (OwnedFd, ::service::Endpoint) {
        self.listener.hand_over()
    }
}

/// What a connection of the leader's process socket is, which its hello states and which never
/// changes afterwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum Role {
    /// Accepted; its hello has not arrived.
    Greeting,
    /// The process link of the engine of this number: the one connection commands for that
    /// engine go down, and the one its reports come up on.
    Process(u64),
    /// The request link of the engine of this number, which carries its requests and is never
    /// commanded.
    Requests(u64),
    /// A client of the socket that is no link of an engine: the daemon's own clients and the
    /// clients an engine's workers open. It asks and is responded to, and nothing addresses it.
    Client,
}

impl Role {
    /// Whom this connection's requests are served for: the engine whose link it is, and the
    /// deployment's head for a client.
    fn owner(self) -> Owner {
        match self {
            Self::Process(engine) | Self::Requests(engine) => Owner::Engine(engine),
            Self::Greeting | Self::Client => Owner::Head,
        }
    }

    /// The role the hello `hello` states and the version of the engine interface it is served
    /// in, or why it is refused: no version in common with this daemon, a peer the process socket
    /// does not serve, a process link that states no engine number, or a link of an engine that
    /// holds that link already (`links`).
    fn of_hello(hello: &Hello, links: &Links) -> Result<(Self, u32), Refusal> {
        let version = agreement(hello, |peer| matches!(peer, hello::Peer::Engine(_)))?;
        let (stated, interface) = match &hello.peer {
            Some(hello::Peer::Engine(engine)) => (
                Some(engine.engine).filter(|number| *number != 0),
                engine.interface(),
            ),
            _ => (None, Interface::Unspecified),
        };
        let role = match (interface, stated) {
            // A link that receives commands must say which engine's commands it receives.
            (Interface::Process, None) => {
                return Err(Refusal::because(Reason::Unnumbered(Unnumbered {})));
            }
            // A process has one command link. A second one is a deployment fault, and the first
            // keeps the commands it is serving.
            (Interface::Process, Some(engine)) if links.has_process(engine) => {
                return Err(Refusal::because(Reason::Linked(engine)));
            }
            (Interface::Process, Some(engine)) => Self::Process(engine),
            // A process has one request link.
            (Interface::Requests, Some(engine)) if links.has_requests(engine) => {
                return Err(Refusal::because(Reason::Linked(engine)));
            }
            (Interface::Requests, Some(engine)) => Self::Requests(engine),
            // Everything else - a worker's client, the daemon's own client, a request link that
            // states no number - is served and never numbered.
            _ => Self::Client,
        };
        Ok((role, version))
    }
}

/// One connection of the leader's process socket.
struct Peer {
    connection: Connection,
    role: Role,
    /// The version of the engine interface the connection agreed on at its hello; 0 while it
    /// greets.
    version: u32,
}

/// The connection each engine's links are on, by engine number.
#[derive(Default)]
struct Links {
    /// Each engine's process link: the connection its commands go down.
    process: HashMap<u64, u64>,
    /// Each engine's request link.
    requests: HashMap<u64, u64>,
}

impl Links {
    fn has_process(&self, engine: u64) -> bool {
        self.process.contains_key(&engine)
    }

    fn has_requests(&self, engine: u64) -> bool {
        self.requests.contains_key(&engine)
    }

    fn process_connection(&self, engine: u64) -> Option<u64> {
        self.process.get(&engine).copied()
    }

    /// Records `role`'s link on connection `connection`.
    fn insert(&mut self, role: Role, connection: u64) {
        match role {
            Role::Process(engine) => {
                self.process.insert(engine, connection);
            }
            Role::Requests(engine) => {
                self.requests.insert(engine, connection);
            }
            Role::Greeting | Role::Client => {}
        }
    }

    /// Forgets `role`'s link: a link ends with its connection, so a process relaunched under the
    /// number of one that died states that number again.
    fn remove(&mut self, role: Role) {
        match role {
            Role::Process(engine) => {
                self.process.remove(&engine);
            }
            Role::Requests(engine) => {
                self.requests.remove(&engine);
            }
            Role::Greeting | Role::Client => {}
        }
    }
}

/// Reports one exit: to the asker of its launch, and to the updater, whose switch reads every
/// exit of the deployment.
fn report_exit(
    asker: Asker,
    reaped: Reaped,
    exits: &Sender<Reaped>,
    wake: &Sender<()>,
    peers: &mut HashMap<u64, Peer>,
) {
    let exit = reaped.exit().clone();
    let _ = exits.send(reaped);
    let _ = wake.send(());
    if let Asker::Connection(connection) = asker
        && let Some(peer) = peers.get_mut(&connection)
    {
        let _ = peer.connection.deliver(&downstream_exit(exit));
    }
}

/// The daemon's process table: the processes this node supervises, which
/// `process` events report and which a daemon's next image keeps.
pub(crate) type ProcessTable = std::sync::Arc<std::sync::Mutex<Vec<proto::admin::ManagedProcess>>>;

/// Publishes the node's live processes into `table`, keeping what the
/// updater recorded of each of them — its epoch, its build and the state it
/// reported — and dropping the rows of processes that ended.
fn publish(local: &Local, table: &ProcessTable) {
    let live = local.supervisor.live();
    let mut rows = ::service::lock(table);
    rows.retain(|row| live.iter().any(|process| same_process(row, process)));
    for process in live {
        if let Some(row) = rows.iter_mut().find(|row| same_process(row, &process)) {
            row.pid = Some(process.pid);
            continue;
        }
        rows.push(proto::admin::ManagedProcess {
            group: process.group,
            rank: u64::from(process.rank),
            pid: Some(process.pid),
            // The epoch an engine serves is its own report's, which the
            // updater records against this row.
            epoch: None,
            build: proto::BUILD.to_owned(),
            generation: process.generation,
            // The daemon sees it running; whether it serves requests, parks
            // or failed is what the process itself reports, which the
            // updater records against this row.
            state: proto::admin::ProcessState::Serving,
            interface: None,
        });
    }
}

/// Whether `row` and `process` are the same process: one launch generation of
/// one worker group's rank.
fn same_process(
    row: &proto::admin::ManagedProcess,
    process: &crate::supervision::supervisor::ProcessHandoff,
) -> bool {
    row.group == process.group
        && row.rank == u64::from(process.rank)
        && row.generation == process.generation
}

/// Whether `report` is an engine's outbound connection ask rather than a report the updater reads.
fn asks_egress(report: &process::Report) -> bool {
    use process::report::Kind;
    matches!(
        report.kind,
        Some(Kind::Dial(_) | Kind::Send(_) | Kind::Receive(_) | Kind::Hangup(_))
    )
}

/// The updater's ends of the leader's service, which the service thread holds: the commands and
/// requests the updater sends, and where the service sends what it sees.
pub(crate) struct Updater {
    /// The commands the daemon sends down to engines (`supervision::ProcessCommands`), each
    /// carried to its engine's process link.
    pub(crate) commands: Receiver<(u64, process::Command)>,
    /// Where each `Upstream::Report` an engine sends on its process link goes, with the engine
    /// that sent it.
    pub(crate) reports: Sender<(u64, process::Report)>,
    /// Where each outbound connection ask an engine sends on its process link goes, with the
    /// engine that sent it (`supervision::EgressLink`): the node carries it out, not the updater.
    pub(crate) egress: Sender<(u64, process::Report)>,
    /// The updater's requests, each with where its reply goes: a request for this node gets its
    /// reply at once, one for another node when that node's daemon's reply arrives.
    pub(crate) requests: Receiver<(Request, Sender<Reply>)>,
    /// Every engine whose process link greeted the leader, with the build its hello states and
    /// the version of the engine interface it agreed on: the updater checks the build of every
    /// engine it starts and records the version in its process row.
    pub(crate) greetings: Sender<Greeting>,
    /// Every supervised process that exited, for the updater's switch.
    pub(crate) exits: Sender<Reaped>,
    /// Every engine a node started for another asker than the updater (the daemon's engine
    /// control), which the updater records beside its own launches.
    pub(crate) started: Sender<Start>,
    /// A token per thing the updater has to read: a greeting, a report or an exit wakes the
    /// thread that advances the switch.
    pub(crate) wake: Sender<()>,
    /// The daemon's process table, which this service keeps current as processes start and end.
    pub(crate) processes: ProcessTable,
    /// The versions the service's connections agreed on, which this service keeps current as
    /// connections greet and close: the daemon's next image must speak each to go on with
    /// them.
    pub(crate) spoken: SpokenTable,
    /// Planned leader handover commands sent from the leader node orchestration.
    pub(crate) handover: Receiver<HandoverOp>,
}

/// Information about a joined target member ready for a planned leader handover.
#[derive(Debug, Clone)]
pub(crate) struct HandoverTarget {
    pub(crate) address: String,
    pub(crate) peer_secret: Option<[u8; 32]>,
}

/// Decisive outcome received from the target member for a planned leader handover.
#[derive(Debug, Clone)]
pub(crate) enum HandoverOutcome {
    Taken {
        requests: String,
        process: String,
        join: Option<String>,
    },
    Refused(String),
}

/// Outcome of a coordinated member-daemon `exec` or rollback round across connected members.
#[derive(Debug, Clone, Default)]
pub(crate) struct MemberExecOutcome {
    /// Hosts whose member daemon replied `ok = true`.
    pub(crate) succeeded: Vec<String>,
    /// `(host, reason)` for every member that refused, failed, or disconnected.
    pub(crate) errors: Vec<(String, String)>,
}

/// Commands sent from the leader node into `LeaderService` for planned leader handover and
/// multi-node member-daemon exec coordination.
pub(crate) enum HandoverOp {
    Check {
        target: String,
        reply: Sender<anyhow::Result<HandoverTarget>>,
    },
    Send {
        target: String,
        revision: u64,
        state: Vec<u8>,
        reply: Sender<HandoverOutcome>,
    },
    Finish {
        target: String,
        revision: u64,
        new_join: Option<String>,
        new_hosts: Vec<String>,
        done: Sender<anyhow::Result<()>>,
    },
    Cancel,
    MemberExec {
        image: String,
        digest: String,
        has_sysroot: bool,
        sysroot: String,
        reply: Sender<MemberExecOutcome>,
    },
    MemberExecRollback {
        hosts: Option<Vec<String>>,
        reply: Sender<MemberExecOutcome>,
    },
    MemberExecCommit,
    MemberExecCancel,
}

/// In-flight member-daemon exec or rollback round tracked inside `LeaderService`.
struct ActiveMemberExec {
    id: u64,
    pending: std::collections::BTreeSet<String>,
    succeeded: Vec<String>,
    errors: Vec<(String, String)>,
    reply: Sender<MemberExecOutcome>,
}

/// Live runtime state of a member daemon service, handed between `serve_member`, `serve.rs`,
/// and `MemberHandoff` without disturbing supervised processes, Storage Server, or the leader link.
pub(crate) struct MemberState {
    pub(crate) local: Local,
    pub(crate) leader: Connection,
    pub(crate) version: u32,
    pub(crate) lease: Option<Lease>,
}

/// Failure returned by [`MemberState::hand_over`], carrying `state` intact when nothing was
/// handed over yet.
pub(crate) struct MemberHandOverError {
    pub(crate) state: Option<Box<MemberState>>,
    pub(crate) error: anyhow::Error,
}

impl MemberState {
    /// Storage Server protocol version agreed on the node's active claim, if claimed.
    pub(crate) fn storage_version(&self) -> Option<u32> {
        self.local.claims.version()
    }

    /// Delivers a `MemberExecReply` back to the leader over the live connection.
    pub(crate) fn reply_member_exec(
        &mut self,
        id: u64,
        ok: bool,
        error: String,
    ) -> anyhow::Result<()> {
        self.leader
            .deliver(&FromMember {
                kind: Some(from_member::Kind::MemberExecReply(MemberExecReply {
                    id,
                    ok,
                    error,
                })),
            })
            .map_err(anyhow::Error::from)
    }

    /// Serializes this member's service state and collects its inherited descriptors for `fexecve`.
    /// On a pre-handoff failure returns `state: Some(self)` intact alongside the error; if
    /// `leader`'s descriptor fails after `local` was already handed over, returns `state: None`.
    pub(crate) fn hand_over(
        mut self,
    ) -> Result<(ServiceHandoff, Vec<OwnedFd>), MemberHandOverError> {
        if !self.leader.passes_on() {
            return Err(MemberHandOverError {
                state: Some(Box::new(self)),
                error: anyhow::anyhow!("the leader connection still has frames to write"),
            });
        }
        let mut descriptors = Vec::new();
        let local = match self.local.hand_over(&mut descriptors) {
            Ok(handed) => handed,
            Err(error) => {
                return Err(MemberHandOverError {
                    state: Some(Box::new(self)),
                    error,
                });
            }
        };
        let leader = match self.leader.hand_over() {
            Ok(handed) => handed,
            Err(error) => {
                return Err(MemberHandOverError {
                    state: None,
                    error: anyhow::Error::from(error),
                });
            }
        };
        let handoff = ServiceHandoff::Member {
            local: Box::new(local),
            leader: ConnectionHandoff::of(&leader),
            version: self.version,
            lease: self.lease,
        };
        let mut ordered = vec![leader.descriptor];
        ordered.extend(descriptors);
        Ok((handoff, ordered))
    }

    /// Restores a live [`MemberState`] from a handed-over [`ServiceHandoff::Member`].
    pub(crate) fn adopt(
        host: String,
        handoff: ServiceHandoff,
        descriptors: Vec<OwnedFd>,
    ) -> anyhow::Result<Self> {
        let mut descriptors = descriptors.into_iter();
        let leader_fd = descriptors
            .next()
            .ok_or_else(|| anyhow::anyhow!("the member service handoff lacks its leader socket"))?;
        match handoff {
            ServiceHandoff::Member {
                leader,
                version,
                lease,
                local,
            } => {
                let leader = leader.resume(leader_fd)?;
                let mut rest: std::vec::IntoIter<OwnedFd> =
                    descriptors.collect::<Vec<_>>().into_iter();
                let local = Local::adopt(host, *local, &mut rest, &[])?;
                Ok(Self {
                    local,
                    leader,
                    version,
                    lease,
                })
            }
            ServiceHandoff::Leader { .. } => {
                anyhow::bail!("expected a member service handoff, got a leader handoff")
            }
        }
    }
}

/// An incoming `MemberExec` request delivered to a member daemon without stopping its processes.
pub(crate) struct IncomingMemberExec {
    pub(crate) request: MemberExec,
    pub(crate) state: MemberState,
}

/// In-flight handover state tracked inside `LeaderService`.
enum ActiveHandover {
    AwaitingReply {
        target: String,
        revision: u64,
        reply: Sender<HandoverOutcome>,
    },
    Taken {
        target: String,
        revision: u64,
        done: Option<(Sender<anyhow::Result<()>>, std::time::Instant)>,
        finished: bool,
    },
}

/// A planned leader handover received by a member daemon, returned by [`serve_member`] without
/// terminating this node's supervised processes or Storage Server.
pub(crate) struct IncomingHandover {
    pub(crate) revision: u64,
    pub(crate) state: Vec<u8>,
    pub(crate) local: Local,
    pub(crate) leader: Connection,
    pub(crate) version: u32,
    pub(crate) lease: Option<Lease>,
}

/// The versions a node's connections agreed on, which the service publishes every round: a hot
/// exec's next image goes on with the connections it is passed only when it speaks each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Spoken {
    /// The engine interface's, on the connections of the process socket (the engines' links,
    /// their workers' and the daemon's own clients) and the members' links.
    pub(crate) engine: std::collections::BTreeSet<u32>,
    /// The Storage Server protocol's, on the node's claim, once an engine claimed the node.
    pub(crate) storage: Option<u32>,
}

/// The versions the leader's service last published ([`Spoken`]), which the daemon reads.
pub(crate) type SpokenTable = std::sync::Arc<std::sync::Mutex<Spoken>>;

/// Runs the leader's service until `stop`: engines connect on `listener`, `members` joined
/// before, and other nodes may join at `joins`. Returns what it served when `stop` asks for an
/// exec's handoff, and `None` once it stopped.
pub(crate) fn serve_leader(
    host: &str,
    local: Local,
    listener: Listener,
    joins: Option<Joins>,
    members: Vec<Membership>,
    updater: Updater,
    stop: &mut Stop,
) -> anyhow::Result<Ended> {
    let mut nodes = vec![Node {
        node_rank: 0,
        host: host.to_owned(),
        address: local
            .address
            .map(|address| address.to_string())
            .unwrap_or_default(),
        storage_tcp: local.claims.current_endpoint().unwrap_or_default(),
    }];
    nodes.extend(members.iter().map(Membership::node));
    nodes.sort_by_key(|node| node.node_rank);
    run_leader(
        LeaderService {
            host: host.to_owned(),
            previous_host: None,
            local,
            listener,
            joins,
            members,
            nodes,
            peers: HashMap::new(),
            next_connection: 1,
            links: Links::default(),
            stops: HashMap::new(),
            pending: HashMap::new(),
            spawning: HashMap::new(),
            in_doubt: Vec::new(),
            held: Vec::new(),
            updater,
            handover: None,
            next_member_exec: 1,
            member_exec: None,
        },
        stop,
    )
}

/// A request that starts something on a node of the deployment that has not joined the leader
/// yet ([`places`]): the service holds it until the node joins, and routes it then, or until its
/// wait ([`Joins::wait`]) ended, and refuses it then, naming the node. A node joins a running
/// deployment once `evoserve serve` runs there with the deployment's package, as after an update
/// that added it to `hosts`, whose epoch places its engines there.
struct Held {
    owner: Owner,
    asker: Asker,
    request: Request,
    /// When the wait ends.
    until: std::time::Instant,
}

/// Whether `request` is a step of starting a world on the node it names: the copy of the module's
/// source, a reserved socket and a process's start, which a node that has not joined yet is
/// waited for ([`Held`]). A claim comes from an engine that runs on its node, or follows the
/// start of one there; it, a query of a node and a change of what it holds are answered at once.
fn places(request: &Request) -> bool {
    matches!(
        request.kind,
        Some(request::Kind::Spawn(_) | request::Kind::Reserve(_) | request::Kind::CopySource(_))
    )
}

/// Everything the leader's service holds between two rounds.
pub(crate) struct LeaderService {
    host: String,
    /// When a single-node leader grew into a multi-node leader and took its `hosts[0]` name, the
    /// single-node name its already-running adopted engine still carries in `Shrunk` reports.
    previous_host: Option<String>,
    local: Local,
    listener: Listener,
    /// Where other nodes join the running deployment, when it names the
    /// leader's address.
    joins: Option<Joins>,
    members: Vec<Membership>,
    nodes: Vec<Node>,
    /// Every connection of the process socket, by the identity the service gave it when it
    /// accepted it.
    peers: HashMap<u64, Peer>,
    /// The identity the next accepted connection takes.
    next_connection: u64,
    /// The connection each engine's links are on.
    links: Links,
    /// Stops, by asker and request id, awaiting the members' replies.
    stops: HashMap<(Asker, u64), PendingStop>,
    /// The updater's requests a node has not replied to yet, by request id.
    pending: HashMap<u64, Sender<Reply>>,
    /// The spawns connections asked of a member, by asker and request id, awaiting the member's
    /// reply, which names the process the updater is told of ([`LeaderService::follow_spawn`]),
    /// each with the epoch its launch states. The launch they carry is left out.
    spawning: HashMap<(Asker, u64), (process::Spawn, Option<u64>)>,
    /// The launches of the nodes this leader lost, whose end no stop can prove until their
    /// node's lease expired.
    in_doubt: Vec<InDoubt>,
    /// The requests awaiting the join of the node they name, in arrival order.
    held: Vec<Held>,
    updater: Updater,
    /// Active planned leader handover, if one is in progress.
    handover: Option<ActiveHandover>,
    /// Monotonic identifier for `ToMember::MemberExec` and `MemberExecRollback` rounds.
    next_member_exec: u64,
    /// Coordinated member-daemon exec or rollback awaiting member replies, if in progress.
    member_exec: Option<ActiveMemberExec>,
}

/// Runs the leader's service from `service` until `stop`.
pub(crate) fn run_leader(mut service: LeaderService, stop: &mut Stop) -> anyhow::Result<Ended> {
    loop {
        // What this node supervises now, for the daemon's process table: the
        // loop turns on events, so a reader of the table sees the processes
        // that started and ended.
        publish(&service.local, &service.updater.processes);
        *::service::lock(&service.updater.spoken) = Spoken {
            engine: service
                .peers
                .values()
                .map(|peer| peer.version)
                .chain(service.members.iter().map(|member| member.version))
                .filter(|version| *version != 0)
                .collect(),
            storage: service.local.claims.version(),
        };
        // The service hands over between two rounds at which every connection can pass on:
        // a round writes what a connection still had to write.
        if stop.handoff() && service.passes_on() {
            return Ok(match service.hand_over()? {
                Ok(passed) => Ended::Passed(Box::new(passed)),
                Err((service, error)) => Ended::Refused(Refused {
                    error,
                    serving: Box::new(move |stop| run_leader(*service, stop)),
                }),
            });
        }
        if stop.requested() {
            service.local.supervisor.terminate_all();
            return Ok(Ended::Stopped);
        }
        service.round()?;
        if let Some(done) = service.take_finished_handover() {
            // `Handover.tla::OldStop` strictly before `OldEnd`: drop member links without sending
            // `Released` (target is already leader), reap every local process on the old host
            // first, then drop `service` (which stops the old Storage Server) before acknowledging.
            service.members.clear();
            service.peers.clear();
            service.local.supervisor.terminate_all();
            drop(service);
            let _ = done.send(Ok(()));
            return Ok(Ended::Stopped);
        }
        service.wait(stop)?;
    }
}

impl LeaderService {
    /// One round: takes everything that arrived and acts on it.
    fn round(&mut self) -> anyhow::Result<()> {
        while let Some(connection) = self.listener.try_accept()? {
            self.peers.insert(
                self.next_connection,
                Peer {
                    connection,
                    role: Role::Greeting,
                    version: 0,
                },
            );
            self.next_connection += 1;
        }

        // Nodes joining the running deployment: an engine that connects
        // from now on learns them, so the next epoch may run ranks there.
        if let Some(joins) = &mut self.joins {
            for member in joins.admit(&self.members)? {
                self.check_rejoin_handover(&member);
                self.nodes.push(member.node());
                self.nodes.sort_by_key(|node| node.node_rank);
                self.members.push(member);
            }
        }
        // Planned leader handover commands from the leader node orchestration.
        self.serve_handover_ops();
        // The requests that awaited a node that joined now go to it; those whose wait ended are
        // refused.
        self.serve_held();

        // The daemon's commands down to an engine: each goes to its engine's process link, and
        // a connection that cannot be written closes below.
        let mut closed = Vec::new();
        while let Ok((engine, command)) = self.updater.commands.try_recv() {
            let Some(connection) = self.links.process_connection(engine) else {
                tracing::warn!(engine, "a command names an engine that is not connected");
                continue;
            };
            let Some(peer) = self.peers.get_mut(&connection) else {
                continue;
            };
            let delivered = peer.connection.deliver(&Downstream {
                kind: Some(downstream::Kind::Event(process::Event {
                    kind: Some(event::Kind::Command(command)),
                })),
            });
            if delivered.is_err() {
                closed.push(connection);
            }
        }

        // The updater's requests: a spawn, stop or claim it asks for is executed here, by this
        // node's supervisor and claims or by a member's daemon, and the reply goes back the way
        // it came, waking the updater, which does not wait for it.
        while let Ok((request, waiter)) = self.updater.requests.try_recv() {
            match self.route(Owner::Head, Asker::Updater, &request) {
                Some(reply) => {
                    let _ = waiter.send(reply);
                    let _ = self.updater.wake.send(());
                }
                None => {
                    self.pending.insert(request.id, waiter);
                }
            }
        }

        // The connections of the process socket: their hellos, then their requests and reports,
        // in arrival order on each.
        let identities: Vec<u64> = self.peers.keys().copied().collect();
        for connection in identities {
            if !self.serve_peer(connection) {
                closed.push(connection);
            }
        }
        for connection in closed {
            self.close(connection);
        }

        self.serve_members();
        self.settle_expired();

        // This node's exits, then the stops they ended: a stop's asker reads each exit before the
        // stop's reply.
        for (asker, exit) in self.local.supervisor.exits() {
            report_exit(
                asker,
                exit,
                &self.updater.exits,
                &self.updater.wake,
                &mut self.peers,
            );
        }
        for (asker, reply) in self.local.supervisor.stopped() {
            self.stopped_here(asker, reply);
        }

        Ok(())
    }

    /// Takes this node's reply to a stop `asker` asked for: the stop is replied to once every
    /// node replied ([`PendingStop`]).
    fn stopped_here(&mut self, asker: Asker, reply: Reply) {
        let key = (asker, reply.id);
        let Some(stop) = self.stops.get_mut(&key) else {
            self.deliver(asker, reply);
            return;
        };
        stop.merge(&reply);
        stop.here = true;
        self.settle_stop(key);
    }

    /// Delivers the reply of the stop of `key` once this node and every member replied to it.
    fn settle_stop(&mut self, key: (Asker, u64)) {
        if self
            .stops
            .get(&key)
            .is_some_and(|stop| stop.here && stop.awaiting.is_empty() && stop.until.is_none())
            && let Some(stop) = self.stops.remove(&key)
        {
            self.deliver(key.0, stop.reply);
        }
    }

    /// Reads everything connection `connection` sent: its hello, which states what it is, and
    /// then its requests and reports. Returns `false` once the connection is to close: it closed,
    /// failed, sent what does not decode, or was refused.
    fn serve_peer(&mut self, connection: u64) -> bool {
        loop {
            let Some(peer) = self.peers.get_mut(&connection) else {
                return true;
            };
            if peer.role == Role::Greeting {
                match peer.connection.try_recv::<Hello>() {
                    Ok(Some(hello)) => {
                        if !self.greet(connection, &hello) {
                            return false;
                        }
                        continue;
                    }
                    Ok(None) => return true,
                    Err(_) => return false,
                }
            }
            let role = peer.role;
            match peer.connection.try_recv::<Upstream>() {
                Ok(Some(Upstream {
                    kind: Some(upstream::Kind::Request(request)),
                })) => {
                    let asker = Asker::Connection(connection);
                    let reply = self.route(role.owner(), asker, &request);
                    self.follow_spawn(asker, &request, reply.as_ref());
                    if let Some(reply) = reply
                        && let Some(peer) = self.peers.get_mut(&connection)
                        && peer.connection.deliver(&downstream_reply(reply)).is_err()
                    {
                        return false;
                    }
                }
                Ok(Some(Upstream {
                    kind: Some(upstream::Kind::Report(report)),
                })) => match role {
                    // An engine asks for its packages' outbound connections on its process link,
                    // which the node carries out.
                    Role::Process(engine) if asks_egress(&report) => {
                        let _ = self.updater.egress.send((engine, report));
                    }
                    // An engine reports on its process link; the updater reads every other report.
                    Role::Process(engine) => {
                        let mut report = report;
                        if let Some(proto::process::report::Kind::Shrunk(shrunk)) = &mut report.kind
                            && self.previous_host.as_deref() == Some(shrunk.host.as_str())
                        {
                            shrunk.host.clone_from(&self.host);
                        }
                        let _ = self.updater.reports.send((engine, report));
                        let _ = self.updater.wake.send(());
                    }
                    _ => tracing::warn!(
                        connection,
                        ?role,
                        "a connection that is no process link sent a report"
                    ),
                },
                Ok(Some(_)) => {}
                Ok(None) => return true,
                Err(_) => return false,
            }
        }
    }

    /// Responds connection `connection`'s hello: it takes the role the hello states, or is
    /// refused. Returns whether it stays.
    fn greet(&mut self, connection: u64, hello: &Hello) -> bool {
        let agreed = Role::of_hello(hello, &self.links);
        let welcome = Welcome {
            build: proto::BUILD.to_owned(),
            refusal: agreed.as_ref().err().cloned(),
            nodes: self.nodes.clone(),
            version: agreed.as_ref().map_or(0, |(_, version)| *version),
            // An engine's or a client's connection holds no lease.
            lease_ms: 0,
            handover_status: None,
        };
        let Some(peer) = self.peers.get_mut(&connection) else {
            return false;
        };
        let Ok((role, version)) = agreed else {
            let _ = peer.connection.deliver(&welcome);
            return false;
        };
        if peer.connection.deliver(&welcome).is_err() {
            return false;
        }
        peer.role = role;
        peer.version = version;
        self.links.insert(role, connection);
        tracing::info!(connection, ?role, build = %hello.build, version, "a process connected");
        if let Role::Process(engine) = role {
            let _ = self.updater.greetings.send(Greeting {
                engine,
                build: hello.build.clone(),
                version,
            });
            let _ = self.updater.wake.send(());
        }
        true
    }

    /// Closes connection `connection`: what it asked for ends with it, on every node, and, when
    /// it was an engine's process link, what that engine owns.
    fn close(&mut self, connection: u64) {
        let Some(peer) = self.peers.remove(&connection) else {
            return;
        };
        self.links.remove(peer.role);
        let engine = match peer.role {
            Role::Process(engine) => Some(engine),
            _ => None,
        };
        tracing::info!(connection, role = ?peer.role, "a connection of the process socket closed");
        self.stops
            .retain(|&(asker, _), _| asker != Asker::Connection(connection));
        self.spawning
            .retain(|&(asker, _), _| asker != Asker::Connection(connection));
        self.held
            .retain(|held| held.asker != Asker::Connection(connection));
        self.local.supervisor.release(connection, engine);
        for member in &mut self.members {
            let _ = member.connection.deliver(&ToMember {
                kind: Some(to_member::Kind::Released(Released { connection, engine })),
            });
        }
    }

    /// Reads the members' replies and exits, and fails what a lost member owed.
    fn serve_members(&mut self) {
        let mut lost = Vec::new();
        let mut replies = Vec::new();
        let mut exits = Vec::new();
        let mut handover_replies = Vec::new();
        let mut handover_dones = Vec::new();
        let mut member_exec_replies = Vec::new();
        for member in &mut self.members {
            loop {
                match member.connection.try_recv::<FromMember>() {
                    Ok(Some(FromMember {
                        kind:
                            Some(from_member::Kind::Replied(Replied {
                                connection,
                                reply: Some(reply),
                            })),
                    })) => {
                        let asker = Asker::of_wire(connection);
                        member
                            .forwarded
                            .retain(|&forwarded| forwarded != (asker, reply.id));
                        replies.push((member.node_rank, asker, reply));
                    }
                    // The member's heartbeat: the leader heard it now, and renews its lease. A
                    // renewal that cannot be written loses the member at the next receive.
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::Heartbeat(Heartbeat { sequence })),
                    })) => {
                        member.heard = super::lease::monotonic_ns();
                        let _ = member.connection.deliver(&ToMember {
                            kind: Some(to_member::Kind::Renewal(Renewal { sequence })),
                        });
                    }
                    Ok(Some(FromMember {
                        kind:
                            Some(from_member::Kind::Exited(Exited {
                                connection,
                                exit: Some(exit),
                            })),
                    })) => {
                        member.started.retain(|started| {
                            (started.group.as_str(), started.rank, started.generation)
                                != (exit.group.as_str(), exit.rank, exit.generation)
                        });
                        // The member's report of a process it reaped.
                        exits.push((Asker::of_wire(connection), Reaped::relayed(exit)));
                    }
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::HandoverReply(reply)),
                    })) => {
                        handover_replies.push((member.host.clone(), reply));
                    }
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::HandoverDone(done)),
                    })) => {
                        handover_dones.push((member.host.clone(), done));
                    }
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::MemberExecReply(reply)),
                    })) => {
                        member.heard = super::lease::monotonic_ns();
                        member_exec_replies.push((member.host.clone(), reply));
                    }
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(error) => {
                        // A lost node's processes are unknown from here on: its daemon may run
                        // on (a partition, an expired keepalive) and end them only once it sees
                        // the connection fail too, so nothing of the node counts as ended.
                        tracing::warn!(node_rank = member.node_rank, host = %member.host, %error, "the daemon of a node is lost");
                        lost.push(member.node_rank);
                        break;
                    }
                }
            }
        }
        for (host, reply) in handover_replies {
            self.on_handover_reply(&host, reply);
        }
        for (host, done) in handover_dones {
            self.on_handover_done(&host, done);
        }
        for (host, reply) in member_exec_replies {
            self.on_member_exec_reply(&host, reply);
        }
        for (node_rank, asker, reply) in replies {
            if let Some(reply::Kind::Claimed(claimed)) = &reply.kind
                && !claimed.tcp.is_empty()
            {
                self.record_storage_tcp(node_rank, &claimed.tcp);
            }
            let key = (asker, reply.id);
            if let Some((spawn, epoch)) = self.spawning.remove(&key) {
                if matches!(reply.kind, Some(reply::Kind::Spawned(_)))
                    && let Some(member) = self
                        .members
                        .iter_mut()
                        .find(|member| member.node_rank == node_rank)
                {
                    member.started.push(InDoubt::of(&spawn));
                }
                self.started(&spawn, epoch, &reply);
            }
            let Some(stop) = self.stops.get_mut(&key) else {
                self.deliver(asker, reply);
                continue;
            };
            // A stop gets its reply once every node replied, naming every process each reaped.
            stop.merge(&reply);
            stop.awaiting.retain(|&rank| rank != node_rank);
            self.settle_stop(key);
        }
        for (asker, exit) in exits {
            report_exit(
                asker,
                exit,
                &self.updater.exits,
                &self.updater.wake,
                &mut self.peers,
            );
        }

        if !lost.is_empty() {
            self.lose_members(&lost);
        }
    }

    /// Fails what the members of node ranks `lost`, whose connections failed, owed.
    ///
    /// A lost node is reached no more: requests for it fail from here on, and the requests it
    /// had not replied to fail now as lost, naming it, since whether it acted on them is
    /// unknown. The stops that awaited it get their reply without it: no process of the lost
    /// node is named as exited, and the reply's error says why.
    fn lose_members(&mut self, lost: &[u32]) {
        let mut failures = Vec::new();
        let mut unknown = Vec::new();
        let mut leased = Vec::new();
        for member in self
            .members
            .iter()
            .filter(|member| lost.contains(&member.node_rank))
        {
            // What it started, and what it may have started for a spawn it never replied to, is
            // in doubt from now on: until its lease expires, when it holds one.
            let expires = member
                .lease
                .map(|lease| super::lease::expiry(member.heard, lease));
            let doubted: Vec<InDoubt> = member
                .started
                .iter()
                .cloned()
                .chain(
                    member
                        .forwarded
                        .iter()
                        .filter_map(|key| self.spawning.get(key))
                        .map(|(spawn, _)| InDoubt::of(spawn)),
                )
                .map(|launch| InDoubt { expires, ..launch })
                .collect();
            if let Some(expires) = expires {
                tracing::warn!(node_rank = member.node_rank, host = %member.host, launches = doubted.len(), expires_in_ms = expires.saturating_sub(super::lease::monotonic_ns()) / 1_000_000, "the node's launches count as ended once its lease expires");
                leased.push((member.node_rank, expires, doubted.clone()));
            }
            self.in_doubt.extend(doubted);
            let why = format!(
                "the daemon of node {} ({}) was lost before it replied",
                member.node_rank, member.host
            );
            for &(asker, id) in &member.forwarded {
                failures.push((
                    asker,
                    Reply {
                        id,
                        error: why.clone(),
                        kind: None,
                        lost: true,
                    },
                ));
            }
            unknown.push((member.node_rank, why));
        }
        for (asker, failure) in failures {
            self.spawning.remove(&(asker, failure.id));
            self.deliver(asker, failure);
        }
        let lost_hosts: Vec<String> = self
            .members
            .iter()
            .filter(|member| lost.contains(&member.node_rank))
            .map(|member| member.host.clone())
            .collect();
        if let Some(ActiveHandover::Taken {
            target, finished, ..
        }) = &mut self.handover
            && lost_hosts.iter().any(|host| host == target)
        {
            *finished = true;
        }
        if let Some(active) = &mut self.member_exec {
            for host in &lost_hosts {
                if active.pending.remove(host) {
                    active.errors.push((
                        host.clone(),
                        format!("member node {host} disconnected before replying to daemon exec"),
                    ));
                }
            }
            if active.pending.is_empty()
                && let Some(done) = self.member_exec.take()
            {
                let _ = done.reply.send(MemberExecOutcome {
                    succeeded: done.succeeded,
                    errors: done.errors,
                });
            }
        }
        self.members
            .retain(|member| !lost.contains(&member.node_rank));
        self.nodes.retain(|node| !lost.contains(&node.node_rank));
        let keys: Vec<(Asker, u64)> = self.stops.keys().copied().collect();
        for key in keys {
            if let Some(stop) = self.stops.get_mut(&key) {
                for (rank, why) in &unknown {
                    if !stop.awaiting.contains(rank) {
                        continue;
                    }
                    // A node under a lease ended what the stop names by the lease's expiry, which
                    // the stop's reply awaits; a node under none leaves it unknown.
                    match leased.iter().find(|(leased, _, _)| leased == rank) {
                        Some((_, expires, launches)) => {
                            let (group, generation) = (stop.group.clone(), stop.generation);
                            stop.fence(
                                *expires,
                                launches
                                    .iter()
                                    .filter(|launch| launch.stopped_by(&group, generation)),
                            );
                        }
                        None => {
                            stop.fail(&format!("{why}: whether its processes ended is unknown"))
                        }
                    }
                }
                stop.awaiting.retain(|rank| !lost.contains(rank));
            }
            self.settle_stop(key);
        }
    }

    /// Settles every stop that awaited a lost node's lease and whose lease expired by now: the
    /// launches it names that ran there are replied to as ended.
    fn settle_expired(&mut self) {
        let now = super::lease::monotonic_ns();
        let keys: Vec<(Asker, u64)> = self
            .stops
            .iter()
            .filter(|(_, stop)| stop.until.is_some_and(|until| until <= now))
            .map(|(key, _)| *key)
            .collect();
        for key in keys {
            if let Some(stop) = self.stops.get_mut(&key) {
                stop.expired();
            }
            self.settle_stop(key);
        }
    }

    /// When the next stop that awaits a lost node's lease is due, from now; `None` when none
    /// awaits one.
    fn next_expiry(&self) -> Option<std::time::Duration> {
        let now = super::lease::monotonic_ns();
        self.stops
            .values()
            .filter_map(|stop| stop.until)
            .min()
            .map(|until| std::time::Duration::from_nanos(until.saturating_sub(now)))
    }

    /// Blocks until the service has something to act on: a connection's or a member's bytes or
    /// close, a waiting connection or join, a supervised process's exit, the waker, or the time
    /// to look at the sessions that are ending again ([`Supervisor::next_look`]). Frames a
    /// connection already buffered were taken this round, so the wait cannot sleep on work.
    fn wait(&self, stop: &mut Stop) -> anyhow::Result<()> {
        let mut descriptors = vec![readable(self.listener.as_raw_fd()), stop.waker.poll_fd()];
        if let Some(joins) = &self.joins {
            descriptors.extend(joins.poll_fds());
        }
        descriptors.extend(
            self.peers
                .values()
                .flat_map(|peer| peer.connection.poll_fds()),
        );
        descriptors.extend(
            self.members
                .iter()
                .flat_map(|member| member.connection.poll_fds()),
        );
        descriptors.extend(self.local.descriptors().map(readable));
        let held = self
            .held
            .iter()
            .map(|held| {
                held.until
                    .saturating_duration_since(std::time::Instant::now())
            })
            .min();
        let timeout = [
            self.local.supervisor.next_look(),
            self.next_expiry(),
            held,
            self.handover_deadline(),
        ]
        .into_iter()
        .flatten()
        .min();
        service::wait_ready(&mut descriptors, timeout)?;
        stop.waker.drain();
        Ok(())
    }

    /// Processes handover commands from the leader node orchestration.
    fn serve_handover_ops(&mut self) {
        while let Ok(op) = self.updater.handover.try_recv() {
            match op {
                HandoverOp::Check { target, reply } => {
                    let result = match self.members.iter().find(|member| member.host == target) {
                        Some(member) if member.version >= proto::HANDOVER => Ok(HandoverTarget {
                            address: member.address.clone(),
                            peer_secret: self.local.claims.current_peer_secret().map(|s| s.0),
                        }),
                        Some(member) => Err(anyhow::anyhow!(
                            "target node {target} speaks engine interface v{}, which predates \
                             planned leader handover (v{})",
                            member.version,
                            proto::HANDOVER
                        )),
                        None => Err(anyhow::anyhow!(
                            "target node {target} is not currently joined to this leader"
                        )),
                    };
                    let _ = reply.send(result);
                }
                HandoverOp::Send {
                    target,
                    revision,
                    state,
                    reply,
                } => {
                    let total = state.len() as u64;
                    let mut send_err = None;
                    if let Some(member) = self.members.iter_mut().find(|m| m.host == target) {
                        if state.is_empty() {
                            if let Err(error) = member.connection.deliver(&ToMember {
                                kind: Some(to_member::Kind::HandoverPart(HandoverPart {
                                    revision,
                                    total: 0,
                                    data: Vec::new(),
                                })),
                            }) {
                                send_err = Some(error);
                            }
                        } else {
                            for chunk in state.chunks(proto::media::PART_BYTES) {
                                if let Err(error) = member.connection.deliver(&ToMember {
                                    kind: Some(to_member::Kind::HandoverPart(HandoverPart {
                                        revision,
                                        total,
                                        data: chunk.to_vec(),
                                    })),
                                }) {
                                    send_err = Some(error);
                                    break;
                                }
                            }
                        }
                    } else {
                        let _ = reply.send(HandoverOutcome::Refused(format!(
                            "target node {target} disconnected before handover state was sent"
                        )));
                        continue;
                    }
                    if let Some(error) = send_err {
                        tracing::warn!(
                            target,
                            revision,
                            %error,
                            "sending handover payload failed; staying in handing state until target answers or rejoins"
                        );
                    }
                    self.handover = Some(ActiveHandover::AwaitingReply {
                        target,
                        revision,
                        reply,
                    });
                }
                HandoverOp::Finish {
                    target,
                    revision,
                    new_join,
                    new_hosts,
                    done,
                } => {
                    if let Some(join) = &new_join {
                        for member in &mut self.members {
                            if member.host == target {
                                continue;
                            }
                            if let Some(rank) =
                                new_hosts.iter().position(|host| host == &member.host)
                                && rank > 0
                            {
                                let _ = member.connection.deliver(&ToMember {
                                    kind: Some(to_member::Kind::Redirect(Redirect {
                                        join: join.clone(),
                                        node_rank: rank as u32,
                                    })),
                                });
                            }
                        }
                    }
                    let target_connected = self.members.iter().any(|m| m.host == target);
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                    match &mut self.handover {
                        Some(ActiveHandover::Taken {
                            revision: rev,
                            done: slot,
                            finished,
                            ..
                        }) if *rev == revision => {
                            if !target_connected {
                                *finished = true;
                            }
                            *slot = Some((done, deadline));
                        }
                        _ => {
                            self.handover = Some(ActiveHandover::Taken {
                                target,
                                revision,
                                done: Some((done, deadline)),
                                finished: !target_connected,
                            });
                        }
                    }
                }
                HandoverOp::Cancel => {
                    self.handover = None;
                }
                HandoverOp::MemberExec {
                    image,
                    digest,
                    has_sysroot,
                    sysroot,
                    reply,
                } => {
                    if self.members.is_empty() {
                        let _ = reply.send(MemberExecOutcome::default());
                        continue;
                    }
                    let unsupported: Vec<(String, String)> = self
                        .members
                        .iter()
                        .filter(|member| !member.supports_exec)
                        .map(|member| {
                            (
                                member.host.clone(),
                                format!(
                                    "member node {} runs an older daemon image that does not \
                                     support in-place member exec",
                                    member.host
                                ),
                            )
                        })
                        .collect();
                    if !unsupported.is_empty() {
                        let _ = reply.send(MemberExecOutcome {
                            succeeded: Vec::new(),
                            errors: unsupported,
                        });
                        continue;
                    }
                    let id = self.next_member_exec;
                    self.next_member_exec = self.next_member_exec.saturating_add(1);
                    let mut pending = std::collections::BTreeSet::new();
                    let mut errors = Vec::new();
                    for member in &mut self.members {
                        let message = ToMember {
                            kind: Some(to_member::Kind::MemberExec(MemberExec {
                                id,
                                image: image.clone(),
                                digest: digest.clone(),
                                has_sysroot,
                                sysroot: sysroot.clone(),
                            })),
                        };
                        match member.connection.deliver(&message) {
                            Ok(()) => {
                                pending.insert(member.host.clone());
                            }
                            Err(error) => {
                                errors.push((
                                    member.host.clone(),
                                    format!("sending member exec to {}: {error}", member.host),
                                ));
                            }
                        }
                    }
                    if pending.is_empty() {
                        let _ = reply.send(MemberExecOutcome {
                            succeeded: Vec::new(),
                            errors,
                        });
                    } else {
                        self.member_exec = Some(ActiveMemberExec {
                            id,
                            pending,
                            succeeded: Vec::new(),
                            errors,
                            reply,
                        });
                    }
                }
                HandoverOp::MemberExecRollback { hosts, reply } => {
                    let id = self.next_member_exec;
                    self.next_member_exec = self.next_member_exec.saturating_add(1);
                    let mut pending = std::collections::BTreeSet::new();
                    let mut errors = Vec::new();
                    for member in &mut self.members {
                        if !member.supports_exec {
                            continue;
                        }
                        if let Some(filter) = &hosts
                            && !filter.iter().any(|host| host == &member.host)
                        {
                            continue;
                        }
                        let message = ToMember {
                            kind: Some(to_member::Kind::MemberExecRollback(MemberExecRollback {
                                id,
                            })),
                        };
                        match member.connection.deliver(&message) {
                            Ok(()) => {
                                pending.insert(member.host.clone());
                            }
                            Err(error) => {
                                errors.push((
                                    member.host.clone(),
                                    format!(
                                        "sending member exec rollback to {}: {error}",
                                        member.host
                                    ),
                                ));
                            }
                        }
                    }
                    if pending.is_empty() {
                        let _ = reply.send(MemberExecOutcome {
                            succeeded: Vec::new(),
                            errors,
                        });
                    } else {
                        self.member_exec = Some(ActiveMemberExec {
                            id,
                            pending,
                            succeeded: Vec::new(),
                            errors,
                            reply,
                        });
                    }
                }
                HandoverOp::MemberExecCommit => {
                    for member in &mut self.members {
                        if !member.supports_exec {
                            continue;
                        }
                        let _ = member.connection.deliver(&ToMember {
                            kind: Some(to_member::Kind::MemberExecCommit(MemberExecCommit {
                                id: 0,
                            })),
                        });
                    }
                }
                HandoverOp::MemberExecCancel => {
                    self.member_exec = None;
                }
            }
        }
    }

    fn on_member_exec_reply(&mut self, host: &str, reply: MemberExecReply) {
        let matches = self
            .member_exec
            .as_ref()
            .is_some_and(|active| active.id == reply.id);
        if !matches {
            return;
        }
        let finished = if let Some(active) = &mut self.member_exec {
            if active.pending.remove(host) {
                if reply.ok {
                    active.succeeded.push(host.to_owned());
                } else {
                    let message = if reply.error.is_empty() {
                        format!("member node {host} refused daemon exec")
                    } else {
                        reply.error
                    };
                    active.errors.push((host.to_owned(), message));
                }
            }
            active.pending.is_empty()
        } else {
            false
        };
        if finished && let Some(done) = self.member_exec.take() {
            let _ = done.reply.send(MemberExecOutcome {
                succeeded: done.succeeded,
                errors: done.errors,
            });
        }
    }

    fn on_handover_reply(&mut self, host: &str, reply: HandoverReply) {
        let matches = matches!(
            &self.handover,
            Some(ActiveHandover::AwaitingReply {
                target,
                revision,
                ..
            }) if target == host && *revision == reply.revision
        );
        if !matches {
            return;
        }
        let Some(ActiveHandover::AwaitingReply {
            target,
            revision,
            reply: tx,
        }) = self.handover.take()
        else {
            return;
        };
        if reply.taken {
            self.handover = Some(ActiveHandover::Taken {
                target,
                revision,
                done: None,
                finished: false,
            });
            let _ = tx.send(HandoverOutcome::Taken {
                requests: reply.requests,
                process: reply.process,
                join: (!reply.join.is_empty()).then_some(reply.join),
            });
        } else {
            let reason = if reply.error.is_empty() {
                format!("target node {target} refused the leader handover")
            } else {
                reply.error
            };
            let _ = tx.send(HandoverOutcome::Refused(reason));
        }
    }

    fn on_handover_done(&mut self, host: &str, done: HandoverDone) {
        if let Some(ActiveHandover::Taken {
            target,
            revision,
            finished,
            ..
        }) = &mut self.handover
            && target == host
            && *revision == done.revision
        {
            *finished = true;
        }
    }

    /// If a handover target crashed and restarted as a member without taking the handed revision,
    /// `Leadership.tla::Resume` allows the leader to roll back and resume leading.
    fn check_rejoin_handover(&mut self, member: &Membership) {
        let should_resume = matches!(
            &self.handover,
            Some(ActiveHandover::AwaitingReply { target, revision, .. })
                if *target == member.host
                    && !matches!(member.rejoin_handover, Some((rev, true, _)) if rev == *revision)
        );
        if !should_resume {
            return;
        }
        let Some(ActiveHandover::AwaitingReply {
            target,
            revision,
            reply,
        }) = self.handover.take()
        else {
            return;
        };
        let reason = match &member.rejoin_handover {
            Some((rev, false, refused)) if *rev == revision && !refused.is_empty() => {
                refused.clone()
            }
            _ => format!(
                "target node {target} restarted as a member without taking handover revision {revision}"
            ),
        };
        let _ = reply.send(HandoverOutcome::Refused(reason));
    }

    fn handover_deadline(&self) -> Option<std::time::Duration> {
        let Some(ActiveHandover::Taken {
            done: Some((_, deadline)),
            finished: false,
            ..
        }) = &self.handover
        else {
            return None;
        };
        Some(deadline.saturating_duration_since(std::time::Instant::now()))
    }

    fn take_finished_handover(&mut self) -> Option<Sender<anyhow::Result<()>>> {
        let ready = matches!(
            &self.handover,
            Some(ActiveHandover::Taken {
                done: Some((_, deadline)),
                finished,
                ..
            }) if *finished || std::time::Instant::now() >= *deadline
        );
        if !ready {
            return None;
        }
        let Some(ActiveHandover::Taken {
            done: Some((tx, _)),
            ..
        }) = self.handover.take()
        else {
            return None;
        };
        Some(tx)
    }

    /// Follows a spawn connection `asker` asked for, `reply` being its response when a node
    /// responded at once, to the process it started: the daemon's engine control starts a
    /// deployment's first epoch, its relaunches and its standbys over its own connections, and
    /// the updater, which records every engine of the deployment, is told of each such start
    /// ([`Self::started`]). A spawn a member serves is told once the member's reply arrives.
    fn follow_spawn(&mut self, asker: Asker, request: &Request, reply: Option<&Reply>) {
        let Some(request::Kind::Spawn(spawn)) = &request.kind else {
            return;
        };
        // The epoch the launch states, read before the launch is left out.
        let epoch = serde_json::from_slice::<proto::config::EngineArgs>(&spawn.launch)
            .ok()
            .map(|launch| launch.epoch);
        let spawn = process::Spawn {
            launch: Vec::new(),
            inherit: Vec::new(),
            ..spawn.clone()
        };
        match reply {
            Some(reply) => self.started(&spawn, epoch, reply),
            None => {
                self.spawning.insert((asker, request.id), (spawn, epoch));
            }
        }
    }

    /// What a stop `request` can prove of the launches it names that ran on a node this leader
    /// lost ([`InDoubt`]): why it cannot prove the end of those whose node held no lease, and the
    /// launches whose node's lease proves their end once it expires. Neither for any other
    /// request.
    fn doubt(&self, request: &Request) -> (Option<String>, Vec<InDoubt>) {
        let Some(request::Kind::Stop(stop)) = &request.kind else {
            return (None, Vec::new());
        };
        let (leased, unleased): (Vec<&InDoubt>, Vec<&InDoubt>) = self
            .in_doubt
            .iter()
            .filter(|launch| launch.stopped_by(&stop.group, stop.generation))
            .partition(|launch| launch.expires.is_some());
        let hosts: std::collections::BTreeSet<&str> =
            unleased.iter().map(|launch| launch.host.as_str()).collect();
        let unknown = (!hosts.is_empty()).then(|| {
            format!(
                "processes of {} ran on the lost node(s) {hosts:?}: whether they ended is unknown",
                stop.group
            )
        });
        (unknown, leased.into_iter().cloned().collect())
    }

    /// Tells the updater of the process `spawn` started, when `reply` states one, with `epoch`,
    /// the epoch its launch states.
    fn started(&self, spawn: &process::Spawn, epoch: Option<u64>, reply: &Reply) {
        let Some(reply::Kind::Spawned(Spawned { pid })) = &reply.kind else {
            return;
        };
        let _ = self.updater.started.send(Start {
            host: spawn.host.clone(),
            group: spawn.group.clone(),
            rank: spawn.rank,
            generation: spawn.generation,
            pid: *pid,
            epoch,
        });
        let _ = self.updater.wake.send(());
    }

    /// Delivers one reply: to the updater when it asked, otherwise down the connection that
    /// asked.
    fn deliver(&mut self, asker: Asker, reply: Reply) {
        match asker {
            Asker::Updater => {
                if let Some(waiter) = self.pending.remove(&reply.id) {
                    let _ = waiter.send(reply);
                    let _ = self.updater.wake.send(());
                }
            }
            Asker::Connection(connection) => {
                if let Some(peer) = self.peers.get_mut(&connection) {
                    let _ = peer.connection.deliver(&downstream_reply(reply));
                }
            }
        }
    }

    /// Has `settings`, the Storage Server settings of the node of `host`, name the cluster
    /// directory's server (`storage::ServerSettings::directory`): none on the leader's node,
    /// whose server holds the directory, and the leader's server's TCP endpoint on every other.
    /// A leader whose server accepts no other hosts leaves every node to its own directory.
    fn direct(&mut self, host: &str, settings: &mut proto::process::StorageSettings) {
        settings.directory = if host == self.host {
            String::new()
        } else {
            match self.local.claims.endpoint() {
                Ok(endpoint) => endpoint.unwrap_or_default(),
                Err(error) => {
                    tracing::warn!(
                        host,
                        error = format!("{error:#}"),
                        "the node reports to no cluster directory: the leader's Storage Server \
                         has no endpoint"
                    );
                    String::new()
                }
            }
        };
    }

    /// `request` as the leader states it to the node it goes to, or `None` when it goes as it
    /// came; the failed reply when the leader cannot state it.
    fn stated(&mut self, request: &Request) -> Result<Option<Request>, Reply> {
        // A claim that states no Storage Server settings takes the deployment's, here or on the
        // member it goes to: the server a node starts for the claim then serves with them. The
        // settings a node's server serves with name the leader's server as the cluster
        // directory's on every node but this one.
        let stated = match &request.kind {
            Some(request::Kind::Claim(claim)) => {
                let mut claim = claim.clone();
                let storage = claim
                    .storage
                    .get_or_insert_with(|| self.local.claims.default_storage_settings());
                self.direct(&claim.host, storage);
                // Every node's server admits the deployment's other hosts by the one secret the
                // leader issues for the deployment.
                if claim.peer_secret.is_empty() {
                    match self.local.claims.peer_secret() {
                        Ok(secret) => claim.peer_secret = secret.0.to_vec(),
                        Err(error) => return Err(failed(request, format!("{error:#}"))),
                    }
                }
                Request {
                    id: request.id,
                    kind: Some(request::Kind::Claim(claim)),
                }
            }
            Some(request::Kind::ConfigureStorage(configure)) => {
                let mut configure = configure.clone();
                if let Some(storage) = &mut configure.storage {
                    self.direct(&configure.host, storage);
                }
                Request {
                    id: request.id,
                    kind: Some(request::Kind::ConfigureStorage(configure)),
                }
            }
            // Another node's copy of the module's source is the leader's own, which the request
            // carries to it.
            Some(request::Kind::CopySource(copy)) if copy.host != self.host => {
                let mut copy = copy.clone();
                if let Err(error) = crate::package::copy::fill(&mut copy) {
                    return Err(failed(request, format!("{error:#}")));
                }
                Request {
                    id: request.id,
                    kind: Some(request::Kind::CopySource(copy)),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(stated))
    }

    /// Serves a request that names no node (a stop, or an empty request) on every node: forwards
    /// it (`forwarded`) to every member and serves it here. The reply is this node's at once when
    /// no member awaits it; otherwise it waits in `stops` until every member that received it
    /// replied.
    fn stop_everywhere(
        &mut self,
        owner: Owner,
        asker: Asker,
        request: &Request,
        forwarded: &ToMember,
    ) -> Option<Reply> {
        // A member whose connection fails is lost, and the receive that follows removes
        // it, failing what awaits it.
        let awaiting: Vec<u32> = self
            .members
            .iter_mut()
            .filter_map(|member| {
                member
                    .connection
                    .deliver(forwarded)
                    .is_ok()
                    .then_some(member.node_rank)
            })
            .collect();
        // Only a stop and an empty request name no node. An empty request is refused at
        // once; a stop is replied to here once this node reaped what it ended.
        let here = self.local.reply(owner, asker, request);
        let (doubt, leased) = self.doubt(request);
        if awaiting.is_empty()
            && leased.is_empty()
            && let Some(mut reply) = here
        {
            if let Some(doubt) = doubt {
                reply.error = if reply.error.is_empty() {
                    doubt
                } else {
                    format!("{}; {doubt}", reply.error)
                };
            }
            return Some(reply);
        }
        let (group, generation) = match &request.kind {
            Some(request::Kind::Stop(stop)) => (stop.group.clone(), stop.generation),
            _ => (String::new(), None),
        };
        let mut stop = PendingStop {
            reply: Reply {
                id: request.id,
                kind: Some(reply::Kind::Stopped(Stopped::default())),
                ..Reply::default()
            },
            here: here.is_some(),
            awaiting,
            group,
            generation,
            until: None,
            fenced: Vec::new(),
        };
        if let Some(reply) = &here {
            stop.merge(reply);
        }
        if let Some(doubt) = doubt {
            stop.fail(&doubt);
        }
        // The launches on lost nodes under a lease end by its expiry, which the reply awaits: at
        // once when it passed already ([`LeaderService::settle_expired`]).
        for launch in &leased {
            if let Some(expires) = launch.expires {
                stop.fence(expires, std::iter::once(launch));
            }
        }
        self.stops.insert((asker, request.id), stop);
        None
    }

    /// Routes each held request whose node joined since ([`Held`]), and refuses each whose wait
    /// ended, naming its node; the others wait on. A reply that comes at once goes to its asker,
    /// as a member's reply would, with the spawn it answers followed to its process.
    fn serve_held(&mut self) {
        let now = std::time::Instant::now();
        for held in std::mem::take(&mut self.held) {
            let host = target_host(&held.request).unwrap_or_default().to_owned();
            let reply = if self.members.iter().any(|member| member.host == host) {
                self.route(held.owner, held.asker, &held.request)
            } else if held.until <= now {
                let wait = self
                    .joins
                    .as_ref()
                    .map(|joins| joins.wait)
                    .unwrap_or_default();
                Some(failed(
                    &held.request,
                    format!(
                        "node {host} did not join the deployment within {wait:?}: run `evoserve \
                         serve` with the deployment's package there"
                    ),
                ))
            } else {
                self.held.push(held);
                continue;
            };
            if let Some(reply) = reply {
                if let Some((spawn, epoch)) = self.spawning.remove(&(held.asker, reply.id)) {
                    self.started(&spawn, epoch, &reply);
                }
                self.deliver(held.asker, reply);
            }
        }
    }

    /// Routes one request, served for `owner` as `asker` asked: served here for this node,
    /// forwarded to the node's daemon otherwise, whose reply comes back later. A stop applies to
    /// every node and gets its reply once every node replied to it: it waits in `stops` for this
    /// node's and the members' replies.
    fn route(&mut self, owner: Owner, asker: Asker, request: &Request) -> Option<Reply> {
        if let Some(request::Kind::Nodes(_)) = &request.kind {
            return Some(Reply {
                id: request.id,
                kind: Some(reply::Kind::Nodes(NodesKnown {
                    nodes: self.nodes.clone(),
                })),
                ..Reply::default()
            });
        }
        // A request that starts something on a node that has not joined waits for its join while
        // nodes may join.
        if let Some(joins) = &self.joins
            && let Some(target) = target_host(request)
            && places(request)
            && target != self.host
            && !self.members.iter().any(|member| member.host == target)
        {
            tracing::info!(
                host = target,
                request = request.id,
                wait = ?joins.wait,
                "a request awaits its node's join"
            );
            self.held.push(Held {
                owner,
                asker,
                request: request.clone(),
                until: std::time::Instant::now() + joins.wait,
            });
            return None;
        }
        let stated = match self.stated(request) {
            Ok(stated) => stated,
            Err(refused) => return Some(refused),
        };
        let request = stated.as_ref().unwrap_or(request);
        let target = target_host(request);
        let forwarded = ToMember {
            kind: Some(to_member::Kind::Forwarded(Forwarded {
                connection: asker.wire(),
                owner: Some(owner.into()),
                request: Some(request.clone()),
            })),
        };
        match target {
            None => self.stop_everywhere(owner, asker, request, &forwarded),
            Some(target) if target == self.host => {
                let reply = self.local.reply(owner, asker, request);
                if let Some(Reply {
                    kind: Some(reply::Kind::Claimed(claimed)),
                    ..
                }) = &reply
                    && !claimed.tcp.is_empty()
                {
                    self.record_storage_tcp(0, &claimed.tcp);
                }
                reply
            }
            Some(target) => match self.members.iter_mut().find(|member| member.host == target) {
                Some(member) => {
                    if member.connection.deliver(&forwarded).is_ok() {
                        member.forwarded.push((asker, request.id));
                        None
                    } else {
                        // The request may have reached the node in part: whether it acts on it
                        // is unknown.
                        Some(Reply {
                            lost: true,
                            ..failed(
                                request,
                                format!("the daemon of node {} is lost", member.node_rank),
                            )
                        })
                    }
                }
                None => Some(failed(
                    request,
                    format!("no daemon of the deployment runs on host {target}"),
                )),
            },
        }
    }

    /// Records the Storage Server TCP endpoint of node `node_rank` in [`Self::nodes`].
    fn record_storage_tcp(&mut self, node_rank: u32, tcp: &str) {
        if let Some(node) = self
            .nodes
            .iter_mut()
            .find(|node| node.node_rank == node_rank)
        {
            node.storage_tcp = tcp.to_owned();
        }
    }
}

/// The host whose node serves `request`; none for a request that names no node: a stop, which
/// every node serves, the nodes' list, and an empty request.
fn target_host(request: &Request) -> Option<&str> {
    match &request.kind {
        Some(request::Kind::Spawn(spawn)) => Some(spawn.host.as_str()),
        Some(request::Kind::Reserve(reserve)) => Some(reserve.host.as_str()),
        Some(request::Kind::Claim(claim)) => Some(claim.host.as_str()),
        Some(request::Kind::Usage(query)) => Some(query.host.as_str()),
        Some(request::Kind::KeepWeights(keep)) => Some(keep.host.as_str()),
        Some(request::Kind::ThrottleTransfers(throttle)) => Some(throttle.host.as_str()),
        Some(request::Kind::PublishEpochs(publish)) => Some(publish.host.as_str()),
        Some(request::Kind::ConfigureStorage(configure)) => Some(configure.host.as_str()),
        Some(request::Kind::Spans(query)) => Some(query.host.as_str()),
        Some(request::Kind::CopySource(copy)) => Some(copy.host.as_str()),
        Some(request::Kind::Stop(_) | request::Kind::Nodes(_)) | None => None,
    }
}

/// A stop the leader applies on every node, awaiting this node's and the members' replies.
struct PendingStop {
    /// The reply so far: every launch generation a node that replied reaped for the stop, and
    /// every node's error.
    reply: Reply,
    /// Whether this node replied: it reaped what it ended, or its bound passed.
    here: bool,
    /// The node ranks of the members that have not replied yet.
    awaiting: Vec<u32>,
    /// The worker group the stop names, and the launch generation when it names one.
    group: String,
    generation: Option<u64>,
    /// The instant (`CLOCK_MONOTONIC`, in nanoseconds) the last lease of a lost node the stop
    /// awaits expires, from which the launches of `fenced` count as ended; `None` when it awaits
    /// none.
    until: Option<u64>,
    /// The launch generations, run on lost nodes under a lease, that the stop names as ended once
    /// `until` passed.
    fenced: Vec<u64>,
}

impl PendingStop {
    /// Takes one node's reply `reply` into the stop's: the processes it names as exited, and its
    /// error.
    fn merge(&mut self, reply: &Reply) {
        if !reply.error.is_empty() {
            self.fail(&reply.error);
        }
        if let (
            Some(reply::Kind::Stopped(Stopped { exited })),
            Some(reply::Kind::Stopped(merged)),
        ) = (&reply.kind, &mut self.reply.kind)
        {
            merged.exited.extend_from_slice(exited);
            merged.exited.sort_unstable();
            merged.exited.dedup();
        }
    }

    /// Has the stop await `expires`, the expiry of a lost node's lease, and then name `launches`,
    /// which ran there, as ended: the lease ended them by then ([`super::lease`]).
    fn fence<'a>(&mut self, expires: u64, launches: impl Iterator<Item = &'a InDoubt>) {
        self.until = Some(self.until.map_or(expires, |until| until.max(expires)));
        self.fenced.extend(launches.map(|launch| launch.generation));
    }

    /// Names the launches the stop awaited a lease for as ended: the lease expired.
    fn expired(&mut self) {
        self.until = None;
        let fenced = std::mem::take(&mut self.fenced);
        if let Some(reply::Kind::Stopped(merged)) = &mut self.reply.kind {
            merged.exited.extend(fenced);
            merged.exited.sort_unstable();
            merged.exited.dedup();
        }
    }

    /// Adds `error` to the stop's reply.
    fn fail(&mut self, error: &str) {
        if self.reply.error.is_empty() {
            error.clone_into(&mut self.reply.error);
        } else {
            self.reply.error = format!("{}; {error}", self.reply.error);
        }
    }
}

/// Runs a member's service until the leader's connection closes, its lease runs out, or
/// `stop`. Returns what it served when `stop` asks for an exec's handoff, itself when that
/// handoff failed with nothing passed on, and `Stopped` once it stopped.
///
/// A member that holds a lease (`lease`, [`super::lease`]) sends the leader a heartbeat every
/// tenth of its term and takes the leader's renewals; once its lease runs out it ends every
/// process it runs and stops, as when the leader's connection closes: the leader takes its
/// launches as ended once the whole term passed since it last heard the member, which the
/// lease's end precedes by two thirds of the term.
pub(crate) fn serve_member(
    mut local: Local,
    mut leader: Connection,
    mut version: u32,
    mut lease: Option<Lease>,
    stop: &mut Stop,
) -> anyhow::Result<Ended> {
    // Reassembled planned leader handover payload: `(revision, total_bytes, buffer)`.
    let mut incoming_handover: Option<(u64, usize, Vec<u8>)> = None;
    enum PendingMemberExec {
        Exec(MemberExec),
        Rollback(u64),
    }
    let mut pending_exec: Option<PendingMemberExec> = None;
    loop {
        if leader.passes_on()
            && let Some(pending) = pending_exec.take()
        {
            let state = MemberState {
                local,
                leader,
                version,
                lease,
            };
            return Ok(match pending {
                PendingMemberExec::Exec(request) => {
                    Ended::MemberExec(Box::new(IncomingMemberExec { request, state }))
                }
                PendingMemberExec::Rollback(id) => Ended::MemberExecRollback {
                    id,
                    state: Box::new(state),
                },
            });
        }
        // The service hands over between two rounds at which the leader's connection can pass
        // on: a round writes what it still had to write.
        if stop.handoff() && leader.passes_on() {
            let mut descriptors = Vec::new();
            let local = match local.hand_over(&mut descriptors) {
                Ok(handed) => handed,
                Err(error) => {
                    return Ok(Ended::Refused(Refused {
                        error,
                        serving: Box::new(move |stop| {
                            serve_member(local, leader, version, lease, stop)
                        }),
                    }));
                }
            };
            let leader = leader.hand_over()?;
            let handoff = ServiceHandoff::Member {
                local: Box::new(local),
                leader: ConnectionHandoff::of(&leader),
                version,
                lease,
            };
            let mut ordered = vec![leader.descriptor];
            ordered.extend(descriptors);
            return Ok(Ended::Passed(Box::new(Passed {
                handoff,
                descriptors: ordered,
                updater: None,
            })));
        }
        if stop.requested() {
            local.supervisor.terminate_all();
            return Ok(Ended::Stopped);
        }
        loop {
            match leader.try_recv::<ToMember>() {
                Ok(Some(ToMember {
                    kind:
                        Some(to_member::Kind::Forwarded(Forwarded {
                            connection,
                            owner,
                            request: Some(request),
                        })),
                })) => {
                    let asker = Asker::of_wire(connection);
                    let reply = match Owner::try_from(owner) {
                        // A preparation is responded to once it ends, below.
                        Ok(owner) => local.reply(owner, asker, &request),
                        Err(error) => Some(failed(&request, error)),
                    };
                    if let Some(reply) = reply {
                        leader.deliver(&FromMember {
                            kind: Some(from_member::Kind::Replied(Replied {
                                connection,
                                reply: Some(reply),
                            })),
                        })?;
                    }
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::Released(released)),
                })) => local
                    .supervisor
                    .release(released.connection, released.engine),
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::Renewal(Renewal { sequence })),
                })) => {
                    if let Some(lease) = &mut lease {
                        lease.renewed(sequence);
                    }
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::HandoverPart(part)),
                })) => {
                    let total = usize::try_from(part.total).unwrap_or(usize::MAX);
                    let entry = match &mut incoming_handover {
                        Some(entry) if entry.0 == part.revision && entry.1 == total => entry,
                        _ => incoming_handover.insert((
                            part.revision,
                            total,
                            Vec::with_capacity(total.min(16 << 20)),
                        )),
                    };
                    entry.2.extend_from_slice(&part.data);
                    if entry.2.len() >= total {
                        let Some((revision, _, state)) = incoming_handover.take() else {
                            unreachable!("incoming_handover was just populated");
                        };
                        tracing::info!(
                            revision,
                            bytes = state.len(),
                            "received planned leader handover payload from leader"
                        );
                        return Ok(Ended::Handover(Box::new(IncomingHandover {
                            revision,
                            state,
                            local,
                            leader,
                            version,
                            lease,
                        })));
                    }
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::Redirect(redirect)),
                })) => {
                    let Some(address) = local.address else {
                        tracing::warn!("redirected member lacks its routable address; stopping");
                        local.supervisor.terminate_all();
                        return Ok(Ended::Stopped);
                    };
                    let endpoint: ::service::Endpoint = match redirect.join.parse() {
                        Ok(endpoint) => endpoint,
                        Err(error) => {
                            tracing::warn!(%error, join = %redirect.join, "invalid redirect endpoint");
                            local.supervisor.terminate_all();
                            return Ok(Ended::Stopped);
                        }
                    };
                    match super::join_endpoint(
                        &endpoint,
                        local.claims.deployment(),
                        redirect.node_rank,
                        local.supervisor.host(),
                        address,
                        super::JOIN_TIMEOUT,
                        stop,
                    ) {
                        Ok(Some((new_leader, new_version, new_lease))) => {
                            tracing::info!(
                                new_leader = %endpoint,
                                node_rank = redirect.node_rank,
                                "redirected to new leader without stopping supervised processes"
                            );
                            leader = new_leader;
                            version = new_version;
                            lease = new_lease;
                            incoming_handover = None;
                            break;
                        }
                        Ok(None) => {
                            local.supervisor.terminate_all();
                            return Ok(Ended::Stopped);
                        }
                        Err(error) => {
                            tracing::warn!(%error, "rejoining redirected leader failed; ending processes");
                            local.supervisor.terminate_all();
                            return Ok(Ended::Stopped);
                        }
                    }
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::MemberExec(request)),
                })) => {
                    if leader.passes_on() {
                        return Ok(Ended::MemberExec(Box::new(IncomingMemberExec {
                            request,
                            state: MemberState {
                                local,
                                leader,
                                version,
                                lease,
                            },
                        })));
                    }
                    pending_exec = Some(PendingMemberExec::Exec(request));
                    break;
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::MemberExecCommit(_)),
                })) => {
                    return Ok(Ended::MemberExecCommit(Box::new(MemberState {
                        local,
                        leader,
                        version,
                        lease,
                    })));
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::MemberExecRollback(rollback)),
                })) => {
                    if leader.passes_on() {
                        return Ok(Ended::MemberExecRollback {
                            id: rollback.id,
                            state: Box::new(MemberState {
                                local,
                                leader,
                                version,
                                lease,
                            }),
                        });
                    }
                    pending_exec = Some(PendingMemberExec::Rollback(rollback.id));
                    break;
                }
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(error) => {
                    tracing::info!(%error, "the leader's connection closed; ending this node's processes");
                    local.supervisor.terminate_all();
                    return Ok(Ended::Stopped);
                }
            }
        }
        // This node's exits, then the stops they ended, which the leader replies to once every
        // node replied.
        for (asker, reaped) in local.supervisor.exits() {
            leader.deliver(&FromMember {
                kind: Some(from_member::Kind::Exited(Exited {
                    connection: asker.wire(),
                    exit: Some(reaped.into_exit()),
                })),
            })?;
        }
        for (asker, reply) in local.supervisor.stopped() {
            leader.deliver(&FromMember {
                kind: Some(from_member::Kind::Replied(Replied {
                    connection: asker.wire(),
                    reply: Some(reply),
                })),
            })?;
        }
        // The lease: a member whose lease ran out ends every process it runs, since the leader
        // takes them as ended from the lease's expiry on; otherwise a heartbeat that is due goes.
        let mut wake = local.supervisor.next_look();
        if let Some(lease) = &mut lease {
            let now = super::lease::monotonic_ns();
            if lease.expired(now) {
                tracing::warn!(
                    "the leader renewed no heartbeat of this node within its lease; ending this \
                     node's processes"
                );
                local.supervisor.terminate_all();
                return Ok(Ended::Stopped);
            }
            if let Some(sequence) = lease.beat(now) {
                leader.deliver(&FromMember {
                    kind: Some(from_member::Kind::Heartbeat(Heartbeat { sequence })),
                })?;
            }
            let due = lease.wait(now);
            wake = Some(wake.map_or(due, |look| look.min(due)));
        }
        // The leader's bytes or close, a process's exit, a stop, the time to look at the
        // sessions that are ending again, or the lease's next heartbeat or end end the wait.
        let mut descriptors = leader.poll_fds().to_vec();
        descriptors.push(stop.waker.poll_fd());
        descriptors.extend(local.descriptors().map(readable));
        service::wait_ready(&mut descriptors, wake)?;
        stop.waker.drain();
    }
}

/// What a daemon's service hands its next image across an exec: its state,
/// beside the descriptors that travel with it in the order the fields name
/// them.
#[expect(
    clippy::large_enum_variant,
    reason = "constructed once per exec handoff; keeping inline fields preserves the serde wire format"
)]
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) enum ServiceHandoff {
    Leader {
        /// The leader's node as this image names it, which earlier builds name the resumed
        /// leader by. This build names it as the configuration the next image serves with does
        /// ([`resume`]): the same name, unless the change the exec serves made the node the
        /// leader of several, whose entry of `hosts` names it from then on.
        host: String,
        /// The earlier single-node host name of an adopted engine when this leader grew from one
        /// node to several (`Shrunk` report normalization).
        #[serde(default)]
        previous_host: Option<String>,
        /// The process socket's endpoint; its descriptor comes first.
        listener: ::service::Endpoint,
        /// The members' endpoint, when the deployment names one; its descriptor follows the
        /// process socket's. A node whose hello is still awaited joins again.
        joins: Option<::service::Endpoint>,
        /// Each connection of the process socket, after the listeners.
        peers: Vec<PeerHandoff>,
        next_connection: u64,
        /// Each member's connection, after the peers'.
        members: Vec<MemberHandoff>,
        /// The deployment's nodes (`proto::process::Node`, encoded).
        nodes: Vec<Vec<u8>>,
        /// Each pending stop: its asker and request, its reply so far (encoded) and the members
        /// that have not replied.
        stops: Vec<(Asker, u64, Vec<u8>, Vec<u32>)>,
        /// The pending stops this node has not replied to yet, by asker and request: their
        /// processes are ending in the supervisor's handoff.
        #[serde(default)]
        stopping: Vec<(Asker, u64)>,
        /// The launches of the nodes the leader lost ([`InDoubt`]).
        #[serde(default)]
        in_doubt: Vec<InDoubt>,
        /// What each pending stop names and the leases of lost nodes it awaits, by asker and
        /// request ([`PendingStop`]).
        #[serde(default)]
        stop_leases: Vec<StopLeaseHandoff>,
        /// The lease the members that join from now on run their processes under; the next
        /// image grants its own (`Daemon::resume`), and a failed exec goes on with this one.
        #[serde(default = "super::lease::default_node_lease")]
        node_lease: std::time::Duration,
        /// The claims' and processes' descriptors follow the members'.
        local: Box<LocalHandoff>,
    },
    Member {
        /// The leader's connection, whose descriptor comes first.
        leader: ConnectionHandoff,
        /// The version of the engine interface the leader's connection agreed on at the join.
        version: u32,
        /// The lease the member runs its processes under, as it stands ([`Lease`]); `None` for a
        /// member that holds none.
        #[serde(default)]
        lease: Option<Lease>,
        local: Box<LocalHandoff>,
    },
}

/// What a pending stop names and the leases of lost nodes it awaits, beside its reply in the
/// leader's handoff.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct StopLeaseHandoff {
    asker: Asker,
    request: u64,
    group: String,
    generation: Option<u64>,
    until: Option<u64>,
    fenced: Vec<u64>,
}

impl ServiceHandoff {
    /// Whether the service is a leader's that accepts no other node: one started as the only
    /// node of its deployment, whose next image binds its [`super::Network`] when the
    /// configuration it serves with lists several.
    pub(crate) fn leads_alone(&self) -> bool {
        matches!(self, Self::Leader { joins: None, .. })
    }

    /// The port of the join listener of a leader that accepts other nodes, which its readiness
    /// record states.
    pub(crate) fn join_port(&self) -> Option<u16> {
        match self {
            Self::Leader {
                joins: Some(endpoint),
                ..
            } => endpoint.port(),
            _ => None,
        }
    }

    /// The storage server's state the handoff carries, once the node started one: what the next
    /// image checks it reads before it goes on with anything.
    pub(crate) fn storage_state(&self) -> Option<&[u8]> {
        let (Self::Leader { local, .. } | Self::Member { local, .. }) = self;
        ClaimHolder::storage_state(&local.claims)
    }

    /// The process id of the process this node supervises as launch generation `generation` of
    /// `group`'s rank `rank`, when it supervises one: what the next image states of an engine it
    /// adopts.
    pub(crate) fn pid(&self, group: &str, rank: u32, generation: u64) -> Option<u32> {
        let (Self::Leader { local, .. } | Self::Member { local, .. }) = self;
        local
            .processes
            .processes
            .iter()
            .find(|process| {
                process.group == group && process.rank == rank && process.generation == generation
            })
            .map(|process| process.pid)
    }
}

/// A connection's state, its descriptor travelling apart.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct ConnectionHandoff {
    unix: bool,
    received: Vec<u8>,
}

impl ConnectionHandoff {
    fn of(connection: &SocketHandoff) -> Self {
        Self {
            unix: connection.unix,
            received: connection.received.clone(),
        }
    }

    fn resume(self, descriptor: OwnedFd) -> anyhow::Result<Connection> {
        Ok(Connection::resume(SocketHandoff {
            descriptor,
            unix: self.unix,
            received: self.received,
        })?)
    }
}

/// A connection of the process socket, its descriptor travelling apart: its identity and the role
/// its hello gave it, which the next image keeps.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct PeerHandoff {
    id: u64,
    role: Role,
    /// The version of the engine interface the connection agreed on, which the next image goes
    /// on speaking on it.
    version: u32,
    connection: ConnectionHandoff,
}

/// A member's connection, its descriptor travelling apart.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct MemberHandoff {
    node_rank: u32,
    host: String,
    address: String,
    /// The version of the engine interface the member's join agreed on.
    version: u32,
    connection: ConnectionHandoff,
    /// The launches it started and has not reported ended.
    #[serde(default)]
    started: Vec<InDoubt>,
    /// The term of the member's lease, and when the leader last heard it.
    #[serde(default)]
    lease: Option<std::time::Duration>,
    #[serde(default)]
    heard: u64,
    #[serde(default)]
    supports_exec: bool,
}

/// The handoff of the supervisor's processes and the node's claims.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct LocalHandoff {
    claims: claims::Handoff,
    claim_descriptors: usize,
    processes: ProcessesHandoff,
    process_descriptors: usize,
    address: Option<IpAddr>,
}

impl LeaderService {
    /// Whether every connection of the service can pass on now: none has frames left to write or
    /// descriptors left to take.
    fn passes_on(&self) -> bool {
        self.peers.values().all(|peer| peer.connection.passes_on())
            && self
                .members
                .iter()
                .all(|member| member.connection.passes_on())
    }

    /// The handoff of everything the service holds, with the updater's ends it held, which a
    /// failed exec gives back to it ([`super::Daemon::take_back`]).
    ///
    /// # Errors
    ///
    /// Gives the service back unchanged with why (the inner `Err`) when a descriptor of its
    /// processes or claims cannot be made: that part is handed over first, and changes nothing
    /// when it fails. The connections hand over afterwards, which fails (the outer `Err`) only
    /// for a connection with frames to write, which the handoff began only without
    /// ([`Self::passes_on`]).
    fn hand_over(mut self) -> anyhow::Result<Result<Passed, (Box<Self>, anyhow::Error)>> {
        let mut local_descriptors = Vec::new();
        match self.local.hand_over(&mut local_descriptors) {
            Ok(local) => self.pass_connections(local, local_descriptors).map(Ok),
            Err(error) => Ok(Err((Box::new(self), error))),
        }
    }

    /// Hands every connection of the service over after its local part `local`, whose
    /// descriptors `local_descriptors` follow the connections'.
    fn pass_connections(
        self,
        local: LocalHandoff,
        local_descriptors: Vec<OwnedFd>,
    ) -> anyhow::Result<Passed> {
        let Self {
            host,
            previous_host,
            local: _,
            listener,
            joins,
            members,
            nodes,
            peers,
            next_connection,
            // The links follow from the roles that are passed on.
            links: _,
            stops,
            pending: _,
            // A spawn in flight is the next image's to learn of: the updater it serves records the
            // engines the previous image's daemon adopted.
            spawning: _,
            in_doubt,
            // A held request is a step of a start this daemon asked for itself (its engine control
            // or its updater), which the exec ends with this image.
            held: _,
            // The next image makes its own updater's ends when it resumes (`ProcessCommands`); an
            // exec that does not happen gives these back to the service.
            updater,
            handover: _,
            next_member_exec: _,
            member_exec: _,
        } = self;
        let (listener_descriptor, endpoint) = listener.hand_over();
        let mut descriptors = vec![listener_descriptor];
        let node_lease = joins
            .as_ref()
            .map_or_else(super::lease::default_node_lease, |joins| joins.lease);
        let joins = joins.map(|joins| {
            let (descriptor, endpoint) = joins.hand_over();
            descriptors.push(descriptor);
            endpoint
        });
        let mut peer_handoffs = Vec::with_capacity(peers.len());
        for (id, peer) in peers {
            let connection = peer.connection.hand_over()?;
            peer_handoffs.push(PeerHandoff {
                id,
                role: peer.role,
                version: peer.version,
                connection: ConnectionHandoff::of(&connection),
            });
            descriptors.push(connection.descriptor);
        }
        let mut member_handoffs = Vec::with_capacity(members.len());
        for member in members {
            let connection = member.connection.hand_over()?;
            member_handoffs.push(MemberHandoff {
                node_rank: member.node_rank,
                host: member.host,
                address: member.address,
                version: member.version,
                connection: ConnectionHandoff::of(&connection),
                started: member.started,
                lease: member.lease,
                heard: member.heard,
                supports_exec: member.supports_exec,
            });
            descriptors.push(connection.descriptor);
        }
        // The claims' and processes' descriptors follow the members'.
        descriptors.extend(local_descriptors);
        let handoff = (
            ServiceHandoff::Leader {
                host,
                previous_host,
                listener: endpoint,
                joins,
                peers: peer_handoffs,
                next_connection,
                members: member_handoffs,
                nodes: nodes.iter().map(prost::Message::encode_to_vec).collect(),
                stopping: stops
                    .iter()
                    .filter(|(_, pending)| !pending.here)
                    .map(|(key, _)| *key)
                    .collect(),
                stop_leases: stops
                    .iter()
                    .map(|((asker, request), pending)| StopLeaseHandoff {
                        asker: *asker,
                        request: *request,
                        group: pending.group.clone(),
                        generation: pending.generation,
                        until: pending.until,
                        fenced: pending.fenced.clone(),
                    })
                    .collect(),
                stops: stops
                    .into_iter()
                    .map(|((asker, request), pending)| {
                        (
                            asker,
                            request,
                            pending.reply.encode_to_vec(),
                            pending.awaiting,
                        )
                    })
                    .collect(),
                in_doubt,
                node_lease,
                local: Box::new(local),
            },
            descriptors,
        );
        Ok(Passed {
            handoff: handoff.0,
            descriptors: handoff.1,
            updater: Some(updater),
        })
    }
}

/// How a service thread's serving ended.
pub(crate) enum Ended {
    /// It stopped, ending every process it supervised.
    Stopped,
    /// It stopped for an exec, passing on everything it served.
    Passed(Box<Passed>),
    /// Its handoff for an exec failed with nothing passed on: it is to go on serving.
    Refused(Refused),
    /// A member daemon received a planned leader handover payload without stopping its processes.
    Handover(Box<IncomingHandover>),
    /// A member daemon received an in-place exec request from the leader.
    MemberExec(Box<IncomingMemberExec>),
    /// A member daemon received notice that its previous exec committed and may drop its backup.
    MemberExecCommit(Box<MemberState>),
    /// A member daemon received a rollback request from the leader to return to its previous image.
    MemberExecRollback { id: u64, state: Box<MemberState> },
}

/// A service whose handoff failed before it passed anything on: why, and the service itself,
/// which goes on serving every process and connection it held ([`Refused::serving`]).
pub(crate) struct Refused {
    pub(crate) error: anyhow::Error,
    pub(crate) serving: Serving,
}

/// A service ready to go on serving until the stop it is given.
pub(crate) type Serving = Box<dyn FnOnce(&mut Stop) -> anyhow::Result<Ended> + Send>;

/// What a service thread passes on when it stops for an exec: its handoff, the descriptors it
/// names in order, and, on the leader, the updater's ends it held, which an exec that does not
/// happen gives back to it.
pub(crate) struct Passed {
    pub(crate) handoff: ServiceHandoff,
    pub(crate) descriptors: Vec<OwnedFd>,
    pub(crate) updater: Option<Updater>,
}

/// Goes on with the service the previous image passed on, with its descriptors in the handoff's
/// order, until `stop`: on the leader with the updater's ends `updater`, naming its node `host`,
/// as the configuration this image serves with does.
///
/// A leader given `network` ([`super::Network`]) accepted no other node and leads several from
/// now on: it joins nodes at its join listener, serves its process socket on its address, the
/// connections that already waited at the previous one becoming its connections, and its node is
/// reached at that address. Every connection, process and claim it held goes on as it was.
pub(crate) fn resume(
    host: String,
    handoff: ServiceHandoff,
    descriptors: Vec<OwnedFd>,
    updater: Updater,
    network: Option<super::Network>,
    adopted_launches: Vec<proto::config::EngineArgs>,
    stop: &mut Stop,
) -> anyhow::Result<Ended> {
    let mut descriptors = descriptors.into_iter();
    let mut next = || {
        descriptors
            .next()
            .ok_or_else(|| anyhow::anyhow!("the service's handoff lacks a descriptor"))
    };
    match handoff {
        ServiceHandoff::Leader {
            // The node's name follows the configuration this image serves with (`host`), which
            // an update that makes it the leader of several nodes changes to its entry of `hosts`.
            host: prev_host,
            previous_host,
            listener: endpoint,
            joins,
            peers,
            next_connection,
            members,
            nodes,
            stops,
            stopping,
            in_doubt,
            stop_leases,
            node_lease,
            local,
        } => {
            let mut listener = Listener::resume(next()?, &endpoint)?;
            let mut joins = joins
                .map(|endpoint| {
                    anyhow::Ok(Joins::new(
                        Listener::resume(next()?, &endpoint)?,
                        node_lease,
                        super::JOIN_WAIT,
                        None,
                    ))
                })
                .transpose()?;
            let mut adopted = HashMap::new();
            let mut links = Links::default();
            for handoff in peers {
                links.insert(handoff.role, handoff.id);
                adopted.insert(
                    handoff.id,
                    Peer {
                        connection: handoff.connection.resume(next()?)?,
                        role: handoff.role,
                        version: handoff.version,
                    },
                );
            }
            let mut adopted_members = Vec::with_capacity(members.len());
            for member in members {
                adopted_members.push(Membership {
                    node_rank: member.node_rank,
                    host: member.host,
                    address: member.address,
                    version: member.version,
                    connection: member.connection.resume(next()?)?,
                    forwarded: Vec::new(),
                    started: member.started,
                    lease: member.lease,
                    heard: member.heard,
                    rejoin_handover: None,
                    supports_exec: member.supports_exec,
                });
            }
            let mut rest: std::vec::IntoIter<OwnedFd> = descriptors.collect::<Vec<_>>().into_iter();
            let mut local = Local::adopt(host.clone(), *local, &mut rest, &adopted_launches)?;
            let deployment = local.claims.deployment().to_owned();
            if let Some(joins) = &mut joins {
                joins.deployment = Some(deployment.clone());
            }
            let mut next_connection = next_connection;
            if let Some(network) = network {
                anyhow::ensure!(
                    joins.is_none(),
                    "the leader accepts other nodes already: it binds no other join listener"
                );
                // A connection that reached the previous process socket before it closes is
                // served as every other one; later ones reach the socket on the node's address.
                while let Some(connection) = listener.try_accept()? {
                    adopted.insert(
                        next_connection,
                        Peer {
                            connection,
                            role: Role::Greeting,
                            version: 0,
                        },
                    );
                    next_connection += 1;
                }
                tracing::info!(
                    processes = %network.processes.endpoint(),
                    join = %network.join.endpoint(),
                    address = %network.address,
                    "the leader accepts the deployment's other nodes from now on"
                );
                listener = network.processes;
                joins = Some(Joins::new(
                    network.join,
                    node_lease,
                    super::JOIN_WAIT,
                    Some(deployment),
                ));
                local.reach(network.address);
            }
            let mut nodes = nodes
                .iter()
                .map(|node| Node::decode(node.as_slice()))
                .collect::<Result<Vec<_>, _>>()?;
            let previous_host = if prev_host != host {
                Some(prev_host)
            } else {
                previous_host
            };
            // The leader is node rank 0, named and reached as this image's configuration states.
            let leader_storage_tcp = local.claims.current_endpoint();
            for node in nodes.iter_mut().filter(|node| node.node_rank == 0) {
                node.host.clone_from(&host);
                node.address = local
                    .address
                    .map(|address| address.to_string())
                    .unwrap_or_default();
                if let Some(tcp) = &leader_storage_tcp {
                    node.storage_tcp.clone_from(tcp);
                }
            }
            let stops = stops
                .into_iter()
                .map(|(asker, request, reply, awaiting)| {
                    let lease = stop_leases
                        .iter()
                        .find(|lease| (lease.asker, lease.request) == (asker, request));
                    Ok((
                        (asker, request),
                        PendingStop {
                            reply: Reply::decode(reply.as_slice())?,
                            here: !stopping.contains(&(asker, request)),
                            awaiting,
                            group: lease.map(|lease| lease.group.clone()).unwrap_or_default(),
                            generation: lease.and_then(|lease| lease.generation),
                            until: lease.and_then(|lease| lease.until),
                            fenced: lease.map(|lease| lease.fenced.clone()).unwrap_or_default(),
                        },
                    ))
                })
                .collect::<anyhow::Result<HashMap<_, _>>>()?;
            tracing::info!(
                connections = adopted.len(),
                members = adopted_members.len(),
                "the service goes on from the previous daemon"
            );
            run_leader(
                LeaderService {
                    host,
                    previous_host,
                    local,
                    listener,
                    joins,
                    members: adopted_members,
                    nodes,
                    peers: adopted,
                    next_connection,
                    links,
                    stops,
                    pending: HashMap::new(),
                    spawning: HashMap::new(),
                    in_doubt,
                    held: Vec::new(),
                    updater,
                    handover: None,
                    next_member_exec: 1,
                    member_exec: None,
                },
                stop,
            )
        }
        ServiceHandoff::Member {
            leader,
            version,
            lease,
            local,
        } => {
            let leader = leader.resume(next()?)?;
            let mut rest: std::vec::IntoIter<OwnedFd> = descriptors.collect::<Vec<_>>().into_iter();
            let local = Local::adopt(host, *local, &mut rest, &adopted_launches)?;
            tracing::info!("the service goes on from the previous daemon");
            serve_member(local, leader, version, lease, stop)
        }
    }
}

/// The version of the engine interface this daemon serves the hello `hello` in, the newest both
/// windows hold (this daemon's, [`super::engine_window`]), or why it is refused: the windows
/// share no version, or the peer is of the wrong kind for the socket it reached.
pub(crate) fn agreement(
    hello: &Hello,
    accepts: impl Fn(&hello::Peer) -> bool,
) -> Result<u32, Refusal> {
    let version = proto::agree(hello.oldest, hello.newest, super::engine_window())
        .map_err(Refusal::of_versions)?;
    match &hello.peer {
        Some(peer) if accepts(peer) => Ok(version),
        _ => Err(Refusal::because(Reason::Unserved(Unserved {}))),
    }
}

fn failed(request: &Request, error: String) -> Reply {
    Reply {
        id: request.id,
        error,
        kind: None,
        lost: false,
    }
}

fn downstream_reply(reply: Reply) -> Downstream {
    Downstream {
        kind: Some(downstream::Kind::Reply(reply)),
    }
}

fn downstream_exit(exit: proto::process::Exit) -> Downstream {
    Downstream {
        kind: Some(downstream::Kind::Event(Event {
            kind: Some(event::Kind::Exit(exit)),
        })),
    }
}

/// A `pollfd` that waits for `descriptor` to turn readable.
pub(crate) fn readable(descriptor: RawFd) -> libc::pollfd {
    libc::pollfd {
        fd: descriptor,
        events: libc::POLLIN,
        revents: 0,
    }
}
