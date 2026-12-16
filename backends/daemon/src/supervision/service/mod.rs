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
//! a supervised process's exit (each process's pidfd turns readable), the end
//! of the node's Storage Server start, or the service's waker, which every
//! other thread fires once it passed the thread work (a command, a request, an
//! ended preparation, a stop). The Storage Server's start (its bind, the host's
//! transfer calibration and its construction) runs on a thread of its own, and
//! the claims that need it wait for it while this thread answers heartbeats and
//! connections. No request waits behind another node's, and nothing is
//! observed by a clock.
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
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};

use anyhow::Context as _;
use prost::Message as _;
use proto::process::refusal::Reason;
use proto::process::{
    self, Downstream, Event, Exited, Forwarded, FromMember, HandoverDone, HandoverPart,
    HandoverReply, HandoverStatus, Heartbeat, Hello, Interface, LeaderExec, MemberExec,
    MemberExecCommit, MemberExecReply, MemberExecRollback, Node, NodeSpans, NodesKnown, Redirect,
    Refusal, Released, Renewal, Replied, Reply, Request, SourceCopied, Spawned, Stopped, ToMember,
    Unnumbered, Unserved, Upstream, Welcome, downstream, event, from_member, hello, reply, request,
    to_member, upstream,
};
use service::{Checkpointable as _, Connection, FdTable, Listener, ListenerSnapshot, Waker};

use crate::supervision::claims::{self, StorageNode};
pub(crate) use renewal::LeaseRenewer;

use crate::supervision::lease::Lease;
use crate::supervision::supervisor::{
    ExitTargets, LiveProcess, PreviousImage, Requester, SpawnOutcome, Supervisor,
    SupervisorSnapshot, Termination, claimant_from_wire, owner_to_wire,
};
use crate::supervision::{EngineHello, Start};

mod checkpoint;
mod collective;
mod leader;
mod renewal;
mod storage_ops;

use storage_ops::{QueuedStorage, StorageOutcome, StorageQueue};

pub(crate) use checkpoint::{
    Ended, LocalSnapshot, Refused, ServiceSnapshot, StoppedService, restore,
};
use leader::Held;
pub(crate) use leader::{LeaderStart, serve_leader};

/// What the service thread reads its stop from, and the waker every other thread fires once it
/// passed the thread work.
pub(crate) struct Stop {
    pub(crate) requested: Arc<AtomicBool>,
    /// Set to stop for an exec: the thread checkpoints what it serves instead of ending its
    /// processes.
    pub(crate) checkpoint: Arc<AtomicBool>,
    /// Fired by a stop, a command or request the daemon sends, and a preparation that ended.
    pub(crate) waker: Waker,
}

impl Stop {
    pub(crate) fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    fn checkpoint(&self) -> bool {
        self.checkpoint.load(Ordering::Acquire)
    }
}

/// The local part of the process interface: the supervisor and the claims
/// of this node.
pub(crate) struct Local {
    pub(crate) supervisor: Supervisor,
    storage: StorageQueue,
    /// This node's address other nodes reach; `None` on a single node.
    pub(crate) address: Option<IpAddr>,
    /// Cached end-sorted span snapshots so multi-page `Spans` queries read the daemon and
    /// Storage Server rings once instead of on every page.
    pub(crate) span_pager: service::span::SpanCursor,
    /// The descriptions of epoch updates' targets running on this node (`process::Describe`),
    /// each replied to once its process ended ([`Local::described`]).
    descriptions: crate::supervision::describe::Descriptions,
    /// The claims of this node that await its Storage Server's start, in arrival order, each
    /// with whom it is served for, who asked and its request's id: they are made once the server
    /// serves, or refused with why it did not start ([`Local::settled`]). Empty but while the
    /// server starts, which no handover to the daemon's successor passes ([`StorageNode::handoff`]).
    awaiting: Vec<(storage::Claimant, Requester, u64, process::Claim)>,
    /// Replies produced synchronously when queuing a storage op failed (e.g. `admit` error),
    /// drained on the next [`Local::settled`] pass.
    storage_replies: Vec<(Requester, Reply)>,
    /// Path to the node GPU registration lock file (`gpus::node()` in production; isolated per
    /// daemon in tests).
    gpus_path: std::path::PathBuf,
}

impl Local {
    /// This node's local part: its supervisor and claims, and its address other nodes reach
    /// (`None` on a single node).
    pub(crate) fn new(
        supervisor: Supervisor,
        claims: StorageNode,
        address: Option<IpAddr>,
    ) -> Self {
        Self {
            supervisor,
            storage: StorageQueue::new(claims),
            address,
            span_pager: service::span::SpanCursor::new(),
            descriptions: crate::supervision::describe::Descriptions::default(),
            awaiting: Vec::new(),
            storage_replies: Vec::new(),
            gpus_path: super::gpus::node(),
        }
    }

    /// Whether this node's local state can checkpoint now: no supervised spawns or off-thread
    /// storage operations are in flight or queued.
    pub(crate) fn can_checkpoint(&self) -> bool {
        self.supervisor.can_checkpoint() && self.storage.is_idle()
    }

    /// The deployment this node serves.
    pub(crate) fn deployment(&self) -> &str {
        &self.storage.meta().deployment
    }

    /// Negotiated Storage Server protocol version, if a claim has been established.
    pub(crate) fn storage_version(&self) -> Option<u32> {
        self.storage.meta().version
    }

    /// Current TCP endpoint of this node's Storage Server, when already serving peers.
    pub(super) fn current_storage_endpoint(&self) -> Option<String> {
        self.storage.meta().current_endpoint.clone()
    }

    /// Deployment peer secret if already issued or received.
    pub(super) fn current_peer_secret(&self) -> Option<storage::protocol::PeerSecret> {
        self.storage.meta().peer_secret
    }

    /// Default Storage Server settings in wire form.
    pub(super) fn default_storage_settings(&self) -> proto::process::StorageSettings {
        self.storage.meta().default_settings.clone()
    }

    /// Deployment peer secret, issuing a fresh 32-byte random secret if not yet set.
    pub(super) fn peer_secret(&mut self) -> anyhow::Result<storage::protocol::PeerSecret> {
        self.storage.peer_secret()
    }

    /// Suppresses Storage Server child restarts during shutdown without blocking the service loop.
    pub(super) fn begin_stopping(&mut self) {
        self.storage.begin_stopping();
    }

    /// Commits this node's Storage Server and claim connection to the running image.
    pub(super) fn commit_storage(&mut self) {
        self.storage.enqueue(QueuedStorage::Commit);
        let immediate = self
            .storage
            .pump(&mut self.awaiting, self.supervisor.has_idle_retained_gpus());
        self.storage_replies.extend(immediate);
    }

    /// Switches the node's Storage Server over to a successor process; refuses while a storage
    /// operation is running off-thread.
    pub(crate) fn switch_storage(
        &mut self,
        channel: std::os::unix::net::UnixStream,
    ) -> anyhow::Result<Option<Receiver<Result<(), String>>>> {
        let claims = self.storage.claims_mut().context(
            "a storage operation is in flight: the daemon switches storage once it finishes",
        )?;
        claims.switch_storage(channel)
    }

    /// Takes back the Storage Server returned by a successor that did not proceed.
    pub(crate) fn take_storage_back(&mut self, storage: storage_server::Storage) {
        if let Some(claims) = self.storage.claims_mut() {
            claims.take_storage_back(storage);
            self.storage.refresh_meta();
        } else {
            // Unreachable in practice because `switch_storage` requires idle storage; if ever
            // called while busy, finish the worker before reclaiming storage.
            let _ = self.storage.finish_blocking();
            if let Some(claims) = self.storage.claims_mut() {
                claims.take_storage_back(storage);
                self.storage.refresh_meta();
            }
        }
    }

    /// Adopts leader storage settings and peer secret when a member promotes to leader.
    pub(crate) fn promote_storage_to_leader(
        &mut self,
        peer_secret: Option<[u8; 32]>,
        settings: storage::Settings,
        remote_pages: bool,
        address: Option<IpAddr>,
    ) {
        if let Some(claims) = self.storage.claims_mut() {
            claims.promote_to_leader(peer_secret, settings, remote_pages, address);
            self.storage.refresh_meta();
        }
    }

    /// Overrides the GPU registration lock file path inspected by `GpusQuery` (used by tests that
    /// isolate each daemon's registration file).
    pub(crate) fn with_gpus_path(mut self, path: std::path::PathBuf) -> Self {
        self.gpus_path = path;
        self
    }

    /// Checkpoints the supervisor's processes and this node's claims into `fds`.
    ///
    /// # Errors
    ///
    /// Fails when a descriptor cannot be made or a storage operation is still in flight. The
    /// supervisor then keeps every process, and the claims are restored from their snapshot so the
    /// service goes on serving them.
    fn checkpoint_in_place(&mut self, fds: &mut FdTable) -> anyhow::Result<LocalSnapshot> {
        anyhow::ensure!(
            self.storage.is_idle(),
            "a storage operation is in flight: the daemon checkpoints once it finishes"
        );
        let claims_node = self
            .storage
            .claims_mut()
            .context("storage slot not idle at checkpoint")?;
        let claims = claims_node.checkpoint_in_place(fds)?;
        let processes = match self.supervisor.checkpoint_in_place(fds) {
            Ok(snap) => snap,
            Err(error) => {
                let node = self.supervisor.host().to_owned();
                let storage = claims_node.take_switched_storage();
                match StorageNode::restore_with_storage(claims, fds, node, self.address, storage) {
                    Ok(restored) => {
                        *claims_node = restored;
                        self.storage.refresh_meta();
                    }
                    Err(again) => {
                        return Err(anyhow::Error::new(error).context(format!(
                            "checkpointing the processes; the claims could not be restored: \
                             {again:#}"
                        )));
                    }
                }
                return Err(anyhow::Error::new(error).context("checkpointing the processes"));
            }
        };
        Ok(LocalSnapshot {
            claims,
            processes,
            address: self.address,
        })
    }

    /// Has the other nodes reach this node at `address` from now on, as a leader that begins to
    /// lead several nodes ([`super::Network`]): the sockets it reserves for a world that spans
    /// hosts are bound there, and its Storage Server is reached there.
    fn reach(&mut self, address: IpAddr) {
        self.address = Some(address);
        if let Some(claims) = self.storage.claims_mut() {
            claims.reach(address);
            self.storage.refresh_meta();
        }
    }

    /// Restores [`Local`] from [`LocalSnapshot`] and `fds`, with `storage`, the storage server
    /// switched over before the boundary, and reconciles GPU retention against the server.
    fn restore_from(
        host: String,
        snap: LocalSnapshot,
        fds: &mut FdTable,
        storage: Option<storage_server::Storage>,
        previous: Option<PreviousImage>,
        window: super::VersionWindow,
    ) -> anyhow::Result<Self> {
        let supervisor = Supervisor::restore(snap.processes, fds, &host)?
            .with_previous(previous)
            .with_window(window);
        let claims =
            StorageNode::restore_with_storage(snap.claims, fds, host, snap.address, storage)?;
        let mut local = Self::new(supervisor, claims, snap.address);
        local.reconcile_retention_sync();
        Ok(local)
    }

    /// Synchronous retention reconciliation used once during startup restoration (before entering
    /// the live heartbeat service loop).
    fn reconcile_retention_sync(&mut self) {
        if let Some(claims) = self.storage.claims_mut()
            && let Some(retained) = claims.retained_storage()
        {
            self.supervisor.reconcile_retention(&retained);
        }
    }

    /// Polls supervised exits and schedules off-thread GPU retention reconciliation against the
    /// Storage Server whenever an exit leaves GPUs pinned solely by retention.
    pub(super) fn exits(&mut self) -> Vec<(ExitTargets, Termination)> {
        let exits = self.supervisor.exits();
        if !exits.is_empty() && self.supervisor.has_idle_retained_gpus() {
            self.storage.request_reconcile();
            let immediate = self
                .storage
                .pump(&mut self.awaiting, self.supervisor.has_idle_retained_gpus());
            self.storage_replies.extend(immediate);
        }
        exits
    }

    /// Replies to one request for this node, served for `owner` as `asker` asked: a launch's exit
    /// report goes to its asker.
    ///
    /// `None` for a stop, which is replied to once the processes it ended were reaped: its reply
    /// then comes from [`Supervisor::stopped`]. `None` too for a claim while this node's Storage
    /// Server starts: its reply then comes from [`Local::settled`].
    fn reply(
        &mut self,
        owner: storage::Claimant,
        asker: Requester,
        request: &Request,
    ) -> Option<Reply> {
        let mut reply = Reply {
            id: request.id,
            ..Reply::default()
        };
        match &request.kind {
            Some(request::Kind::Spawn(spawn)) => {
                match self
                    .supervisor
                    .spawn_or_defer(owner, asker, request.id, spawn)
                {
                    Ok(SpawnOutcome::Spawned(pid)) => {
                        reply.kind = Some(reply::Kind::Spawned(Spawned { pid }));
                    }
                    Ok(SpawnOutcome::Pending) => return None,
                    Err(error) => reply.error = error,
                }
            }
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
                let owner = reserve.engine.map_or(owner, storage::Claimant::Engine);
                match self.supervisor.reserve(owner, reserve, self.address) {
                    Ok(reserved) => reply.kind = Some(reply::Kind::Reserved(reserved)),
                    Err(error) => reply.error = error,
                }
            }
            Some(request::Kind::Claim(claim)) => {
                self.enqueue_storage(QueuedStorage::Claim {
                    owner,
                    asker,
                    id: request.id,
                    claim: claim.clone(),
                    admitted: false,
                });
                return None;
            }
            Some(request::Kind::PublishEpochs(publish)) => {
                self.enqueue_storage(QueuedStorage::PublishEpochs {
                    asker,
                    id: request.id,
                    publish: publish.clone(),
                });
                return None;
            }
            Some(request::Kind::GiveUpEpochs(give_up)) => {
                self.enqueue_storage(QueuedStorage::GiveUpEpochs {
                    asker,
                    id: request.id,
                    give_up: give_up.clone(),
                });
                return None;
            }
            Some(request::Kind::KeepWeights(keep)) => {
                self.enqueue_storage(QueuedStorage::KeepWeights {
                    asker,
                    id: request.id,
                    keep: keep.clone(),
                });
                return None;
            }
            Some(request::Kind::Usage(query)) => {
                self.enqueue_storage(QueuedStorage::Usage {
                    asker,
                    id: request.id,
                    query: query.clone(),
                });
                return None;
            }
            Some(request::Kind::ThrottleTransfers(throttle)) => {
                self.enqueue_storage(QueuedStorage::ThrottleTransfers {
                    asker,
                    id: request.id,
                    throttle: throttle.clone(),
                });
                return None;
            }
            Some(request::Kind::ExpirePending(expire)) => {
                self.enqueue_storage(QueuedStorage::ExpirePending {
                    asker,
                    id: request.id,
                    expire: expire.clone(),
                });
                return None;
            }
            Some(request::Kind::ConfigureStorage(configure)) => {
                let settings = configure
                    .storage
                    .as_ref()
                    .context("the request states no settings")
                    .and_then(|stated| {
                        storage::Settings::try_from(stated)
                            .map_err(anyhow::Error::msg)
                            .context("reading the Storage Server settings")
                    });
                match settings {
                    Ok(settings) => {
                        self.enqueue_storage(QueuedStorage::ConfigureStorage {
                            asker,
                            id: request.id,
                            deployment: configure.deployment.clone(),
                            settings,
                        });
                        return None;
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
                if query.deployment != self.deployment() {
                    reply.error = format!(
                        "this node's daemon serves deployment {}, not {}",
                        self.deployment(),
                        query.deployment
                    );
                } else if let Some(cached) = self.span_pager.take_page(query.since, page_bytes) {
                    match cached {
                        Ok((spans, next)) => {
                            reply.kind = Some(reply::Kind::Spans(NodeSpans { spans, next }));
                        }
                        Err(error) => reply.error = format!("{error:#}"),
                    }
                } else {
                    let cutoff = service::span::now();
                    self.enqueue_storage(QueuedStorage::Spans {
                        asker,
                        id: request.id,
                        deployment: query.deployment.clone(),
                        since: query.since,
                        cutoff,
                        page_bytes,
                    });
                    return None;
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
            // A description runs as a process of its own, whose end replies to it
            // ([`Local::described`]).
            Some(request::Kind::Describe(describe)) => {
                match self.describe((asker, request.id), describe) {
                    Ok(()) => return None,
                    Err(error) => reply.error = error,
                }
            }
            Some(request::Kind::Gpus(query)) => {
                reply.kind = Some(reply::Kind::Gpus(super::gpus::node_gpus_report(
                    &query.host,
                    &self.gpus_path,
                    self.supervisor.devices(),
                )));
            }
            Some(request::Kind::Nodes(_)) => {
                reply.error = "the leader replies for the deployment's nodes".to_owned();
            }
            None => reply.error = "an empty request".to_owned(),
        }
        Some(reply)
    }

    /// Starts the description `describe` asks for, request `id` of `asker`: the target's launch
    /// it carries, which reads the weights this node's Storage Server retains. A node whose
    /// Storage Server does not serve (no engine of it claimed yet, as on a host the target joins)
    /// retains no weights, and its description reads none; nothing starts the server for it.
    fn describe(
        &mut self,
        (asker, id): (Requester, u64),
        describe: &process::Describe,
    ) -> Result<(), String> {
        let launch: proto::config::EngineArgs = serde_json::from_slice(&describe.launch)
            .map_err(|error| format!("reading the target's launch: {error}"))?;
        let socket = if self.storage.meta().serving {
            let socket = match self.storage.claims_mut() {
                Some(claims) => claims.socket().map_err(|error| format!("{error:#}"))?,
                None => self
                    .storage
                    .meta()
                    .socket
                    .clone()
                    .ok_or_else(|| "storage socket path unavailable".to_owned())?,
            };
            Some(socket.to_string_lossy().into_owned())
        } else {
            None
        };
        let describing = proto::config::Describing { launch, socket };
        let image = self.supervisor.image().to_path_buf();
        self.descriptions.start(&image, (asker, id), &describing)
    }

    /// The replies of the descriptions that ended on this node since the last call.
    fn described(&self) -> Vec<(Requester, Reply)> {
        self.descriptions.ended()
    }

    /// Queues one storage RPC and starts it immediately off-thread when the storage worker is idle.
    fn enqueue_storage(&mut self, op: QueuedStorage) {
        self.storage.enqueue(op);
        let immediate = self
            .storage
            .pump(&mut self.awaiting, self.supervisor.has_idle_retained_gpus());
        self.storage_replies.extend(immediate);
    }

    /// Applies one completed off-thread [`StorageOutcome`] on the service thread, updating
    /// supervisor retention and returning any protocol [`Reply`] to deliver.
    fn apply_storage_outcome(&mut self, outcome: StorageOutcome) -> Option<(Requester, Reply)> {
        match outcome {
            StorageOutcome::Claimed {
                owner,
                asker,
                claim,
                reply,
                succeeded,
                retention,
            } => {
                if succeeded {
                    self.supervisor.storage_claimed(owner, &claim);
                }
                if let Some(retained) = retention {
                    self.supervisor.reconcile_retention(&retained);
                }
                Some((asker, reply))
            }
            StorageOutcome::Replied { asker, reply } => Some((asker, reply)),
            StorageOutcome::Spans {
                asker,
                id,
                since,
                cutoff,
                page_bytes,
                result,
            } => {
                let mut reply = Reply {
                    id,
                    ..Reply::default()
                };
                let paged = result.and_then(|mut spans| {
                    let mut daemon =
                        service::span::spans_in(&service::span::records(), since, Some(cutoff));
                    spans.append(&mut daemon);
                    let (spans, next) = self
                        .span_pager
                        .start_snapshot(spans, since, cutoff, page_bytes)?;
                    Ok(NodeSpans { spans, next })
                });
                match paged {
                    Ok(spans) => reply.kind = Some(reply::Kind::Spans(spans)),
                    Err(error) => reply.error = format!("{error:#}"),
                }
                Some((asker, reply))
            }
            StorageOutcome::Reconciled(retention) => {
                if let Some(retained) = retention {
                    self.supervisor.reconcile_retention(&retained);
                }
                None
            }
            StorageOutcome::Committed => None,
        }
    }

    /// Collects replies from completed off-thread storage operations and settles `"storage-start"`
    /// when finished, launching the next queued storage RPC off-thread without blocking the
    /// service loop.
    fn settled(&mut self) -> Vec<(Requester, Reply)> {
        let mut replies = std::mem::take(&mut self.storage_replies);
        if let Some(outcome) = self.storage.take_completed()
            && let Some(replied) = self.apply_storage_outcome(outcome)
        {
            replies.push(replied);
        }
        if let Some(claims) = self.storage.claims_mut()
            && let Some(started) = claims.settle()
        {
            self.storage.refresh_meta();
            let awaiting = std::mem::take(&mut self.awaiting);
            match started {
                Ok(()) => {
                    // Preserve original arrival order ahead of any later queued ops.
                    for (owner, asker, id, claim) in awaiting.into_iter().rev() {
                        self.storage.enqueue_front(QueuedStorage::Claim {
                            owner,
                            asker,
                            id,
                            claim,
                            admitted: true,
                        });
                    }
                }
                Err(error) => {
                    for (_, asker, id, _) in awaiting {
                        replies.push((
                            asker,
                            Reply {
                                id,
                                error: error.clone(),
                                ..Reply::default()
                            },
                        ));
                    }
                }
            }
        }
        replies.extend(
            self.storage
                .pump(&mut self.awaiting, self.supervisor.has_idle_retained_gpus()),
        );
        replies
    }

    /// Drains any in-flight or queued off-thread storage work on a member daemon while keeping
    /// the member's lease renewed via [`renewal::beating`] so `Local` is idle before returning
    /// from `serve_member` (e.g. for leader switchover or exec commit).
    fn finish_storage_while_beating(
        &mut self,
        leader: &mut Connection,
        lease: &mut Lease,
    ) -> Vec<(Requester, Reply)> {
        let mut replies = self.settled();
        while !self.storage.is_idle() {
            if self.storage.is_worker_busy() {
                let outcome = renewal::beating(leader, lease, || self.storage.finish_blocking());
                if let Some(outcome) = outcome
                    && let Some(replied) = self.apply_storage_outcome(outcome)
                {
                    replies.push(replied);
                }
            }
            replies.extend(self.settled());
        }
        replies
    }

    /// The poll descriptors whose readiness this node's part acts on: supervised host pidfds and
    /// `--host-control` channels, the Storage Server's start or off-thread storage worker wake,
    /// and the descriptions' wake.
    fn poll_fds(&self) -> Vec<libc::pollfd> {
        let mut fds = self.supervisor.poll_fds();
        if let Some(fd) = self.storage.descriptor() {
            fds.push(::service::readable_fd(fd));
        }
        if let Some(fd) = self.descriptions.descriptor() {
            fds.push(::service::readable_fd(fd));
        }
        fds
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
    pub(crate) forwarded: Vec<(Requester, u64)>,
    /// The launches the member replied it started and has not reported ended, each as
    /// [`InDoubt`] names it: they become in doubt when the member is lost.
    pub(crate) started: Vec<InDoubt>,
    /// The term of the lease the member runs its processes under (`admin_config.node_lease`,
    /// [`super::lease`]).
    pub(crate) lease: std::time::Duration,
    /// When the leader last heard the member's heartbeat, or its join (`CLOCK_MONOTONIC`, in
    /// nanoseconds): its lease's expiry runs from here once it is lost.
    pub(crate) heard: u64,
    /// The leader's floor for the member's expiry from the last exec it stated to it
    /// ([`super::lease::LeaseConfig::exec_floor`], `CLOCK_MONOTONIC` in nanoseconds), 0 for none: the member
    /// holds its lease through that exec, so its launches count as ended no earlier.
    pub(crate) held: u64,
    /// Switchover outcome reported in the member's `Join` hello (`(revision, taken, refused)`),
    /// if the member restarted after answering a switchover (`Leadership.tla::Resume`).
    pub(crate) rejoin_switchover: Option<(u64, bool, String)>,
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
    /// The leader-side requester that asked for this launch, kept in memory so an explicit stop
    /// from another requester still reports `Downstream::Exit` to the launch's control connection.
    #[serde(skip)]
    pub(crate) asker: Option<Requester>,
}

impl InDoubt {
    /// The launch `spawn` started, requested by `asker` on this leader.
    fn of(spawn: &process::Spawn, asker: Option<Requester>) -> Self {
        Self {
            host: spawn.host.clone(),
            group: spawn.group.clone(),
            rank: spawn.rank,
            generation: spawn.generation,
            expires: None,
            asker,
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
    pub(crate) fn admit(
        &mut self,
        members: &[Membership],
        window: ::service::Versions,
    ) -> anyhow::Result<Vec<Membership>> {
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
                let agreed = agreement(&hello, window, |peer| {
                    matches!(peer, hello::Peer::HandoverQuery(_))
                });
                let status = agreed.as_ref().ok().map(|_| {
                    let answer = self
                        .deployment
                        .as_deref()
                        .filter(|deployment| *deployment == query.deployment)
                        .and_then(|deployment| crate::package::revision::directory(deployment).ok())
                        .and_then(|dir| crate::package::revision::Revisions::open(dir).ok())
                        .and_then(|revs| revs.switchover_answer().ok().flatten());
                    match answer {
                        Some(answer) if answer.revision == query.revision => match answer.outcome {
                            crate::package::revision::SwitchoverDecision::Taken => HandoverStatus {
                                revision: query.revision,
                                known: true,
                                taken: true,
                                refused: String::new(),
                            },
                            crate::package::revision::SwitchoverDecision::Refused { reason } => {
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
            let agreed = agreement(&hello, window, |peer| matches!(peer, hello::Peer::Join(_)))
                .and_then(|version| {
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
                });
            // Every admitted member speaks `ENGINE_INTERFACE` (>= `LEADER_EXEC`) and runs under a
            // lease from its join on.
            let lease_ms = if agreed.is_ok() {
                u64::try_from(self.lease.as_millis()).unwrap_or(u64::MAX)
            } else {
                0
            };
            let welcome = Welcome {
                build: proto::BUILD.to_owned(),
                refusal: agreed.err(),
                nodes: Vec::new(),
                version: agreed.unwrap_or_default(),
                lease_ms,
                handover_status: None,
            };
            let sent = connection.deliver(&welcome).is_ok();
            if let (Ok(version), Some(member), true) = (agreed, member, sent) {
                let rejoin_switchover = (member.handover_revision != 0).then_some((
                    member.handover_revision,
                    member.handover_taken,
                    member.handover_refused,
                ));
                tracing::info!(node_rank = member.node_rank, host = %member.host, address = %member.address, version, lease = ?self.lease, "a node joined");
                joined.push(Membership {
                    node_rank: member.node_rank,
                    host: member.host,
                    address: member.address,
                    version,
                    connection,
                    forwarded: Vec::new(),
                    started: Vec::new(),
                    lease: self.lease,
                    heard: super::lease::monotonic_ns(),
                    held: 0,
                    rejoin_switchover,
                    supports_exec: member.supports_exec,
                });
            }
        }
        Ok(joined)
    }

    /// The descriptors a wait for joins polls: the listener, readable while a connection waits,
    /// and every connection whose hello has not arrived.
    pub(crate) fn poll_fds(&self) -> impl Iterator<Item = libc::pollfd> + '_ {
        std::iter::once(::service::readable_fd(self.listener.as_raw_fd())).chain(
            self.connecting
                .iter()
                .flat_map(|connection| connection.poll_fds()),
        )
    }

    /// Checkpoints the join listener into `fds` across an exec.
    pub(crate) fn checkpoint(self, fds: &mut FdTable) -> std::io::Result<ListenerSnapshot> {
        self.listener.checkpoint(fds)
    }
}

/// What a connection of the leader's process socket is, which its hello states and which never
/// changes afterwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum Role {
    /// Accepted; its hello has not arrived.
    Unidentified,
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
    fn owner(self) -> storage::Claimant {
        match self {
            Self::Process(engine) | Self::Requests(engine) => storage::Claimant::Engine(engine),
            Self::Unidentified | Self::Client => storage::Claimant::Head,
        }
    }

    /// The role the hello `hello` states and the version of the engine interface it is served
    /// in, or why it is refused: no version in common with this daemon, a peer the process socket
    /// does not serve, a process link that states no engine number, or a link of an engine that
    /// holds that link already (`links`).
    fn of_hello(
        hello: &Hello,
        links: &Links,
        window: ::service::Versions,
    ) -> Result<(Self, u32), Refusal> {
        let version = agreement(hello, window, |peer| matches!(peer, hello::Peer::Engine(_)))?;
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
            Role::Unidentified | Role::Client => {}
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
            Role::Unidentified | Role::Client => {}
        }
    }
}

/// Reports one exit: to the updater (once) and to every connected requester interested in its
/// lifecycle (both the launch's requester and any distinct explicit stop's requester).
fn report_exit(
    targets: ExitTargets,
    reaped: Termination,
    exits: &Sender<Termination>,
    wake: &Sender<()>,
    peers: &mut HashMap<u64, Peer>,
) {
    let exit = reaped.exit().clone();
    let _ = exits.send(reaped);
    let _ = wake.send(());
    for connection in targets.connections() {
        if let Some(peer) = peers.get_mut(&connection) {
            let _ = peer.connection.deliver(&downstream_exit(exit.clone()));
        }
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
fn same_process(row: &proto::admin::ManagedProcess, process: &LiveProcess) -> bool {
    row.group == process.group
        && row.rank == u64::from(process.rank)
        && row.generation == process.generation
}

/// Whether `report` is an engine's outbound connection ask rather than a report the updater reads.
fn asks_egress(report: &process::Report) -> bool {
    use process::report::Kind;
    matches!(
        report.kind,
        Some(
            Kind::Dial(_)
                | Kind::Send(_)
                | Kind::Receive(_)
                | Kind::Hangup(_)
                | Kind::Listen(_)
                | Kind::Accept(_)
                | Kind::Unlisten(_)
        )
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
    /// A report of no kind states that the engine's process link closed.
    pub(crate) egress: Sender<(u64, process::Report)>,
    /// The updater's requests, each with where its reply goes: a request for this node gets its
    /// reply at once, one for another node when that node's daemon's reply arrives.
    pub(crate) requests: Receiver<(Request, Sender<Reply>)>,
    /// Every engine whose process link greeted the leader, with the build its hello states and
    /// the version of the engine interface it agreed on: the updater checks the build of every
    /// engine it starts and records the version in its process row.
    pub(crate) greetings: Sender<EngineHello>,
    /// Every supervised process that exited, for the updater's switch.
    pub(crate) exits: Sender<Termination>,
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
    pub(crate) spoken: NegotiatedVersions,
    /// Planned leader switchover commands sent from the leader node orchestration.
    pub(crate) switchover: Receiver<SwitchoverOp>,
}

/// Information about a joined target member ready for a planned leader switchover.
#[derive(Debug, Clone)]
pub(crate) struct SwitchoverTarget {
    pub(crate) address: String,
    pub(crate) peer_secret: Option<[u8; 32]>,
}

/// Decisive outcome received from the target member for a planned leader switchover.
#[derive(Debug, Clone)]
pub(crate) enum SwitchoverDecision {
    Taken {
        requests: String,
        process: String,
        join: Option<String>,
    },
    Refused(String),
}

/// Upper bound on planned leader switchover payload reassembly before allocation (`HandoverPart`).
const MAX_SWITCHOVER_PAYLOAD_BYTES: usize = proto::MESSAGE_BYTES;

/// How long an old leader waits for the switchover target to finish adopting engines and send
/// `HandoverDone`, derived from [`crate::supervision::supervisor::STOP_BOUND`].
const SWITCHOVER_FINISH_BOUND: std::time::Duration = crate::supervision::supervisor::STOP_BOUND;

/// Outcome of a coordinated member-daemon `exec` or rollback round: `(succeeded_hosts, host_errors)`.
pub(crate) type MemberExecReport = (Vec<String>, Vec<(String, String)>);

/// Commands sent from the leader node into `LeaderService` for planned leader switchover and
/// multi-node member-daemon exec coordination.
pub(crate) enum SwitchoverOp {
    Check {
        target: String,
        reply: Sender<anyhow::Result<SwitchoverTarget>>,
    },
    Send {
        target: String,
        revision: u64,
        state: Vec<u8>,
        reply: Sender<SwitchoverDecision>,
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
        reply: Sender<MemberExecReport>,
    },
    MemberExecRollback {
        hosts: Option<Vec<String>>,
        reply: Sender<MemberExecReport>,
    },
    MemberExecCommit,
    MemberExecCancel,
    /// Switch the node's storage server over to the daemon's successor process at the other end of
    /// `channel` (`StorageNode::switch_storage`), replying with where its outcome is told.
    SwitchStorage {
        channel: std::os::unix::net::UnixStream,
        reply: Sender<StorageSwitchover>,
    },
    /// Go on with the storage server a successor that did not go on returned
    /// (`StorageNode::take_storage_back`).
    TakeStorageBack(Box<storage_server::Storage>),
    /// Suppress storage-server child restarts while the leader daemon drains and stops engines.
    BeginStopping,
}

/// Where a storage server switchover reports its outcome once begun, or `None` when no server serves.
pub(super) type StorageSwitchover = anyhow::Result<Option<Receiver<Result<(), String>>>>;

/// Live runtime state of a member daemon service, passed between `serve_member`, `serve.rs`,
/// and `MemberCheckpoint` without disturbing supervised processes, Storage Server, or the leader link.
pub(crate) struct MemberState {
    pub(crate) local: Local,
    pub(crate) leader: Connection,
    pub(crate) version: u32,
    pub(crate) lease: Lease,
}

/// Failure returned by [`MemberState::checkpoint`], carrying `state` intact when nothing was
/// checkpointed yet.
pub(crate) struct MemberCheckpointError {
    pub(crate) state: Option<Box<MemberState>>,
    pub(crate) error: anyhow::Error,
}

impl MemberState {
    /// Splits this member state so an independent [`LeaseRenewer`] thread owns `(leader, lease)`
    /// and beats heartbeats continuously across blocking restart, proposal, storage switchover,
    /// and checkpoint preparation phases. Reassemble with [`Self::from_parts`] once renewal stops.
    pub(crate) fn into_renewing(self) -> (Local, u32, LeaseRenewer) {
        let renewer = LeaseRenewer::start(self.leader, self.lease);
        (self.local, self.version, renewer)
    }

    /// Reassembles a [`MemberState`] after stopping an independent [`LeaseRenewer`].
    pub(crate) fn from_parts(local: Local, leader: Connection, version: u32, lease: Lease) -> Self {
        Self {
            local,
            leader,
            version,
            lease,
        }
    }

    /// Runs `work`, such as reading the image an exec runs next, on a thread of its own while
    /// this member's lease goes on as its service loop holds it (heartbeats sent, the leader's
    /// renewals and exec statements taken), and returns what `work` returned. The service loop
    /// has ended while the member prepares its exec, so nothing else beats the lease meanwhile;
    /// a lease that ran out during `work` ends the node's processes once the service resumes.
    pub(crate) fn beating<T: Send>(&mut self, work: impl FnOnce() -> T + Send) -> T {
        renewal::beating(&mut self.leader, &mut self.lease, work)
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

    /// Checkpoints this member's service state into `fds` for succession.
    /// On a pre-checkpoint failure returns `state: Some(self)` intact alongside the error; if
    /// `leader`'s checkpoint fails after `local` was already checkpointed, returns `state: None`.
    pub(crate) fn checkpoint(
        mut self,
        fds: &mut FdTable,
    ) -> Result<ServiceSnapshot, MemberCheckpointError> {
        if !self.leader.can_checkpoint() || !self.local.can_checkpoint() {
            return Err(MemberCheckpointError {
                state: Some(Box::new(self)),
                error: anyhow::anyhow!(
                    "the leader connection or a supervised host still has frames or spawns in flight"
                ),
            });
        }
        let local = match self.local.checkpoint_in_place(fds) {
            Ok(snap) => snap,
            Err(error) => {
                return Err(MemberCheckpointError {
                    state: Some(Box::new(self)),
                    error,
                });
            }
        };
        let leader = match self.leader.checkpoint(fds) {
            Ok(snap) => snap,
            Err(error) => {
                return Err(MemberCheckpointError {
                    state: None,
                    error: anyhow::Error::from(error),
                });
            }
        };
        Ok(ServiceSnapshot::Member {
            local: Box::new(local),
            leader,
            version: self.version,
            lease: self.lease,
        })
    }

    /// Restores a live [`MemberState`] from a checkpointed [`ServiceSnapshot::Member`] and `fds`,
    /// with `storage`, the storage server switched over before the boundary.
    ///
    /// Restores the leader connection first and starts an independent [`LeaseRenewer`] thread
    /// immediately so heartbeats resume while `Local::restore_from` restores local claims and
    /// supervised processes.
    pub(crate) fn restore(
        host: String,
        snap: ServiceSnapshot,
        fds: &mut FdTable,
        storage: Option<storage_server::Storage>,
        previous: Option<PreviousImage>,
        window: super::VersionWindow,
    ) -> anyhow::Result<Self> {
        match snap {
            ServiceSnapshot::Member {
                leader,
                version,
                lease,
                local,
            } => {
                let leader = Connection::restore(leader, fds, &())?;
                let renewer = LeaseRenewer::start(leader, lease);
                let restored_local =
                    Local::restore_from(host, *local, fds, storage, previous, window);
                let (leader, lease) = renewer.stop();
                let local = restored_local?;
                Ok(Self {
                    local,
                    leader,
                    version,
                    lease,
                })
            }
            ServiceSnapshot::Leader { .. } => {
                anyhow::bail!("expected a member service snapshot, got a leader snapshot")
            }
        }
    }
}

/// In-flight planned leader switchover state tracked inside `LeaderService`.
enum ActiveSwitchover {
    AwaitingReply {
        target: String,
        revision: u64,
        reply: Sender<SwitchoverDecision>,
    },
    Taken {
        target: String,
        revision: u64,
        done: Option<(Sender<anyhow::Result<()>>, std::time::Instant)>,
        finished: bool,
    },
}

/// A planned leader switchover received by a member daemon, returned by [`serve_member`] without
/// terminating this node's supervised processes or Storage Server.
pub(crate) struct IncomingSwitchover {
    pub(crate) revision: u64,
    pub(crate) state: Vec<u8>,
    pub(crate) local: Local,
    pub(crate) leader: Connection,
    pub(crate) version: u32,
    pub(crate) lease: Lease,
}

/// The versions a node's connections agreed on, which the service publishes every round: a hot
/// exec's next image goes on with the connections it is passed only when it speaks each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Negotiated {
    /// The engine interface's, on the connections of the process socket (the engines' links,
    /// their workers' and the daemon's own clients) and the members' links.
    pub(crate) engine: std::collections::BTreeSet<u32>,
    /// The Storage Server protocol's, on the node's claim, once an engine claimed the node.
    pub(crate) storage: Option<u32>,
}

/// The versions the leader's service last published ([`Negotiated`]), which the daemon reads.
pub(crate) type NegotiatedVersions = std::sync::Arc<std::sync::Mutex<Negotiated>>;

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
    /// The lease term granted to joining members (`admin_config.node_lease`), preserved across
    /// checkpoints even while `joins` is `None`.
    node_lease: std::time::Duration,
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
    stops: HashMap<(Requester, u64), PendingStop>,
    /// The updater's requests a node has not replied to yet, by request id.
    pending: HashMap<u64, Sender<Reply>>,
    /// The spawns connections asked of a member, by asker and request id, awaiting the member's
    /// reply, which names the process the updater is told of ([`LeaderService::follow_spawn`]),
    /// each with the epoch its launch states. The launch they carry is left out.
    spawning: HashMap<(Requester, u64), (process::Spawn, Option<u64>)>,
    /// The launches of the nodes this leader lost, whose end no stop can prove until their
    /// node's lease expired.
    in_doubt: Vec<InDoubt>,
    /// The requests awaiting the join of the node they name, in arrival order.
    held: Vec<Held>,
    updater: Updater,
    /// Active planned leader switchover, if one is in progress.
    switchover: Option<ActiveSwitchover>,
    /// Monotonic identifier for `ToMember::MemberExec` and `MemberExecRollback` rounds.
    next_member_exec: u64,
    /// Coordinated member-daemon exec or rollback awaiting member replies.
    member_exec: Option<MemberExecRound>,
    /// Verus-verified cluster-wide GPU collective execution lease arbiter.
    collective_arbiter: collective::CollectiveArbiter,
}

/// In-flight coordinated member-daemon exec or rollback round awaiting member replies.
struct MemberExecRound {
    id: u64,
    pending: std::collections::BTreeSet<String>,
    succeeded: Vec<String>,
    errors: Vec<(String, String)>,
    reply: Sender<MemberExecReport>,
}

/// Runs the leader's service from `service` until `stop`.
pub(crate) fn run_leader(mut service: LeaderService, stop: &mut Stop) -> anyhow::Result<Ended> {
    loop {
        // What this node supervises now, for the daemon's process table: the
        // loop turns on events, so a reader of the table sees the processes
        // that started and ended.
        leader::step("publish", String::new, || {
            publish(&service.local, &service.updater.processes);
        });
        *::service::lock(&service.updater.spoken) = Negotiated {
            engine: service
                .peers
                .values()
                .map(|peer| peer.version)
                .chain(service.members.iter().map(|member| member.version))
                .filter(|version| *version != 0)
                .collect(),
            storage: service.local.storage_version(),
        };
        // The service checkpoints between two rounds at which every connection can checkpoint:
        // a round writes what a connection still had to write.
        if stop.checkpoint() && service.can_checkpoint() {
            return Ok(match service.checkpoint()? {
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
        if let Some(done) = service.take_finished_switchover() {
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

/// Runs a member's service until the leader's connection closes, its lease runs out, or
/// `stop`. Returns what it served when `stop` asks for an exec's checkpoint, itself when that
/// checkpoint failed with nothing passed on, and `Stopped` once it stopped.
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
    mut lease: Lease,
    stop: &mut Stop,
) -> anyhow::Result<Ended> {
    // Reassembled planned leader switchover payload: `(revision, total_bytes, buffer)`.
    let mut incoming_switchover: Option<(u64, usize, Vec<u8>)> = None;
    let mut pending_exec: Option<to_member::Kind> = None;
    loop {
        if leader.can_checkpoint()
            && local.can_checkpoint()
            && let Some(pending) = pending_exec.take()
        {
            let state = Box::new(MemberState {
                local,
                leader,
                version,
                lease,
            });
            return Ok(match pending {
                to_member::Kind::MemberExec(request) => Ended::MemberExec { request, state },
                to_member::Kind::MemberExecRollback(rollback) => Ended::MemberExecRollback {
                    id: rollback.id,
                    state,
                },
                _ => unreachable!("only MemberExec and MemberExecRollback are queued"),
            });
        }
        // The service checkpoints between two rounds at which the leader's connection can
        // checkpoint: a round writes what it still had to write.
        if stop.checkpoint() && leader.can_checkpoint() && local.can_checkpoint() {
            let mut fds = FdTable::new();
            let local = match local.checkpoint_in_place(&mut fds) {
                Ok(snap) => snap,
                Err(error) => {
                    return Ok(Ended::Refused(Refused {
                        error,
                        serving: Box::new(move |stop| {
                            serve_member(local, leader, version, lease, stop)
                        }),
                    }));
                }
            };
            let leader = leader.checkpoint(&mut fds)?;
            let snapshot = ServiceSnapshot::Member {
                local: Box::new(local),
                leader,
                version,
                lease,
            };
            return Ok(Ended::Passed(Box::new(StoppedService {
                snapshot,
                fds,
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
                    let asker = Requester::of_wire(connection);
                    let reply = match claimant_from_wire(owner) {
                        // A preparation is responded to once it ends, below; a claim while
                        // this node's Storage Server starts, once the start ended.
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
                    lease.renewed(sequence);
                }
                // The leader executes its next image, which renews nothing until it serves: the
                // lease holds through the exec's deadline, and the lease's check below ends this
                // node's processes once that passes with no renewal.
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::LeaderExec(LeaderExec { deadline_ms })),
                })) => {
                    lease.hold(
                        super::lease::monotonic_ns(),
                        std::time::Duration::from_millis(deadline_ms),
                    );
                    tracing::info!(
                        deadline_ms,
                        "the leader executes its next image; this node holds its lease \
                         through the exec"
                    );
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::HandoverPart(part)),
                })) => {
                    let total = usize::try_from(part.total).unwrap_or(usize::MAX);
                    if total > MAX_SWITCHOVER_PAYLOAD_BYTES
                        || part.data.len() > MAX_SWITCHOVER_PAYLOAD_BYTES
                    {
                        incoming_switchover = None;
                        let error = format!(
                            "switchover payload size {} exceeds bound of {} bytes",
                            part.total, MAX_SWITCHOVER_PAYLOAD_BYTES
                        );
                        tracing::warn!(revision = part.revision, %error, "refusing oversized switchover payload");
                        let _ = leader.deliver(&FromMember {
                            kind: Some(from_member::Kind::HandoverReply(HandoverReply {
                                revision: part.revision,
                                taken: false,
                                error,
                                requests: String::new(),
                                process: String::new(),
                                join: String::new(),
                            })),
                        });
                        continue;
                    }
                    let entry = match &mut incoming_switchover {
                        Some(entry) if entry.0 == part.revision && entry.1 == total => entry,
                        _ => incoming_switchover.insert((
                            part.revision,
                            total,
                            Vec::with_capacity(total),
                        )),
                    };
                    if entry.2.len().saturating_add(part.data.len()) > total {
                        incoming_switchover = None;
                        let error =
                            format!("switchover payload overflowed declared size of {total} bytes");
                        tracing::warn!(revision = part.revision, %error, "refusing malformed switchover payload");
                        let _ = leader.deliver(&FromMember {
                            kind: Some(from_member::Kind::HandoverReply(HandoverReply {
                                revision: part.revision,
                                taken: false,
                                error,
                                requests: String::new(),
                                process: String::new(),
                                join: String::new(),
                            })),
                        });
                        continue;
                    }
                    entry.2.extend_from_slice(&part.data);
                    if entry.2.len() == total {
                        let Some((revision, _, state)) = incoming_switchover.take() else {
                            unreachable!("incoming_switchover was just populated");
                        };
                        let drained = local.finish_storage_while_beating(&mut leader, &mut lease);
                        for (asker, reply) in drained {
                            let _ = leader.deliver(&FromMember {
                                kind: Some(from_member::Kind::Replied(Replied {
                                    connection: asker.wire(),
                                    reply: Some(reply),
                                })),
                            });
                        }
                        tracing::info!(
                            revision,
                            bytes = state.len(),
                            "received planned leader switchover payload from leader"
                        );
                        return Ok(Ended::Switchover(Box::new(IncomingSwitchover {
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
                        super::JoinPeer {
                            deployment: local.deployment(),
                            node_rank: redirect.node_rank,
                            host: local.supervisor.host(),
                            reached_at: address,
                        },
                        super::JOIN_TIMEOUT,
                        local.supervisor.window(),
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
                            incoming_switchover = None;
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
                    if leader.can_checkpoint() && local.can_checkpoint() {
                        return Ok(Ended::MemberExec {
                            request,
                            state: Box::new(MemberState {
                                local,
                                leader,
                                version,
                                lease,
                            }),
                        });
                    }
                    pending_exec = Some(to_member::Kind::MemberExec(request));
                    break;
                }
                Ok(Some(ToMember {
                    kind: Some(to_member::Kind::MemberExecCommit(_)),
                })) => {
                    // The member is committed to this image, as the leader is: its Storage Server
                    // writes its newest image format, and its claim speaks the newest version
                    // this image and its Storage Server share.
                    local.commit_storage();
                    let drained = local.finish_storage_while_beating(&mut leader, &mut lease);
                    for (asker, reply) in drained {
                        let _ = leader.deliver(&FromMember {
                            kind: Some(from_member::Kind::Replied(Replied {
                                connection: asker.wire(),
                                reply: Some(reply),
                            })),
                        });
                    }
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
                    if leader.can_checkpoint() && local.can_checkpoint() {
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
                    pending_exec = Some(to_member::Kind::MemberExecRollback(rollback));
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
        for (targets, reaped) in local.exits() {
            leader.deliver(&FromMember {
                kind: Some(from_member::Kind::Exited(Exited {
                    connection: targets.member_wire(),
                    exit: Some(reaped.into_exit()),
                })),
            })?;
        }
        // The claims that awaited this node's Storage Server, whose start ended: the start runs
        // off this loop, which beats meanwhile.
        for (asker, reply) in local
            .supervisor
            .stopped()
            .into_iter()
            .chain(local.supervisor.spawned())
            .chain(local.settled())
            .chain(local.described())
        {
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
        // The leader's bytes or close, a process's exit, a stop, the time to look at the
        // sessions that are ending again, or the lease's next heartbeat or end end the wait.
        let mut descriptors = leader.poll_fds().to_vec();
        descriptors.push(stop.waker.poll_fd());
        descriptors.extend(local.poll_fds());
        service::wait_ready(&mut descriptors, wake)?;
        stop.waker.drain();
    }
}

/// Serde codec for protobuf [`Reply`] fields embedded in serializable supervision records.
mod reply_bytes {
    use prost::Message as _;
    use serde::{Deserialize as _, Deserializer, Serializer};

    use super::Reply;

    pub(super) fn serialize<S: Serializer>(
        reply: &Reply,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&reply.encode_to_vec())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Reply, D::Error> {
        let bytes = serde_bytes::ByteBuf::deserialize(deserializer)?;
        Reply::decode(bytes.as_slice()).map_err(serde::de::Error::custom)
    }
}

/// A stop the leader asked of every node whose members have not all replied yet.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct PendingStop {
    /// The reply so far: every launch generation a node that replied reaped for the stop, and
    /// every node's error.
    #[serde(with = "reply_bytes")]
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

/// The version of the engine interface this daemon serves the hello `hello` in, the newest both
/// windows hold (`window`), or why it is refused: the windows share no version, or the peer is of
/// the wrong kind for the socket it reached.
pub(crate) fn agreement(
    hello: &Hello,
    window: ::service::Versions,
    accepts: impl Fn(&hello::Peer) -> bool,
) -> Result<u32, Refusal> {
    let version = proto::agree(hello.oldest, hello.newest, window).map_err(Refusal::of_versions)?;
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

/// The memory of every GPU `quotas` name, read via `storage_server` (which owns the NVML device
/// boundary): what an epoch update lends the deployment's quota beside the serving epoch is
/// bounded by what the devices hold free outside the quotas. A GPU NVML cannot read is left out,
/// and none is stated when NVML cannot start (a host of no driver), so the update lends nothing
/// there.
fn gpu_memory(quotas: &[storage::protocol::Quota]) -> Vec<proto::process::GpuMemory> {
    let gpus: Vec<[u8; 16]> = quotas
        .iter()
        .map(|quota| quota.gpu)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    storage_server::transfer::gpu_memory(&gpus)
        .into_iter()
        .map(|(gpu, total, free)| proto::process::GpuMemory {
            gpu: gpu.to_vec(),
            total,
            free,
        })
        .collect()
}
