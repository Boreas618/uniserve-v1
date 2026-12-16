//! Client handshake, two-lane request scheduling, and role-based request dispatch for [`Server`].

use std::io;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::Arc;

use ::storage::protocol::{
    Child, Claim, ClientMessage, ErrorKind, Hello, Refusal, Request, Response, Role, ServerMessage,
    Usage, Welcome,
};
use hlse_core::device_storage::ProcIdentity;
use service::Connection;

use super::connections::{Attachment, Client, StepQueue};
use super::ledger::{self, Answer, Input, refused};
use super::sessions::HostReservation;
use super::{Handling, Server, peers, reclaim, tensors};
use crate::ClientId;
use crate::control::{invalid, resource};

impl Server {
    /// Read what a client sent and queue its requests. A client whose connection closed has its
    /// received requests responded, then is disconnected.
    pub(super) fn read(&mut self, id: ClientId) {
        let mut failed = false;
        let mut frames = Vec::new();
        if let Some(client) = self.connections.clients.get_mut(&id) {
            loop {
                match client.connection.try_recv_with::<ClientMessage>() {
                    Ok(Some(frame)) => frames.push(frame),
                    Ok(None) => break,
                    Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                    Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                        tracing::warn!(pid = client.pid, %error, "a storage client sent an unreadable message");
                        failed = true;
                        break;
                    }
                    Err(error) => {
                        tracing::warn!(pid = client.pid, %error, "a storage client failed");
                        failed = true;
                        break;
                    }
                }
            }
        }
        for (message, descriptors) in frames {
            match message {
                ClientMessage::Hello(hello) => {
                    let answer = self.welcome(id, hello);
                    // A connection from another host refused at its hello is served no more.
                    failed |= matches!(
                        answer,
                        ServerMessage::Welcome(Welcome::Refused {
                            refusal: Refusal::Unproven { .. } | Refusal::Remote
                        })
                    );
                    if let Some(client) = self.connections.clients.get_mut(&id) {
                        let _ = client.connection.send(&answer);
                    }
                    if self.kv_storage.client() == Some(id) {
                        self.offer_parts();
                        self.send_events();
                    }
                }
                ClientMessage::Proof(proof) => {
                    let welcome = self.proven(id, &proof);
                    failed |= matches!(welcome, Welcome::Refused { .. });
                    if let Some(client) = self.connections.clients.get_mut(&id) {
                        let _ = client.connection.send(&ServerMessage::Welcome(welcome));
                    }
                }
                ClientMessage::Request {
                    id: request,
                    request: body,
                } => {
                    if let Some(client) = self.connections.clients.get_mut(&id) {
                        client.push_request(request, body, descriptors);
                    }
                }
            }
        }
        let closed = self
            .connections
            .clients
            .get(&id)
            .is_some_and(|client| client.connection.is_closed());
        if closed && !failed {
            self.serve_closing_queue(id);
        }
        if closed || failed {
            self.disconnect(id);
        }
    }

    /// Answer a client's hello: admit its role in the newest version of the protocol both speak,
    /// or refuse it; a connection from another host, which must prove its deployment's peer
    /// secret first, is challenged instead ([`peers`]). The server speaks its window of the
    /// protocol up to the version it holds to for its predecessor's build until an update
    /// commits ([`Server::protocol`]).
    fn welcome(&mut self, id: ClientId, hello: Hello) -> ServerMessage {
        let refused = |refusal| ServerMessage::Welcome(Welcome::Refused { refusal });
        let version = match hello.agree(self.protocol()) {
            Ok(version) => version,
            Err(refusal) => return refused(refusal),
        };
        let secrets = self.sessions.secrets();
        let Some(client) = self.connections.clients.get_mut(&id) else {
            return refused(Refusal::Repeated);
        };
        if client.role.is_some() || client.challenge.is_some() {
            return refused(Refusal::Repeated);
        }
        if client.pidfd.is_none() {
            // Another host: a head or a peer of one deployment, served once it proved the
            // deployment's peer secret.
            return match peers::Challenge::new(hello, version, &secrets) {
                Ok(challenge) => {
                    let nonce = challenge.nonce();
                    client.challenge = Some(challenge);
                    ServerMessage::Challenge { nonce }
                }
                Err(refusal) => {
                    tracing::warn!(%refusal, "refused a connection from another host");
                    refused(refusal)
                }
            };
        }
        ServerMessage::Welcome(self.admit_role(id, hello, version))
    }

    /// Answer the proof of a connection from another host that the server challenged: admit its
    /// hello's role once the proof is right under its deployment's peer secret, or refuse it.
    fn proven(&mut self, id: ClientId, proof: &::storage::protocol::Proof) -> Welcome {
        let secrets = self.sessions.secrets();
        let Some(challenge) = self
            .connections
            .clients
            .get_mut(&id)
            .and_then(|client| client.challenge.take())
        else {
            return Welcome::Refused {
                refusal: Refusal::Unproven {
                    reason: "it sent a proof the server did not ask for".into(),
                },
            };
        };
        match challenge.proven(proof, &secrets) {
            Ok((hello, version)) => self.admit_role(id, hello, version),
            Err(refusal) => {
                tracing::warn!(%refusal, "refused a connection from another host");
                Welcome::Refused { refusal }
            }
        }
    }

    /// Admit a client's role, which its hello states, in `version`: a connection from another
    /// host only once it proved its deployment's peer secret.
    fn admit_role(&mut self, id: ClientId, hello: Hello, version: u32) -> Welcome {
        let refused = |refusal| Welcome::Refused { refusal };
        let Some(client) = self.connections.clients.get_mut(&id) else {
            return refused(Refusal::Repeated);
        };
        let stated = match hello.role {
            Role::Connector => Some(Child::Connector),
            Role::Transfer => Some(Child::TransferServer),
            _ => None,
        };
        if let (Some(child), _) | (None, Some(child)) = (stated, client.child)
            && stated != client.child
        {
            return refused(Refusal::Child { child });
        }
        let pid = client.pid;
        let pidfd = client.pidfd.clone();
        let welcome = Welcome::of_version(&hello, version);
        client.version = version;
        client.role = Some(hello.role.clone());
        match stated {
            Some(Child::Connector) => {
                self.kv_storage.connect(id);
                tracing::info!(pid, "the Mooncake connector connected");
            }
            Some(Child::TransferServer) => {
                self.transfers.persistent.client = Some(id);
                self.transfers.process.connected();
                tracing::info!(pid, "the Transfer Server connected");
                // Its own connections to other hosts prove the deployments' secrets.
                self.give_peer_secrets();
            }
            None => {}
        }
        self.trace_hello(id);
        if let Some(pidfd) = pidfd {
            self.enter_ledger(id, &hello.role, (pid, pidfd));
        }
        welcome
    }

    /// A local client's hello as the ledger states it: a worker is launched under the claim
    /// token it states and connects; a head connects as a head of its deployment. Either is
    /// followed by its pidfd from then on, which a fence or a session's follow reaches.
    pub(super) fn enter_ledger(
        &mut self,
        id: ClientId,
        role: &Role,
        (pid, pidfd): (i32, Arc<OwnedFd>),
    ) {
        match role {
            Role::Worker {
                scope,
                generation,
                claim,
                epoch,
            } => {
                self.connections.peers.insert(id, (pid, pidfd));
                let identity = ProcIdentity {
                    deployment: self.store.names.deployment_id(&scope.deployment),
                    scope: self.store.names.scope_id(scope),
                    generation: *generation,
                };
                self.report(Input::LaunchProc {
                    proc_id: id,
                    identity,
                    epoch: *epoch,
                    token: Some(ledger::token(*claim)),
                });
                self.report(Input::ConnectProc { proc_id: id });
                self.reclaim_proc_connected(id, identity.deployment, *epoch, false);
            }
            Role::Head {
                deployment, epoch, ..
            } => {
                self.connections.peers.insert(id, (pid, pidfd));
                let dep_id = self.store.names.deployment_id(deployment);
                self.report(Input::HeadConnect {
                    head: id,
                    deployment: dep_id,
                });
                // Register all local heads as live `ReclaimQueue` requesters (so daemon
                // `Request::Restore` can suspend and trigger reclaim), while only engine heads
                // (`epoch > 0`) are recorded as reclaimable targets.
                self.reclaim_proc_connected(id, dep_id, *epoch, *epoch > 0);
            }
            Role::Connector | Role::Transfer | Role::Peer { .. } | Role::Operator => {}
        }
    }

    /// Whether latency-critical handoff imports are actively planning on the [`Planner`] pool or
    /// executing delegated `Event::LocalCopy` transfers on a local engine. Both complete
    /// unconditionally via pool notices or high-priority `Request::LocalCopyDone`, never waiting
    /// on low-priority cleanup/listing RPCs.
    pub(super) fn has_active_local_imports(&self) -> bool {
        !self.transfers.in_flight.local_copies.is_empty() || self.sessions.has_active_import_plans()
    }

    /// Respond to waiting requests with strict two-lane priority: drain every ready high-priority
    /// request across all clients first, then advance one ready low-priority request in
    /// round-robin order so newly arriving high-priority frames and pool notices preempt remaining
    /// low-priority traffic on the next `poll(2)`. Defers low-priority bulk cleanups/listings
    /// (`Unretain`, `List`, etc.) while active handoff import plans or delegated `LocalCopy`
    /// bursts are in flight so retiring-epoch weight unretention never blocks switchover transfers.
    /// Returns `true` when unblocked low-priority work remains queued and ready to run now.
    pub(super) fn serve_queues(&mut self) -> bool {
        self.serve_high_queues();

        if self.has_active_local_imports() {
            return false;
        }

        let ids: Vec<ClientId> = self.connections.clients.keys().copied().collect();
        if ids.is_empty() {
            return false;
        }
        let start = ids
            .iter()
            .position(|&id| id > self.connections.low_cursor)
            .unwrap_or(0);
        let mut waited_clients = Vec::new();
        for offset in 0..ids.len() {
            let id = ids[(start + offset) % ids.len()];
            match self.serve_one(id, false) {
                StepQueue::Continued => {
                    self.connections.low_cursor = id;
                    // Re-drain any high-priority work unblocked while handling this request.
                    self.serve_high_queues();
                    break;
                }
                StepQueue::Stopped => {
                    if self
                        .connections
                        .clients
                        .get(&id)
                        .is_some_and(|client| !client.held && !client.low.is_empty())
                    {
                        waited_clients.push(id);
                    }
                }
            }
        }
        self.connections.clients.iter().any(|(&id, client)| {
            !client.held && !client.low.is_empty() && !waited_clients.contains(&id)
        })
    }

    /// Drain every ready high-priority request across all clients, repeating passes while any
    /// request made progress so a higher-`ClientId` report (such as `Request::Measured`,
    /// `Released`, `Reclaimed`, or `WindowEnd`) immediately unblocks lower-`ClientId` waiters.
    pub(super) fn serve_high_queues(&mut self) {
        loop {
            let mut progressed = false;
            let ids: Vec<ClientId> = self.connections.clients.keys().copied().collect();
            for id in ids {
                while self.serve_one(id, true) == StepQueue::Continued {
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    /// Drain every ready high-priority request of client `id`.
    pub(super) fn serve_queue(&mut self, id: ClientId) {
        while self.serve_one(id, true) == StepQueue::Continued {}
    }

    /// Drain all remaining high- and low-priority requests of a closing client before disconnect.
    fn serve_closing_queue(&mut self, id: ClientId) {
        while self.serve_one(id, true) == StepQueue::Continued {}
        while self.serve_one(id, false) == StepQueue::Continued {}
    }

    /// Serve at most one request from client `id`'s high-priority (`high = true`) or low-priority
    /// (`high = false`) lane.
    pub(super) fn serve_one(&mut self, id: ClientId, high: bool) -> StepQueue {
        let Some(client) = self.connections.clients.get_mut(&id) else {
            return StepQueue::Stopped;
        };
        if client.held {
            return StepQueue::Stopped;
        }
        let queued = if high {
            client.high.pop_front()
        } else {
            client.low.pop_front()
        };
        let Some((request_id, mut request, descriptors)) = queued else {
            return StepQueue::Stopped;
        };
        let started = std::time::Instant::now();
        let cpu_started = ::service::thread_cpu_us();
        // The storages this request frees are collected apart from those of a request whose
        // handling serves this one's queue (a device allocation's end serves the worker's).
        let outer = self.transfers.in_flight.freeing.replace(Vec::new());
        let result = self.handle((id, request_id), &mut request, descriptors);
        let freeing =
            std::mem::replace(&mut self.transfers.in_flight.freeing, outer).unwrap_or_default();
        let handled = started.elapsed();
        // A slow turn of the server names the request that held it and the client that sent it,
        // which the turn's own report cannot.
        let handled_us = u64::try_from(handled.as_micros()).unwrap_or(u64::MAX);
        if handled_us >= ::service::loop_stall_threshold_us() {
            let role = self
                .connections
                .clients
                .get(&id)
                .and_then(|client| client.role.as_ref())
                .map(|role| format!("{role:?}"))
                .unwrap_or_default();
            ::service::warn_slow_loop(
                "storage-server",
                <&'static str>::from(&request),
                handled_us,
                ::service::thread_cpu_us().saturating_sub(cpu_started),
                format_args!("client={id} role={role}"),
            );
        }
        if self.trace.on() {
            let status = self.trace.status(&result);
            self.trace_request(id, &request, status);
        }
        match result {
            // A request that freed storage whose creating handle the Transfer Server holds is
            // responded once that storage left its GPU. The Transfer Server's own reports
            // are never held: its report of the release would queue behind them.
            Ok(Handling::Response(reply, storages))
                if !freeing.is_empty() && self.transfers.client() != Some(id) =>
            {
                self.respond_once_released((id, request_id), (reply, storages), freeing);
                self.send_events();
                let multiplexed = self
                    .connections
                    .clients
                    .get(&id)
                    .is_some_and(Client::is_multiplexed);
                if multiplexed {
                    StepQueue::Continued
                } else {
                    StepQueue::Stopped
                }
            }
            Ok(Handling::Response(reply, storages)) => {
                self.respond(id, request_id, reply, &storages);
                self.send_events();
                let served = started.elapsed();
                tracing::debug!(
                    request = <&str>::from(&request),
                    handled_us = u64::try_from(handled.as_micros()).unwrap_or(u64::MAX),
                    served_us = u64::try_from(served.as_micros()).unwrap_or(u64::MAX),
                    "a request held the server"
                );
                StepQueue::Continued
            }
            Ok(Handling::Descriptors(reply, descriptors)) => {
                let borrowed: Vec<BorrowedFd<'_>> = descriptors.iter().map(AsFd::as_fd).collect();
                self.connections
                    .send_reply(id, request_id, reply, &borrowed);
                self.send_events();
                StepQueue::Continued
            }
            Ok(Handling::Exposing {
                exposure,
                ranges,
                transport,
            }) => {
                self.begin_exposure(exposure, ranges, transport);
                self.send_events();
                let multiplexed = self
                    .connections
                    .clients
                    .get(&id)
                    .is_some_and(Client::is_multiplexed);
                if multiplexed {
                    StepQueue::Continued
                } else {
                    StepQueue::Stopped
                }
            }
            Ok(Handling::Held) => {
                // Multiplexed connections (`Transfer`, `Head`, `Worker`, `Peer`) tag each RPC with
                // its own `request_id`: never head-of-line block their queue when one request
                // suspends in `ReclaimQueue` or awaits Transfer Server work, or concurrent
                // completions and peer `Expose`/`Unexpose`/`Borrow`/`Return` RPCs would stall
                // behind it.
                let multiplexed = self
                    .connections
                    .clients
                    .get(&id)
                    .is_some_and(Client::is_multiplexed);
                if !multiplexed && let Some(client) = self.connections.clients.get_mut(&id) {
                    client.held = true;
                }
                self.send_events();
                if multiplexed {
                    StepQueue::Continued
                } else {
                    StepQueue::Stopped
                }
            }
            Ok(Handling::Wait) => {
                // The fences the ledger started run: the request is taken again, as it
                // came, once one ends.
                if let Some(client) = self.connections.clients.get_mut(&id) {
                    if high {
                        client.high.push_front((request_id, request, Vec::new()));
                    } else {
                        client.low.push_front((request_id, request, Vec::new()));
                    }
                }
                StepQueue::Stopped
            }
            Err((kind, message)) => {
                self.respond(id, request_id, Response::Error { kind, message }, &[]);
                StepQueue::Continued
            }
        }
    }

    /// Send a reply with the descriptors of `attachments`, in order.
    pub(super) fn respond(
        &mut self,
        id: ClientId,
        request: u64,
        reply: Response,
        attachments: &[Attachment],
    ) {
        let descriptors = self.store.resolve_attachments(attachments);
        self.connections
            .send_reply(id, request, reply, &descriptors);
    }

    /// Handle request `request` of client `id`. A request the ledger has wait for fences
    /// changes nothing and returns [`Handling::Wait`].
    fn handle(
        &mut self,
        (id, request_id): (ClientId, u64),
        request: &mut Request,
        descriptors: Vec<OwnedFd>,
    ) -> Result<Handling, (ErrorKind, String)> {
        let client = &self.connections.clients[&id];
        let local = client.pidfd.is_some();
        let pid = client.pid;
        let role = client
            .role
            .clone()
            .ok_or_else(|| invalid("a request precedes the client's hello"))?;

        // Multi-role / cross-role requests handled uniformly across caller roles.
        match request {
            Request::List => {
                // Worker RPCs (`scope_bytes`, `release_untaken`, weight/sanitizer listings) read
                // only ledger tensors, scope byte totals, and quotas; skipping `sessions.listing()`
                // avoids synchronous full-pool scans on the single-threaded buffer-pool actor
                // while preserving full operator and head listings.
                let include_buffer_pools = !matches!(role, Role::Worker { .. });
                return Ok(Handling::ok(Response::Listing(Box::new(
                    self.listing(include_buffer_pools),
                ))));
            }
            Request::Status => {
                return match &self.readiness {
                    Some(readiness) => {
                        Ok(Handling::ok(Response::Status(Box::new(readiness.clone()))))
                    }
                    None => Err(resource(io::Error::other("the server does not serve yet"))),
                };
            }
            Request::Usage { gpus } => {
                let deployment = match &role {
                    Role::Head { deployment, .. } => Some(deployment.as_str()),
                    Role::Worker { scope, .. } => Some(scope.deployment.as_str()),
                    Role::Transfer | Role::Peer { .. } | Role::Operator | Role::Connector => None,
                };
                let quotas = self.quotas(gpus, deployment);
                let tasks = deployment
                    .map(|deployment| self.transfers.totals(deployment))
                    .unwrap_or_default();
                return Ok(Handling::ok(Response::Usage(Usage {
                    quotas,
                    host: self.host_report(id).map_err(resource)?,
                    tasks,
                })));
            }
            Request::Peers { secret } => return self.admit_peers(id, &role, *secret),
            Request::Submit { .. }
            | Request::OpenSession { .. }
            | Request::CloseSession { .. }
            | Request::Cancel { .. }
            | Request::Throttle { .. } => return self.transfer_request(id, request, &role),
            _ => {}
        }

        match role {
            Role::Head {
                deployment,
                epoch,
                generation,
                claim,
            } => self.handle_head_request(
                (id, request_id),
                local,
                (&deployment, epoch, generation, claim),
                request,
            ),
            Role::Worker { scope, epoch, .. } => {
                self.handle_worker_request((id, request_id), local, pid, scope, epoch, request)
            }
            Role::Transfer => self.handle_transfer_role((id, request_id), request, descriptors),
            role @ Role::Peer { .. } => self.handle_peer_request((id, request_id), &role, request),
            Role::Connector => match request {
                Request::Finished { task, results } => {
                    self.finished(*task, results);
                    Ok(Handling::Response(Response::Finished, Vec::new()))
                }
                _ => Err(invalid(&format!(
                    "{} is not a request of {role:?}",
                    <&str>::from(&*request)
                ))),
            },
            Role::Operator => match request {
                // A process of this host that places an epoch's ranks on its GPUs before any of
                // them starts (`engine --describe`) reads what the host retains as an operator: it
                // holds no claim, and the read retains nothing.
                Request::Weights { deployment } if local => self.retained_weights(deployment),
                Request::Configure { settings } => self.configure(settings),
                _ => Err(invalid(&format!(
                    "{} is not a request of {role:?}",
                    <&str>::from(&*request)
                ))),
            },
        }
    }

    /// Dispatches a [`Role::Head`] request for `(deployment, epoch, generation, claim)`.
    fn handle_head_request(
        &mut self,
        (id, request_id): (ClientId, u64),
        local: bool,
        (deployment, epoch, generation, claim): (&str, u64, u64, Option<Claim>),
        request: &Request,
    ) -> Result<Handling, (ErrorKind, String)> {
        match request {
            Request::Open(open) => {
                if !local {
                    return Err(invalid(
                        "a session is opened on the host: its queue pairs travel as descriptors",
                    ));
                }
                self.open_session(id, (deployment, epoch, generation), claim, open)
            }
            Request::Close => {
                if !local {
                    return Err(invalid("a session is closed on the host that opened it"));
                }
                let what = format!(
                    "closing the session of engine {generation} of epoch {epoch} of {deployment}"
                );
                match self.take(Input::CloseSession {
                    head: id,
                    epoch,
                    generation,
                }) {
                    Answer::Refused(reason) => Err(refused(reason, &what)),
                    _ => Ok(Handling::Response(Response::Closed, Vec::new())),
                }
            }
            Request::PlaceRemote {
                region,
                memory,
                part,
                endpoint,
                runs,
                layout,
            } => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.session_claim(deployment, epoch, claim)?;
                self.sessions.place_remote(
                    id,
                    (deployment, epoch),
                    (region, memory, *part),
                    (endpoint, layout.clone()),
                    runs,
                )
            }
            Request::Grant {
                region,
                segment,
                first,
                units,
                following,
            } => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.session_claim(deployment, epoch, claim)?;
                let holders = self.segment_holders(deployment);
                let run = std::iter::once((*segment, *units))
                    .chain(following.iter().copied())
                    .collect();
                self.sessions.grant(
                    (id, request_id),
                    (deployment, epoch),
                    region,
                    (*first, run),
                    holders,
                )
            }
            Request::Withdraw { region, segment } => {
                // A withdrawal only takes memory out of the session, so its opener makes one
                // under any claim: an engine whose epoch was retired withdraws its segments
                // before its ranks release them.
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                self.sessions
                    .withdraw((id, request_id), (deployment, epoch), region, *segment)
            }
            Request::Segments { region, tail } => {
                if !local {
                    return Err(invalid("a session's memory is stated on its host"));
                }
                if let Some(pages) = tail {
                    return self.sessions.cached_blocks(
                        (id, request_id),
                        (deployment, epoch),
                        pages.clone(),
                    );
                }
                self.sessions
                    .segments((id, request_id), (deployment, epoch), region)
            }
            Request::AttachHost(attach) => {
                if !local {
                    return Err(invalid("a session's host region is attached on its host"));
                }
                self.session_claim(deployment, epoch, claim)?;
                // The growth of the region's active prefix is host memory the parts on this host
                // promise: the host admits it before the pool grows the region.
                let version = self
                    .connections
                    .clients
                    .get(&id)
                    .map_or(0, |client| client.version);
                let growth =
                    self.sessions
                        .attach_growth(id, (deployment, epoch), attach, version)?;
                self.admit_host(growth)?;
                self.sessions
                    .attach_host(id, (deployment, epoch), attach, version)
            }
            Request::ReserveHost {
                region,
                units,
                limit,
            } => {
                if !local {
                    return Err(invalid("a session's host region is reserved on its host"));
                }
                self.session_claim(deployment, epoch, claim)?;
                let asked = (region.as_str(), *units, *limit);
                // Loop monotonically while a concurrent store or sibling GPU reservation consumes
                // unreserved free host units between pass 1 (`admit_host`) and pass 2
                // (`reserve_host`): `lacking` strictly increases toward `*units` (bounded by
                // `in_range`), so this converges in finite steps without spurious `HostShort`.
                let mut admitted: Option<u32> = None;
                loop {
                    match self
                        .sessions
                        .reserve_host(id, (deployment, epoch), asked, admitted)?
                    {
                        HostReservation::Reserved(handling) => return Ok(handling),
                        HostReservation::Grows {
                            units: lacking,
                            bytes,
                        } => {
                            debug_assert!(admitted.is_none_or(|prev| lacking > prev));
                            // The host admits the growth's memory first, making room among the
                            // host regions no session names; what it cannot admit is the
                            // reservation's shortfall.
                            if let Err((_, refusal)) = self.admit_host(bytes) {
                                tracing::info!(
                                    deployment,
                                    region,
                                    lacking,
                                    bytes,
                                    refusal,
                                    "the host admits no growth a reservation of host region units \
                                     needs"
                                );
                                return Ok(Handling::Response(
                                    Response::HostShort {
                                        units: lacking,
                                        bytes,
                                    },
                                    Vec::new(),
                                ));
                            }
                            admitted = Some(lacking);
                        }
                    }
                }
            }
            Request::EndReservation { reservation } => {
                if !local {
                    return Err(invalid("a session's reservation is ended on its host"));
                }
                self.sessions
                    .end_reservation(id, (deployment, epoch), *reservation)
            }
            Request::DetachHost { region } => {
                if !local {
                    return Err(invalid("a session's host region is detached on its host"));
                }
                let (retired, released) =
                    self.sessions.detach_host(id, (deployment, epoch), region)?;
                self.release_host_parts(released);
                Ok(Handling::ok(Response::HostDetached { retired }))
            }
            Request::Reclaimed { gpu, exhausted } => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "reclaimed must be reported by a local engine head (epoch > 0)",
                    ));
                }
                self.reclaimed(id, *gpu, *exhausted)
            }
            Request::ReclaimFailed { gpu, reason } => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "a failed reclaim must be reported by a local engine head (epoch > 0)",
                    ));
                }
                if self.plan_reclaim_failed((deployment, epoch), *gpu)? {
                    tracing::debug!(
                        proc_id = id,
                        deployment,
                        epoch,
                        gpu = %platform::DeviceUuid(*gpu),
                        reason,
                        "dropping stale reclaim failure from an ended release plan"
                    );
                    return Ok(Handling::ok(Response::ReclaimNoted));
                }
                self.reclaim_failed(id, *gpu, reason)
            }
            Request::ReleasePlan {
                gpu,
                steps,
                complete,
                lends,
            } => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "a release plan must be stated by a local engine head (epoch > 0)",
                    ));
                }
                self.release_plan(
                    id,
                    (deployment, epoch),
                    *gpu,
                    steps.clone(),
                    *complete,
                    lends.clone(),
                )
            }
            Request::CommandDone { gpu, command } => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "a command must be reported done by a local engine head (epoch > 0)",
                    ));
                }
                self.command_done(id, *gpu, *command)
            }
            Request::LocalCopyDone {
                number,
                ok,
                fallback,
            } => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "local_copy_done must be reported by a local engine head (epoch > 0)",
                    ));
                }
                self.local_copy_done(id, *number, *ok, *fallback)
            }
            Request::SetLocalCopy { enabled } => {
                if !local || epoch == 0 {
                    return Err(invalid(
                        "set_local_copy must be requested by a local engine head (epoch > 0)",
                    ));
                }
                if let Some(client) = self.connections.clients.get_mut(&id) {
                    client.local_copy_enabled = *enabled;
                }
                Ok(Handling::ok(Response::LocalCopyNoted))
            }
            Request::ExpirePending {
                deployment: target_deployment,
                epoch: target_epoch,
            } => {
                if !local || target_deployment != deployment {
                    return Err(invalid(
                        "expire_pending must name the caller's own deployment on this host",
                    ));
                }
                self.expire_pending_for(target_deployment, *target_epoch)
            }
            Request::Pages {
                region,
                part,
                pages,
                upload,
                token,
            } => self.pages_for(id, deployment, (region, *part), pages, *upload, *token),
            Request::ConfirmStopped { kind, task, token } => {
                self.confirm_stopped(deployment, *kind, *task, *token)
            }
            Request::Claim {
                claimant,
                scopes,
                epoch: claim_epoch,
                retire,
            } => {
                if !local {
                    return Err(invalid(
                        "a deployment is claimed at its host's server, not from another host",
                    ));
                }
                let (handling, rolled_back) =
                    self.claim(id, deployment, (*claimant, scopes), *claim_epoch, retire)?;
                // A claim that waits for fences has retired nothing yet: it is taken again. One
                // that was taken may have retired epochs or rolled trials back, ending their
                // storage: what they left in the pool's tables leaves with it.
                if !matches!(handling, Handling::Wait) {
                    self.reclaim_segments(deployment);
                    let dep_id = self.store.names.deployment_id(deployment);
                    for &old in retire {
                        self.reclaim_epoch_retired(dep_id, old);
                    }
                    for &old in &rolled_back {
                        self.reclaim_epoch_retired(dep_id, old);
                    }
                    self.on_any_gpu_space_freed();
                }
                for old in rolled_back {
                    let released = self.sessions.roll_back(deployment, old);
                    self.release_host_parts(released);
                }
                Ok(handling)
            }
            Request::Publish { epochs } => {
                let (handling, newly) = self.publish_epochs(id, deployment, epochs)?;
                self.sessions.commit_updates(deployment, newly);
                Ok(handling)
            }
            Request::GiveUp { epochs } => self.give_up(id, deployment, epochs),
            Request::TakeClaim { claim } => self.take_claim(id, deployment, *claim),
            Request::Unclaim {
                epoch: unclaim_epoch,
                scopes,
            } => self.unclaim(id, deployment, *unclaim_epoch, scopes),
            Request::KeepWeights { epochs, cache_keys } => {
                self.keep_weights(id, deployment, epochs, cache_keys)
            }
            Request::Offload { epoch: move_epoch } => {
                self.begin_move((id, request_id), deployment, *move_epoch, true)
            }
            Request::Restore { epoch: move_epoch } => {
                self.begin_move((id, request_id), deployment, *move_epoch, false)
            }
            Request::Program { program } => match program {
                None => Ok(Handling::ok(Response::Programmed { start: None })),
                Some(_) => Err(invalid("Storage Server executes no KV program packages")),
            },
            Request::ProgramRecords => Ok(Handling::ok(Response::ProgramRecords {
                records: Vec::new(),
            })),
            Request::Spans { since } => {
                let spans = service::span::spans_in(&service::span::records(), *since, None);
                Ok(Handling::ok(Response::Spans { spans }))
            }
            _ => Err(invalid(&format!(
                "{} is not a request of {:?}",
                <&str>::from(request),
                Role::Head {
                    deployment: deployment.to_owned(),
                    epoch,
                    generation,
                    claim,
                }
            ))),
        }
    }

    /// Dispatches a [`Role::Worker`] request for `(scope, epoch)`.
    fn handle_worker_request(
        &mut self,
        (id, request_id): (ClientId, u64),
        local: bool,
        pid: i32,
        scope: ::storage::protocol::Scope,
        epoch: u64,
        request: &Request,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Request::Quota {
            gpu,
            total,
            limit,
            outside_limit,
            reservations,
        } = request
        {
            return self.reserve(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::Proc(id),
                *gpu,
                (*total, *limit, *outside_limit),
                reservations,
            );
        }
        if !local {
            return Err(invalid("a worker connects on its host"));
        }
        match request {
            Request::WindowBegin { gpu } => self.window_begin(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::Proc(id),
                *gpu,
            ),
            Request::WindowEnd {
                gpu,
                total,
                tag,
                bytes,
            } => self.window_end(
                id,
                hlse_core::device_storage::WindowOwner::Proc(id),
                *gpu,
                *total,
                *tag,
                *bytes,
            ),
            Request::RequestReclaim { gpu, bytes } => {
                let caller = self.proc_caller(id);
                self.request_reclaim(
                    (id, request_id),
                    hlse_core::device_storage::WindowOwner::Proc(id),
                    caller,
                    *gpu,
                    *bytes,
                )
            }
            Request::Retain { keys, at } => self.retain(id, keys, at),
            Request::Unretain { keys, at } => self.unretain(id, keys, at),
            Request::Get { keys, mode, at } => self.get(id, keys, *mode, at),
            Request::Allocate {
                location,
                bytes,
                segment,
            } => self.allocate((id, request_id), *location, *bytes, *segment),
            Request::AllocateBatch {
                location,
                sizes,
                segments,
            } => self.allocate_batch((id, request_id), *location, sizes, segments),
            Request::Put { storages, tensors } => self.put(id, storages, tensors),
            Request::Derive {
                tensors,
                spans,
                rounds,
            } => self.begin_derive(
                (id, request_id),
                &scope.deployment,
                tensors,
                (spans, rounds),
            ),
            Request::PeerWeights { endpoint } => {
                self.peer_weights((id, request_id), &scope.deployment, endpoint)
            }
            Request::Promote { keys } => self.promote(id, keys),
            Request::Release { keys } => self.release(id, keys),
            Request::Place {
                region,
                memory,
                part,
                runs,
                layout,
            } => {
                if !self.current(id) {
                    return Err(tensors::stale(pid, &scope, epoch));
                }
                self.sessions.place(
                    (&scope.deployment, epoch),
                    (region, memory, *part),
                    runs,
                    layout.clone(),
                )
            }
            Request::HostPart {
                region,
                part,
                bytes,
                numa_node,
            } => {
                if !self.current(id) {
                    return Err(tensors::stale(pid, &scope, epoch));
                }
                self.host_part(&scope.deployment, (region, *part), *bytes, *numa_node)
            }
            _ => Err(invalid(&format!(
                "{} is not a worker request",
                <&str>::from(request)
            ))),
        }
    }

    /// Dispatches a [`Role::Transfer`] report, storage lifecycle callback, or device window RPC.
    fn handle_transfer_role(
        &mut self,
        (id, request_id): (ClientId, u64),
        request: &Request,
        descriptors: Vec<OwnedFd>,
    ) -> Result<Handling, (ErrorKind, String)> {
        match request {
            Request::Measured { .. }
            | Request::Copied { .. }
            | Request::Registered { .. }
            | Request::Deregistered { .. } => self.transfer_report(request),
            Request::Allocated {
                request,
                bytes,
                fabric,
                failure,
            } => {
                let descriptor = descriptors.into_iter().next();
                self.allocated(*request, (*bytes, *fabric), failure.as_deref(), descriptor);
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::AllocatedBatch {
                request,
                storages,
                failure,
            } => {
                self.worker_allocated_batch(*request, storages, failure.as_deref(), descriptors);
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Released { storages } => {
                self.released(storages);
                self.on_any_gpu_space_freed();
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Quota {
                gpu,
                total,
                reservations,
                ..
            } => self.reserve(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::TransferServer,
                *gpu,
                (*total, None, None),
                reservations,
            ),
            Request::WindowBegin { gpu } => self.window_begin(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::TransferServer,
                *gpu,
            ),
            Request::WindowEnd {
                gpu,
                total,
                tag,
                bytes,
            } => self.window_end(
                id,
                hlse_core::device_storage::WindowOwner::TransferServer,
                *gpu,
                *total,
                *tag,
                *bytes,
            ),
            Request::RequestReclaim { gpu, bytes } => self.request_reclaim(
                (id, request_id),
                hlse_core::device_storage::WindowOwner::TransferServer,
                reclaim::Caller::Host,
                *gpu,
                *bytes,
            ),
            _ => Err(invalid(&format!(
                "{} is not a request of {:?}",
                <&str>::from(request),
                Role::Transfer
            ))),
        }
    }

    /// Dispatches a cross-host [`Role::Peer`] request after verifying deployment authorization.
    fn handle_peer_request(
        &mut self,
        (id, request_id): (ClientId, u64),
        role: &Role,
        request: &mut Request,
    ) -> Result<Handling, (ErrorKind, String)> {
        match request {
            Request::Weights { deployment } => {
                Self::peer_of(role, deployment)?;
                self.retained_weights(deployment)
            }
            Request::Expose {
                deployment,
                ranges,
                transport,
                reader,
                fabric_only,
            } => {
                Self::peer_of(role, deployment)?;
                self.expose(
                    (id, request_id),
                    deployment,
                    ranges,
                    *transport,
                    *reader,
                    *fabric_only,
                )
            }
            Request::Unexpose { exposure, reader } => {
                let Role::Peer { deployment } = role else {
                    return Err(invalid("not a peer"));
                };
                Ok(self.unexpose(id, deployment, *exposure, *reader))
            }
            Request::WatchFabric { deployment, reader } => {
                Self::peer_of(role, deployment)?;
                if self.connections.version(id) < ::storage::protocol::FABRIC_IMPORT_CACHE {
                    return Err(invalid(
                        "fabric import cache watching requires protocol version 68 or later",
                    ));
                }
                self.watch_fabric(id, deployment, *reader);
                Ok(Handling::Response(Response::WatchingFabric, Vec::new()))
            }
            Request::FabricEvicted { seq } => {
                let Role::Peer { .. } = role else {
                    return Err(invalid("not a peer"));
                };
                self.fabric_evicted(id, *seq)?;
                Ok(Handling::Response(Response::Noted, Vec::new()))
            }
            Request::Borrow {
                deployment,
                session,
                owner,
            } => {
                Self::peer_of(role, deployment)?;
                self.sessions
                    .borrow_lend(id, deployment, (*session, *owner))
            }
            Request::Follow {
                deployment,
                session,
                owner,
            } => {
                Self::peer_of(role, deployment)?;
                self.sessions
                    .follow_lend(id, deployment, (*session, *owner))
            }
            Request::Return {
                deployment,
                session,
                owner,
            } => {
                Self::peer_of(role, deployment)?;
                self.sessions
                    .return_lend(id, deployment, (*session, *owner))
            }
            _ => Err(invalid(&format!(
                "{} is not a request of {role:?}",
                <&str>::from(&*request)
            ))),
        }
    }
}

/// Admits a child's pre-connected IPC channel into [`Server::connections`].
pub(super) fn admit_child_client(
    server: &mut Server,
    child: Child,
    connection: Connection,
    pid: u32,
    pidfd: Arc<OwnedFd>,
) {
    server.connections.insert_client(Client::new(
        connection,
        pid.cast_signed(),
        Some(pidfd),
        Some(child),
    ));
}
