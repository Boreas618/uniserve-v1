//! Leader supervision event loop, member/peer routing, handover coordination, and stop leases.

use super::*;

/// Initial state handed to [`serve_leader`].
pub(crate) struct LeaderStart {
    pub(crate) host: String,
    pub(crate) local: Local,
    pub(crate) listener: Listener,
    pub(crate) joins: Option<Joins>,
    pub(crate) node_lease: std::time::Duration,
    pub(crate) members: Vec<Membership>,
    pub(crate) updater: Updater,
}

/// Runs the leader's service until `stop`: engines connect on `listener`, `members` joined
/// before, and other nodes may join at `joins`. Returns what it served when `stop` asks for an
/// exec's handoff, and `None` once it stopped.
pub(crate) fn serve_leader(start: LeaderStart, stop: &mut Stop) -> anyhow::Result<Ended> {
    let LeaderStart {
        host,
        local,
        listener,
        joins,
        node_lease,
        members,
        updater,
    } = start;
    let mut nodes = vec![Node {
        node_rank: 0,
        host: host.clone(),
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
            host,
            previous_host: None,
            local,
            listener,
            joins,
            node_lease,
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
            switchover: None,
            next_member_exec: 1,
            member_exec: None,
            collective_arbiter: collective::CollectiveArbiter::default(),
        },
        stop,
    )
}

/// A request that starts something on a node of the deployment that has not joined the leader
/// yet ([`places`]): the service holds it until the node joins, and routes it then, or until its
/// wait ([`Joins::wait`]) ended, and refuses it then, naming the node. A node joins a running
/// deployment once `hlse serve` runs there with the deployment's package, as after an update
/// that added it to `hosts`, whose epoch places its engines there.
pub(super) struct Held {
    owner: storage::Claimant,
    asker: Requester,
    request: Request,
    /// When the wait ends.
    until: std::time::Instant,
}

/// Runs `work`, one step of a service round, and reports it when it held the service thread past
/// the slow-loop threshold ([`::service::loop_stall_threshold_us`]), naming the step `op` and what
/// it served (`detail`). A round serves every engine, client and member of the node one after the
/// other, so a slow step delays every hello, claim and spawn behind it.
pub(super) fn step<T>(
    op: &'static str,
    detail: impl FnOnce() -> String,
    work: impl FnOnce() -> T,
) -> T {
    let wall = std::time::Instant::now();
    let cpu = ::service::thread_cpu_us();
    let done = work();
    let wall_us = u64::try_from(wall.elapsed().as_micros()).unwrap_or(u64::MAX);
    if wall_us >= ::service::loop_stall_threshold_us() {
        ::service::warn_slow_loop(
            "daemon",
            op,
            wall_us,
            ::service::thread_cpu_us().saturating_sub(cpu),
            detail(),
        );
    }
    done
}

/// The name of `request`'s kind, for [`step`]'s reports.
fn request_name(request: &Request) -> &'static str {
    match &request.kind {
        Some(request::Kind::Spawn(_)) => "spawn",
        Some(request::Kind::Stop(_)) => "stop",
        Some(request::Kind::Reserve(_)) => "reserve",
        Some(request::Kind::Claim(_)) => "claim",
        Some(request::Kind::Usage(_)) => "usage",
        Some(request::Kind::KeepWeights(_)) => "keep_weights",
        Some(request::Kind::ThrottleTransfers(_)) => "throttle_transfers",
        Some(request::Kind::Nodes(_)) => "nodes",
        Some(request::Kind::PublishEpochs(_)) => "publish_epochs",
        Some(request::Kind::ConfigureStorage(_)) => "configure_storage",
        Some(request::Kind::Spans(_)) => "spans",
        Some(request::Kind::CopySource(_)) => "copy_source",
        Some(request::Kind::Describe(_)) => "describe",
        Some(request::Kind::ExpirePending(_)) => "expire_pending",
        Some(request::Kind::Gpus(_)) => "gpus",
        Some(request::Kind::GiveUpEpochs(_)) => "give_up_epochs",
        None => "empty",
    }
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

impl LeaderService {
    /// One round: takes everything that arrived and acts on it.
    pub(super) fn round(&mut self) -> anyhow::Result<()> {
        while let Some(connection) = self.listener.try_accept()? {
            self.peers.insert(
                self.next_connection,
                Peer {
                    connection,
                    role: Role::Unidentified,
                    version: 0,
                },
            );
            self.next_connection += 1;
        }

        // Nodes joining the running deployment: an engine that connects
        // from now on learns them, so the next epoch may run ranks there.
        if let Some(joins) = &mut self.joins {
            let window = self.local.supervisor.window();
            for member in joins.admit(&self.members, window)? {
                self.check_rejoin_switchover(&member);
                self.nodes.push(member.node());
                self.nodes.sort_by_key(|node| node.node_rank);
                self.members.push(member);
            }
        }
        // Planned leader switchover commands from the leader node orchestration.
        step("switchover", String::new, || self.serve_switchover_ops());
        // The requests that awaited a node that joined now go to it; those whose wait ended are
        // refused.
        step("held", String::new, || self.serve_held());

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
            let routed = step(
                request_name(&request),
                || "asker=updater".to_owned(),
                || self.route(storage::Claimant::Head, Requester::Updater, &request),
            );
            match routed {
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
            step(
                "close",
                || format!("connection={connection}"),
                || {
                    self.close(connection);
                },
            );
        }

        step("started", String::new, || self.serve_started());
        step("members", String::new, || self.serve_members());
        step("expired", String::new, || self.settle_expired());

        // This node's exits, then the stops they ended: a stop's asker reads each exit before the
        // stop's reply.
        let exits = step("exits", String::new, || self.local.exits());
        for (targets, exit) in exits {
            report_exit(
                targets,
                exit,
                &self.updater.exits,
                &self.updater.wake,
                &mut self.peers,
            );
        }
        for (asker, reply) in self.local.supervisor.stopped() {
            self.stopped_here(asker, reply);
        }
        // Deferred or multiplexed local spawns that settled via `--host-control`.
        for (asker, reply) in self.local.supervisor.spawned() {
            if let Some((spawn, epoch)) = self.spawning.remove(&(asker, reply.id)) {
                self.started(&spawn, epoch, &reply);
            }
            self.deliver(asker, reply);
        }
        // The descriptions that ended on this node.
        for (asker, reply) in self.local.described() {
            self.deliver(asker, reply);
        }

        Ok(())
    }

    /// Takes this node's reply to a stop `asker` asked for: the stop is replied to once every
    /// node replied ([`PendingStop`]).
    fn stopped_here(&mut self, asker: Requester, reply: Reply) {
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
    fn settle_stop(&mut self, key: (Requester, u64)) {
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
            if peer.role == Role::Unidentified {
                match peer.connection.try_recv::<Hello>() {
                    Ok(Some(hello)) => {
                        let greeted = step(
                            "greet",
                            || format!("connection={connection}"),
                            || self.greet(connection, &hello),
                        );
                        if !greeted {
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
                    let asker = Requester::Connection(connection);
                    let reply = step(
                        request_name(&request),
                        || format!("connection={connection} role={role:?}"),
                        || self.route(role.owner(), asker, &request),
                    );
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
                Ok(Some(Upstream {
                    kind: Some(upstream::Kind::CollectiveLease(request)),
                })) => {
                    let host = self.host.clone();
                    let previous_host = self.previous_host.clone();
                    let events = self.collective_arbiter.handle(connection, request, |h| {
                        if h.is_empty() || previous_host.as_deref() == Some(h) {
                            host.clone()
                        } else {
                            h.to_owned()
                        }
                    });
                    if !self.deliver_collective_lease_events(connection, events) {
                        return false;
                    }
                }
                Ok(Some(_)) => {}
                Ok(None) => return true,
                Err(_) => return false,
            }
        }
    }

    /// Responds connection `connection`'s hello: it takes the role the hello states, or is
    /// refused. Returns whether it stays.
    fn greet(&mut self, connection: u64, hello: &Hello) -> bool {
        let agreed = Role::of_hello(hello, &self.links, self.local.supervisor.window());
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
            let _ = self.updater.greetings.send(EngineHello {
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
        // The node releases the listeners the engine's packages held and what they took.
        if let Some(engine) = engine {
            let _ = self
                .updater
                .egress
                .send((engine, proto::process::Report { kind: None }));
        }
        self.stops
            .retain(|&(asker, _), _| asker != Requester::Connection(connection));
        self.spawning
            .retain(|&(asker, _), _| asker != Requester::Connection(connection));
        self.held
            .retain(|held| held.asker != Requester::Connection(connection));
        let lease_events = self.collective_arbiter.disconnect(connection);
        self.deliver_collective_lease_events(connection, lease_events);
        self.local.supervisor.release(connection, engine);
        for member in &mut self.members {
            let _ = member.connection.deliver(&ToMember {
                kind: Some(to_member::Kind::Released(Released { connection, engine })),
            });
        }
    }

    /// Delivers outbound GPU collective lease events to their target connections. Returns `false`
    /// only when writing to `current_connection` itself failed so `serve_peer` closes it.
    fn deliver_collective_lease_events(
        &mut self,
        current_connection: u64,
        events: Vec<(u64, proto::process::CollectiveLeaseEvent)>,
    ) -> bool {
        let mut current_ok = true;
        for (target, event) in events {
            let frame = Downstream {
                kind: Some(downstream::Kind::CollectiveLease(event)),
            };
            if let Some(peer) = self.peers.get_mut(&target)
                && peer.connection.deliver(&frame).is_err()
                && target == current_connection
            {
                current_ok = false;
            }
        }
        current_ok
    }

    /// Reads the members' replies and exits, and fails what a lost member owed.
    pub(super) fn serve_members(&mut self) {
        let mut lost = Vec::new();
        let mut replies = Vec::new();
        let mut exits = Vec::new();
        let mut switchover_replies = Vec::new();
        let mut switchover_dones = Vec::new();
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
                        let asker = Requester::of_wire(connection);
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
                        member.heard = super::super::lease::monotonic_ns();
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
                        let mut launched = None;
                        member.started.retain(|started| {
                            let same = (started.group.as_str(), started.rank, started.generation)
                                == (exit.group.as_str(), exit.rank, exit.generation);
                            if same {
                                launched = launched.or(started.asker);
                            }
                            !same
                        });
                        let reported = Requester::of_wire(connection);
                        let targets = ExitTargets::for_stop(launched.unwrap_or(reported), reported);
                        // The member's report of a process it reaped.
                        exits.push((targets, Termination::relayed(exit)));
                    }
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::HandoverReply(reply)),
                    })) => {
                        switchover_replies.push((member.host.clone(), reply));
                    }
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::HandoverDone(done)),
                    })) => {
                        switchover_dones.push((member.host.clone(), done));
                    }
                    Ok(Some(FromMember {
                        kind: Some(from_member::Kind::MemberExecReply(reply)),
                    })) => {
                        member.heard = super::super::lease::monotonic_ns();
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
        for (host, reply) in switchover_replies {
            self.on_switchover_reply(&host, reply);
        }
        for (host, done) in switchover_dones {
            self.on_switchover_done(&host, done);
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
                    member.started.push(InDoubt::of(&spawn, Some(asker)));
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
        for (targets, exit) in exits {
            report_exit(
                targets,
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
            // in doubt from now on until its lease expires, no earlier than the floor of an exec
            // this leader stated to it, through which it held its lease.
            let expires = super::super::lease::LeaseConfig::from_term(member.lease)
                .expiry(member.heard, member.held);
            let doubted: Vec<InDoubt> = member
                .started
                .iter()
                .cloned()
                .chain(
                    member
                        .forwarded
                        .iter()
                        .filter_map(|key| self.spawning.get(key))
                        .map(|(spawn, _)| InDoubt::of(spawn, None)),
                )
                .map(|launch| InDoubt {
                    expires: Some(expires),
                    ..launch
                })
                .collect();
            tracing::warn!(node_rank = member.node_rank, host = %member.host, launches = doubted.len(), expires_in_ms = expires.saturating_sub(super::super::lease::monotonic_ns()) / 1_000_000, "the node's launches count as ended once its lease expires");
            leased.push((member.node_rank, expires, doubted.clone()));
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
        if let Some(ActiveSwitchover::Taken {
            target, finished, ..
        }) = &mut self.switchover
            && lost_hosts.iter().any(|host| host == target)
        {
            *finished = true;
        }
        if let Some(round) = &mut self.member_exec {
            for host in &lost_hosts {
                if round.pending.remove(host) {
                    round.errors.push((
                        host.clone(),
                        format!("member node {host} disconnected before replying to daemon exec"),
                    ));
                }
            }
            if round.pending.is_empty()
                && let Some(round) = self.member_exec.take()
            {
                let _ = round.reply.send((round.succeeded, round.errors));
            }
        }
        self.members
            .retain(|member| !lost.contains(&member.node_rank));
        self.nodes.retain(|node| !lost.contains(&node.node_rank));
        let keys: Vec<(Requester, u64)> = self.stops.keys().copied().collect();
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
        let now = super::super::lease::monotonic_ns();
        let keys: Vec<(Requester, u64)> = self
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
        let now = super::super::lease::monotonic_ns();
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
    pub(super) fn wait(&self, stop: &mut Stop) -> anyhow::Result<()> {
        let mut descriptors = vec![
            ::service::readable_fd(self.listener.as_raw_fd()),
            stop.waker.poll_fd(),
        ];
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
        descriptors.extend(self.local.poll_fds());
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
            self.switchover_deadline(),
        ]
        .into_iter()
        .flatten()
        .min();
        service::wait_ready(&mut descriptors, timeout)?;
        stop.waker.drain();
        Ok(())
    }

    /// Processes planned leader switchover and member-exec commands from the leader node
    /// orchestration.
    pub(super) fn serve_switchover_ops(&mut self) {
        while let Ok(op) = self.updater.switchover.try_recv() {
            match op {
                SwitchoverOp::Check { target, reply } => {
                    let result = match self.members.iter().find(|member| member.host == target) {
                        Some(member) => Ok(SwitchoverTarget {
                            address: member.address.clone(),
                            peer_secret: self.local.claims.current_peer_secret().map(|s| s.0),
                        }),
                        None => Err(anyhow::anyhow!(
                            "target node {target} is not currently joined to this leader"
                        )),
                    };
                    let _ = reply.send(result);
                }
                SwitchoverOp::Send {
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
                        let _ = reply.send(SwitchoverDecision::Refused(format!(
                            "target node {target} disconnected before switchover state was sent"
                        )));
                        continue;
                    }
                    if let Some(error) = send_err {
                        tracing::warn!(
                            target,
                            revision,
                            %error,
                            "sending switchover payload failed; staying in switching state until target answers or rejoins"
                        );
                    }
                    self.switchover = Some(ActiveSwitchover::AwaitingReply {
                        target,
                        revision,
                        reply,
                    });
                }
                SwitchoverOp::Finish {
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
                    let deadline = std::time::Instant::now() + SWITCHOVER_FINISH_BOUND;
                    match &mut self.switchover {
                        Some(ActiveSwitchover::Taken {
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
                            self.switchover = Some(ActiveSwitchover::Taken {
                                target,
                                revision,
                                done: Some((done, deadline)),
                                finished: !target_connected,
                            });
                        }
                    }
                }
                SwitchoverOp::Cancel => {
                    self.switchover = None;
                }
                SwitchoverOp::SwitchStorage { channel, reply } => {
                    let _ = reply.send(self.local.claims.switch_storage(channel));
                }
                SwitchoverOp::TakeStorageBack(storage) => {
                    self.local.claims.take_storage_back(*storage);
                }
                SwitchoverOp::BeginStopping => {
                    self.local.claims.begin_stopping();
                }
                SwitchoverOp::MemberExec {
                    image,
                    digest,
                    has_sysroot,
                    sysroot,
                    reply,
                } => {
                    if self.members.is_empty() {
                        let _ = reply.send((Vec::new(), Vec::new()));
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
                        let _ = reply.send((Vec::new(), unsupported));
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
                        let _ = reply.send((Vec::new(), errors));
                    } else {
                        self.member_exec = Some(MemberExecRound {
                            id,
                            pending,
                            succeeded: Vec::new(),
                            errors,
                            reply,
                        });
                    }
                }
                SwitchoverOp::MemberExecRollback { hosts, reply } => {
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
                        let _ = reply.send((Vec::new(), errors));
                    } else {
                        self.member_exec = Some(MemberExecRound {
                            id,
                            pending,
                            succeeded: Vec::new(),
                            errors,
                            reply,
                        });
                    }
                }
                SwitchoverOp::MemberExecCommit => {
                    self.local.supervisor.clear_previous();
                    // The deployment is committed to this image and never executes the previous
                    // one again: the node's Storage Server writes its newest image format, and
                    // the node's claim speaks the newest version this image and its Storage
                    // Server share, from now on.
                    self.local.claims.commit();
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
                SwitchoverOp::MemberExecCancel => {
                    self.member_exec = None;
                }
            }
        }
    }

    fn on_member_exec_reply(&mut self, host: &str, reply: MemberExecReply) {
        let matches = self
            .member_exec
            .as_ref()
            .is_some_and(|round| round.id == reply.id);
        if !matches {
            return;
        }
        let finished = if let Some(round) = &mut self.member_exec {
            if round.pending.remove(host) {
                if reply.ok {
                    round.succeeded.push(host.to_owned());
                } else {
                    let message = if reply.error.is_empty() {
                        format!("member node {host} refused daemon exec")
                    } else {
                        reply.error
                    };
                    round.errors.push((host.to_owned(), message));
                }
            }
            round.pending.is_empty()
        } else {
            false
        };
        if finished && let Some(round) = self.member_exec.take() {
            let _ = round.reply.send((round.succeeded, round.errors));
        }
    }

    fn on_switchover_reply(&mut self, host: &str, reply: HandoverReply) {
        let matches = matches!(
            &self.switchover,
            Some(ActiveSwitchover::AwaitingReply {
                target,
                revision,
                ..
            }) if target == host && *revision == reply.revision
        );
        if !matches {
            return;
        }
        let Some(ActiveSwitchover::AwaitingReply {
            target,
            revision,
            reply: tx,
        }) = self.switchover.take()
        else {
            return;
        };
        if reply.taken {
            self.switchover = Some(ActiveSwitchover::Taken {
                target,
                revision,
                done: None,
                finished: false,
            });
            let _ = tx.send(SwitchoverDecision::Taken {
                requests: reply.requests,
                process: reply.process,
                join: (!reply.join.is_empty()).then_some(reply.join),
            });
        } else {
            let reason = if reply.error.is_empty() {
                format!("target node {target} refused the leader switchover")
            } else {
                reply.error
            };
            let _ = tx.send(SwitchoverDecision::Refused(reason));
        }
    }

    fn on_switchover_done(&mut self, host: &str, done: HandoverDone) {
        if let Some(ActiveSwitchover::Taken {
            target,
            revision,
            finished,
            ..
        }) = &mut self.switchover
            && target == host
            && *revision == done.revision
        {
            *finished = true;
        }
    }

    /// If a switchover target crashed and restarted as a member without taking the revision,
    /// `Leadership.tla::Resume` allows the leader to roll back and resume leading.
    fn check_rejoin_switchover(&mut self, member: &Membership) {
        let should_resume = matches!(
            &self.switchover,
            Some(ActiveSwitchover::AwaitingReply { target, revision, .. })
                if *target == member.host
                    && !matches!(member.rejoin_switchover, Some((rev, true, _)) if rev == *revision)
        );
        if !should_resume {
            return;
        }
        let Some(ActiveSwitchover::AwaitingReply {
            target,
            revision,
            reply,
        }) = self.switchover.take()
        else {
            return;
        };
        let reason = match &member.rejoin_switchover {
            Some((rev, false, refused)) if *rev == revision && !refused.is_empty() => {
                refused.clone()
            }
            _ => format!(
                "target node {target} restarted as a member without taking switchover revision {revision}"
            ),
        };
        let _ = reply.send(SwitchoverDecision::Refused(reason));
    }

    fn switchover_deadline(&self) -> Option<std::time::Duration> {
        let Some(ActiveSwitchover::Taken {
            done: Some((_, deadline)),
            finished: false,
            ..
        }) = &self.switchover
        else {
            return None;
        };
        Some(deadline.saturating_duration_since(std::time::Instant::now()))
    }

    pub(super) fn take_finished_switchover(&mut self) -> Option<Sender<anyhow::Result<()>>> {
        let ready = matches!(
            &self.switchover,
            Some(ActiveSwitchover::Taken {
                done: Some((_, deadline)),
                finished,
                ..
            }) if *finished || std::time::Instant::now() >= *deadline
        );
        if !ready {
            return None;
        }
        let Some(ActiveSwitchover::Taken {
            done: Some((tx, _)),
            ..
        }) = self.switchover.take()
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
    fn follow_spawn(&mut self, asker: Requester, request: &Request, reply: Option<&Reply>) {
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

    /// The launches matching stop `request` that ran on lost nodes ([`InDoubt`]): every member
    /// runs under a lease, so each such launch counts as ended once its node's lease expires.
    fn leased_doubt(&self, request: &Request) -> Vec<InDoubt> {
        let Some(request::Kind::Stop(stop)) = &request.kind else {
            return Vec::new();
        };
        self.in_doubt
            .iter()
            .filter(|launch| launch.stopped_by(&stop.group, stop.generation))
            .cloned()
            .collect()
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
    fn deliver(&mut self, asker: Requester, reply: Reply) {
        match asker {
            Requester::Updater => {
                if let Some(waiter) = self.pending.remove(&reply.id) {
                    let _ = waiter.send(reply);
                    let _ = self.updater.wake.send(());
                }
            }
            Requester::Connection(connection) => {
                if let Some(peer) = self.peers.get_mut(&connection) {
                    let _ = peer.connection.deliver(&downstream_reply(reply));
                }
            }
        }
    }

    /// `request` as the leader states it to the node it goes to, or `None` when it goes as it
    /// came; the failed reply when the leader cannot state it.
    fn stated(&mut self, request: &Request) -> Result<Option<Request>, Reply> {
        // A claim that states no Storage Server settings takes the deployment's, here or on the
        // member it goes to: the server a node starts for the claim then serves with them.
        let stated = match &request.kind {
            Some(request::Kind::Claim(claim)) => {
                let mut claim = claim.clone();
                let _ = claim
                    .storage
                    .get_or_insert_with(|| self.local.claims.default_storage_settings());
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
        owner: storage::Claimant,
        asker: Requester,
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
        let leased = self.leased_doubt(request);
        if awaiting.is_empty()
            && leased.is_empty()
            && let Some(reply) = here
        {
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
                        "node {host} did not join the deployment within {wait:?}: run `hlse \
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

    /// Answers what awaited this node's Storage Server once its start ended: the claims of this
    /// node ([`Local::settled`]).
    fn serve_started(&mut self) {
        for (asker, reply) in self.local.settled() {
            self.record_claimed(&reply);
            self.deliver(asker, reply);
        }
    }

    /// Routes one request, served for `owner` as `asker` asked: served here for this node,
    /// forwarded to the node's daemon otherwise, whose reply comes back later. A stop applies to
    /// every node and gets its reply once every node replied to it: it waits in `stops` for this
    /// node's and the members' replies.
    fn route(
        &mut self,
        owner: storage::Claimant,
        asker: Requester,
        request: &Request,
    ) -> Option<Reply> {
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
        self.dispatch(owner, asker, request)
    }

    /// Routes `request` as [`Self::route`] does once it awaits nothing: states it for its node,
    /// then serves it here, forwards it to its node's daemon, or serves it on every node.
    fn dispatch(
        &mut self,
        owner: storage::Claimant,
        asker: Requester,
        request: &Request,
    ) -> Option<Reply> {
        let stated = match self.stated(request) {
            Ok(stated) => stated,
            Err(refused) => return Some(refused),
        };
        let request = stated.as_ref().unwrap_or(request);
        let target = target_host(request);
        let forwarded = ToMember {
            kind: Some(to_member::Kind::Forwarded(Forwarded {
                connection: asker.wire(),
                owner: Some(owner_to_wire(owner)),
                request: Some(request.clone()),
            })),
        };
        match target {
            None => self.stop_everywhere(owner, asker, request, &forwarded),
            Some(target) if target == self.host => {
                let reply = self.local.reply(owner, asker, request);
                if let Some(reply) = &reply {
                    self.record_claimed(reply);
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

    /// Records the TCP endpoint of this node's Storage Server that `reply`, this node's reply to
    /// a claim, states.
    fn record_claimed(&mut self, reply: &Reply) {
        if let Some(reply::Kind::Claimed(claimed)) = &reply.kind
            && !claimed.tcp.is_empty()
        {
            self.record_storage_tcp(0, &claimed.tcp);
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
        Some(request::Kind::ExpirePending(expire)) => Some(expire.host.as_str()),
        Some(request::Kind::PublishEpochs(publish)) => Some(publish.host.as_str()),
        Some(request::Kind::GiveUpEpochs(give_up)) => Some(give_up.host.as_str()),
        Some(request::Kind::ConfigureStorage(configure)) => Some(configure.host.as_str()),
        Some(request::Kind::Spans(query)) => Some(query.host.as_str()),
        Some(request::Kind::CopySource(copy)) => Some(copy.host.as_str()),
        Some(request::Kind::Describe(describe)) => Some(describe.host.as_str()),
        Some(request::Kind::Gpus(query)) => Some(query.host.as_str()),
        Some(request::Kind::Stop(_) | request::Kind::Nodes(_)) | None => None,
    }
}
