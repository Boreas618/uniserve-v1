//! Supervision service handoff serialization, connection passing, and exec resumption.

use super::*;

/// What a daemon's service hands its next image across an exec: its state,
/// beside the descriptors that travel with it in the order the fields name
/// them.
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
        #[serde(default = "super::super::lease::default_node_lease")]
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
    /// node of its deployment, whose next image binds its [`super::super::Network`] when the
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
    pub(super) fn of(connection: &SocketHandoff) -> Self {
        Self {
            unix: connection.unix,
            received: connection.received.clone(),
        }
    }

    pub(super) fn resume(self, descriptor: OwnedFd) -> anyhow::Result<Connection> {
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
    /// The leader's floor for the member's expiry from the exec it stated before this handoff
    /// ([`Membership::held`]).
    #[serde(default)]
    held: u64,
    #[serde(default)]
    supports_exec: bool,
}

/// The handoff of the supervisor's processes and the node's claims.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct LocalHandoff {
    pub(super) claims: claims::Handoff,
    pub(super) claim_descriptors: usize,
    pub(super) processes: ProcessesHandoff,
    pub(super) process_descriptors: usize,
    pub(super) address: Option<IpAddr>,
}

impl LeaderService {
    /// Whether every connection of the service can pass on now: none has frames left to write or
    /// descriptors left to take.
    pub(super) fn passes_on(&self) -> bool {
        self.peers.values().all(|peer| peer.connection.passes_on())
            && self
                .members
                .iter()
                .all(|member| member.connection.passes_on())
    }

    /// The handoff of everything the service holds, with the updater's ends it held, which a
    /// failed exec gives back to it ([`crate::supervision::Daemon::take_back`]).
    ///
    /// # Errors
    ///
    /// Gives the service back unchanged with why (the inner `Err`) when a descriptor of its
    /// processes or claims cannot be made: that part is handed over first, and changes nothing
    /// when it fails. The connections hand over afterwards, which fails (the outer `Err`) only
    /// for a connection with frames to write, which the handoff began only without
    /// ([`Self::passes_on`]).
    pub(super) fn hand_over(mut self) -> anyhow::Result<Result<Passed, (Box<Self>, anyhow::Error)>> {
        let mut local_descriptors = Vec::new();
        // The storage server drains before it passes on, however long that takes: the members'
        // leases are renewed meanwhile.
        let handed = renewal::renewing(&mut self.members, || {
            self.local.hand_over(&mut local_descriptors)
        });
        match handed {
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
            // Empty: the handoff of the local part refused while this node's Storage Server
            // started, which these await.
            directing: _,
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
            .map_or_else(super::super::lease::default_node_lease, |joins| joins.lease);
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
        // From here until the next image's service goes on, no heartbeat is renewed. Each member
        // that holds a lease and speaks `proto::LEADER_EXEC` is stated the exec first, and holds
        // its lease through the exec's deadline; this leader takes it as lost no earlier than the
        // exec's floor from now. The floor stands whether the statement reaches the member or
        // not: a later floor only waits longer, and a member whose connection failed is lost by
        // the next image.
        let stated = super::super::lease::monotonic_ns();
        let deadline_ms =
            u64::try_from(super::super::lease::EXEC_DEADLINE.as_millis()).unwrap_or(u64::MAX);
        let mut member_handoffs = Vec::with_capacity(members.len());
        for mut member in members {
            if let Some(lease) = member.lease
                && member.version >= proto::LEADER_EXEC
            {
                member.held = member
                    .held
                    .max(super::super::lease::exec_floor(stated, lease));
                let statement = ToMember {
                    kind: Some(to_member::Kind::LeaderExec(LeaderExec { deadline_ms })),
                };
                if let Err(error) = member.connection.deliver(&statement) {
                    tracing::warn!(
                        node_rank = member.node_rank,
                        host = %member.host,
                        %error,
                        "the exec could not be stated to a member whose connection failed"
                    );
                }
            }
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
                held: member.held,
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
/// A leader given `network` ([`super::super::Network`]) accepted no other node and leads several from
/// now on: it joins nodes at its join listener, serves its process socket on its address, the
/// connections that already waited at the previous one becoming its connections, and its node is
/// reached at that address. Every connection, process and claim it held goes on as it was.
#[expect(
    clippy::too_many_arguments,
    reason = "resuming the service thread receives handoff state, descriptors, network sockets, and retained previous image"
)]
pub(crate) fn resume(
    host: String,
    handoff: ServiceHandoff,
    descriptors: Vec<OwnedFd>,
    updater: Updater,
    network: Option<super::super::Network>,
    adopted_launches: Vec<proto::config::EngineArgs>,
    previous: Option<super::super::PreviousImage>,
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
                        super::super::JOIN_WAIT,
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
                    held: member.held,
                    rejoin_handover: None,
                    supports_exec: member.supports_exec,
                });
            }
            let mut rest: std::vec::IntoIter<OwnedFd> = descriptors.collect::<Vec<_>>().into_iter();
            // The storage server's state is restored before the service goes on, however long
            // that takes: the members' leases are renewed meanwhile.
            let mut local = renewal::renewing(&mut adopted_members, || {
                Local::adopt(host.clone(), *local, &mut rest, &adopted_launches, previous)
            })?;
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
                    super::super::JOIN_WAIT,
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
                    directing: Vec::new(),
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
            mut lease,
            local,
        } => {
            let mut leader = leader.resume(next()?)?;
            let mut rest: std::vec::IntoIter<OwnedFd> = descriptors.collect::<Vec<_>>().into_iter();
            // The storage server's state is restored before the service goes on, however long
            // that takes: the lease is held on meanwhile.
            let local = renewal::beating(&mut leader, &mut lease, || {
                Local::adopt(host, *local, &mut rest, &adopted_launches, previous)
            })?;
            tracing::info!("the service goes on from the previous daemon");
            serve_member(local, leader, version, lease, stop)
        }
    }
}
