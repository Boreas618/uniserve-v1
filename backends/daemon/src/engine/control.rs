//! Starting the deployment's engine process and connecting to it.
//!
//! The leader daemon starts each engine process as a child of a node's
//! supervision, through the process interface like any process of the
//! deployment: [`EngineControl`] connects to the daemon's process socket and
//! asks it to spawn `evoserve engine` on the node, which connects back to the
//! daemon's request socket and says hello. The daemon responds with the
//! engine's specification and waits until the engine reports that it serves;
//! the engine's process lives for as long as its control connection does.
//!
//! A deployment whose worker groups have ranks on several hosts has one engine
//! per host ([`world_hosts`]): the scheduler node's, on the deployment's engine
//! host, and a peer on each other host. They are started together, the daemon
//! having reserved on the scheduler node the two sockets the peers dial (the
//! peer channel and the ranks' host-collective rendezvous), and the engine is
//! the scheduler node's client, which holds its peers' and ends with them.
//!
//! Every wait for an engine's dial ends: with the dial, with the engine's exit where this daemon
//! is told of it (the control connection the process lives under), with the abandonment of what
//! awaits it (an epoch update that ended, a request that went), and with the close of the request
//! socket ([`EngineControl::close`]) once the daemon serves its deployment no more. An engine
//! that dies before it dials is otherwise indistinguishable from one that has not dialled yet,
//! and a wait that outlives what it serves keeps its blocking thread, and with it the process,
//! alive.

use proto::config::EngineArgs;
use std::collections::BTreeMap;
use std::os::fd::AsRawFd as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Context as _;
use proto::admin::NodeUsage;
use proto::process::{self, downstream, event, hello, reply, request, upstream};
use proto::request::wire;
use service::{Cancel, Cancellation, Connection, Listener, Wake, Waker};

use crate::engine::client::{EngineClient, EngineInfo, EngineProcess, EngineState, StatsSink};

/// How [`EngineControl::start`] numbers the engine processes of a world.
#[derive(Debug, Clone, Copy)]
pub enum LaunchNumbers<'a> {
    /// Allocate fresh launch numbers for every host of the world.
    Auto,
    /// Use `first` for the scheduler node and allocate fresh numbers for peers.
    StartingAt(u64),
    /// Use these exact launch numbers in [`world_hosts`] order.
    Exact(&'a [u64]),
}

/// A cluster-wide daemon control operation dispatched over the process socket
/// ([`EngineControl::node_op`]).
#[derive(Debug, Clone)]
pub enum NodeOp<'a> {
    /// Reads Storage Server quotas from every joined node.
    StorageReports,
    /// Publishes committed `epochs` on every host in `hosts`.
    PublishEpochs {
        epochs: &'a [u64],
        hosts: &'a [String],
    },
    /// Retires `retire` on `host`: the deployment's claim there is made for `epoch`, keeping its
    /// `scopes`, and the storage of the retired epochs on the node ends, but for what an epoch
    /// that stays maps. The caller states only epochs whose engines are proven ended.
    RetireEpochs {
        host: &'a str,
        epoch: u64,
        scopes: &'a [process::Scope],
        retire: &'a [u64],
    },
    /// Halves (`true`) or restores (`false`) transfer link byte budgets on every node.
    ThrottleTransfers { halve: bool },
    /// Updates Storage Server settings on every joined node.
    ConfigureStorage(&'a storage::Settings),
    /// Reads daemon and Storage Server ring spans ending at or after `since` (ns).
    NodeSpans { since: u64 },
}

/// The payload returned by [`EngineControl::node_op`].
#[derive(Debug)]
pub enum NodeReply {
    Empty,
    StorageReports(Vec<NodeUsage>),
    ThrottledHosts(Vec<String>),
    NodeSpans(Vec<(String, Vec<service::span::Span>)>),
}

/// The worker group a daemon supervises an engine process under.
pub(crate) const ENGINE_GROUP: &str = "engine";

/// The daemon's process socket as the deployment's head reaches it, as a client that is no link
/// of an engine: what engine control asks for every start, reservation and node operation, and
/// what an engine's client asks to stop the engine's process when its request link fails
/// ([`ProcessSocket::stop`]).
#[derive(Debug, Clone)]
pub struct ProcessSocket {
    /// The daemon's process socket.
    endpoint: service::Endpoint,
    /// The deployment whose head the connections speak for.
    deployment: String,
}

impl ProcessSocket {
    /// The process socket at `endpoint` of the daemon serving `deployment`.
    pub(crate) fn new(endpoint: service::Endpoint, deployment: String) -> Self {
        Self {
            endpoint,
            deployment,
        }
    }

    /// Connects to the daemon's process socket as a client of it, and returns the connection and
    /// the deployment's nodes the daemon's welcome states. The daemon's service responds to every
    /// request on it, so each read of a response ends with the response or with the connection's
    /// end.
    fn connect(&self) -> anyhow::Result<(Connection, Vec<process::Node>)> {
        let mut control = Connection::connect(&self.endpoint)
            .with_context(|| format!("connecting to the daemon at {}", self.endpoint))?;
        let window = crate::supervision::engine_window();
        control.deliver(&process::Hello {
            oldest: window.oldest(),
            newest: window.newest(),
            build: proto::BUILD.to_owned(),
            peer: Some(hello::Peer::Engine(process::Engine {
                deployment: self.deployment.clone(),
                // This connection asks the daemon's supervisor to start and stop processes; it is
                // not one itself, so it states no engine number and no interface, and no command is
                // addressed to it.
                engine: 0,
                interface: 0,
            })),
        })?;
        let welcome: process::Welcome = control
            .recv_next()
            .context("the daemon closed the control connection before its welcome")?;
        if let Some(refusal) = welcome.refusal {
            return Err(
                anyhow::Error::new(refusal).context("the daemon refused the control connection")
            );
        }

        Ok((control, welcome.nodes))
    }

    /// Has the daemon stop launch `generation` of worker group `group` (an engine process is
    /// the launch of its number in [`ENGINE_GROUP`]) on whichever node runs it, and returns once
    /// the daemon reports it stopped.
    ///
    /// The report is the supervision's: a node responds to a stop once it signalled every
    /// process of the launch and reaped it through its pidfd, and at once when it supervises none
    /// of the launch any more, every one having exited and been reaped already; the leader
    /// responds once every node did. Stopping a launch that ended is therefore harmless, and
    /// what returns is the proof that the launch's processes run no more.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, closes the connection before it responds, or
    /// responds with an error: the launch's end is then not proven.
    pub(crate) fn stop(&self, group: &str, generation: u64) -> anyhow::Result<()> {
        let (mut connection, _) = self.connect()?;
        connection.deliver(&process::Upstream {
            kind: Some(upstream::Kind::Request(process::Request {
                id: 1,
                kind: Some(request::Kind::Stop(process::Stop {
                    group: group.to_owned(),
                    generation: Some(generation),
                })),
            })),
        })?;
        let reply = await_reply(&mut connection, 1)
            .with_context(|| format!("awaiting the stop of {group} launch {generation}"))?;
        anyhow::ensure!(
            reply.error.is_empty(),
            "the daemon did not stop {group} launch {generation}: {}",
            reply.error
        );
        anyhow::ensure!(
            matches!(reply.kind, Some(reply::Kind::Stopped(_))),
            "the daemon responded to the stop of {group} launch {generation} with no stop"
        );
        Ok(())
    }
}

pub struct EngineControl {
    /// The request socket engine processes connect back to.
    requests: Listener,
    /// The request socket the previous image passed on, when this control serves another one: the
    /// engines the previous image told to dial again dial it, and every later engine dials
    /// `requests`. A leader that began to lead several nodes in this image keeps its Unix socket
    /// here for its adopted engines, and their next dial, across the next exec, reaches
    /// `requests` ([`EngineControl::resume`]).
    attaching: Option<Listener>,
    request_address: String,
    /// The daemon's process socket, as the deployment's head reaches it.
    processes: ProcessSocket,
    /// This node's host identity, where the engine process runs.
    host: String,
    next_engine: AtomicU64,
    /// Engine handoffs can connect in any order. Reading and assigning
    /// their greetings is serialized; each client keeps its buffered reader.
    incoming: std::sync::Mutex<Incoming>,
    /// Cancelled once the daemon takes no engine's connection any more ([`Self::close`]).
    closing: Cancel,
    /// What every wait for a dial polls of [`Self::closing`].
    closed: Cancellation,
}

/// An engine's request link as its dial left it: its read half, its write half and its hello.
type Link = (Connection, Connection, wire::Hello);

/// The links that dialled before they were awaited, and the accepts awaiting one.
#[derive(Default)]
struct Incoming {
    /// Each waiting link, by the engine number its hello states.
    links: BTreeMap<u64, Link>,
    /// The wake of the accept awaiting each engine number (one accept awaits one engine): an
    /// accept that takes another engine's dial off the socket files it under `links` and wakes
    /// that engine's accept, which would otherwise poll a socket the dial already left.
    awaited: BTreeMap<u64, Wake>,
}

/// Where this daemon learns of the exit of the engine an accept awaits, beside its dial.
enum Exits<'a> {
    /// Nowhere: an epoch update's target, whose process the update's own connection supervises,
    /// or an engine whose process another daemon supervises (a borrowed front). What awaits it
    /// abandons the wait instead.
    Unreported,
    /// The control connection the process lives under ([`EngineControl::spawn`]): its report of
    /// the exit ends the wait, and so does its close, with which the daemon's service ends the
    /// processes the connection asked for.
    Owned(&'a mut Connection),
    /// A control connection the previous image passed on: its report of the exit ends the wait.
    /// Its close is the previous image's, whose accepted side was not passed on, and says
    /// nothing of the engine.
    Passed(&'a mut Connection),
}

impl EngineControl {
    /// Binds the request socket at `socket` for the engines of `deployment`,
    /// which run on host `host` through the daemon whose process socket is
    /// `processes`.
    ///
    /// # Errors
    ///
    /// Fails when the socket cannot be bound.
    pub fn new(
        socket: &Path,
        processes: String,
        host: String,
        deployment: String,
    ) -> anyhow::Result<Self> {
        let processes: service::Endpoint = processes.parse()?;
        // The request socket is reached as the process socket is: a Unix socket on one host (in
        // this daemon's own instance directory, so no other process's socket lies at its path),
        // the same interface's TCP endpoint, on a port the kernel picks, across hosts. Its
        // listener removes a Unix socket's file when it closes.
        let endpoint = match &processes {
            service::Endpoint::Unix(_) => service::Endpoint::unix(socket),
            service::Endpoint::Tcp { host, .. } => service::Endpoint::Tcp {
                host: host.clone(),
                port: 0,
            },
        };
        let requests = Listener::bind(&endpoint)
            .with_context(|| format!("binding the request socket {endpoint}"))?;
        Self::on(requests, None, processes, host, deployment)
    }

    /// Goes on with the request socket the process's previous image passed on, its listening
    /// `descriptor` at `address`, for engines as [`EngineControl::new`] states them: the engines
    /// the previous image told to dial again find it listening.
    ///
    /// A request socket is reached as the process socket is ([`EngineControl::new`]). A Unix
    /// socket passed on beside a TCP process socket is a leader's that began to lead several
    /// nodes in this image: the engines it adopts dial the passed socket, and the engines it
    /// starts, on any node, dial a request socket bound on the process socket's interface.
    ///
    /// # Errors
    ///
    /// Fails when the address or the process socket does not read, or a socket cannot be
    /// taken or bound.
    pub fn resume(
        descriptor: std::os::fd::OwnedFd,
        address: &str,
        processes: String,
        host: String,
        deployment: String,
    ) -> anyhow::Result<Self> {
        let endpoint: service::Endpoint = address.parse()?;
        let passed = Listener::resume(descriptor, &endpoint)
            .with_context(|| format!("going on with the request socket {endpoint}"))?;
        let processes: service::Endpoint = processes.parse()?;
        match (&endpoint, &processes) {
            (
                service::Endpoint::Unix(_),
                service::Endpoint::Tcp {
                    host: interface, ..
                },
            ) => {
                let endpoint = service::Endpoint::Tcp {
                    host: interface.clone(),
                    port: 0,
                };
                let requests = Listener::bind(&endpoint)
                    .with_context(|| format!("binding the request socket {endpoint}"))?;
                Self::on(requests, Some(passed), processes, host, deployment)
            }
            _ => Self::on(passed, None, processes, host, deployment),
        }
    }

    /// A duplicate of the request socket's listening descriptor, which an exec keeps for the
    /// next image ([`EngineControl::resume`]).
    ///
    /// # Errors
    ///
    /// Fails when the descriptor cannot be duplicated.
    pub(crate) fn duplicate_requests(&self) -> std::io::Result<std::os::fd::OwnedFd> {
        self.requests.duplicate()
    }

    /// The control over the request socket `requests`, and `attaching`, the one the previous
    /// image's engines dial when it is another.
    fn on(
        requests: Listener,
        attaching: Option<Listener>,
        processes: service::Endpoint,
        host: String,
        deployment: String,
    ) -> anyhow::Result<Self> {
        let request_address = requests.endpoint().to_string();
        let (closing, closed) = Cancel::new().context("creating the request socket's close")?;
        Ok(Self {
            requests,
            attaching,
            request_address,
            processes: ProcessSocket::new(processes, deployment),
            host,
            next_engine: AtomicU64::new(1),
            incoming: std::sync::Mutex::new(Incoming::default()),
            closing,
            closed,
        })
    }

    /// Takes no engine's connection any more: every wait for a dial in progress fails, and so
    /// does every later one, at once. The daemon closes its request socket when its deployment
    /// ends, passed on to the next image or stopped: what any such wait served is gone, and one
    /// left waiting would hold its blocking thread, and so the daemon's exit, for good. The
    /// socket itself closes, and its file goes, with the last owner of this control. Repeated
    /// calls are harmless.
    pub fn close(&self) {
        self.closing.cancel();
    }

    /// Starts the deployment of `args` as one engine per host of its worker group, numbered
    /// according to `numbers` ([`LaunchNumbers`]), and returns the scheduler node's client,
    /// which holds the peers'. Each process reports that it serves, or that it stands by when
    /// `args` names the previous image.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot start a process, a process exits or does not connect back,
    /// its build speaks an unsupported interface version, or it reports that its start failed.
    pub fn start(
        &self,
        args: EngineArgs,
        numbers: LaunchNumbers<'_>,
        stats: StatsSink,
    ) -> anyhow::Result<EngineClient> {
        let allocated: Vec<u64>;
        let slice: &[u64] = match numbers {
            LaunchNumbers::Auto => {
                let first = self.launch_number();
                allocated = self.allocate_world_numbers(&args.engine_config, first)?;
                &allocated
            }
            LaunchNumbers::StartingAt(first) => {
                allocated = self.allocate_world_numbers(&args.engine_config, first)?;
                &allocated
            }
            LaunchNumbers::Exact(exact) => exact,
        };
        self.start_world(args, slice, stats)
    }

    /// Allocates peer launch numbers following `first` for each host of `config`'s world.
    fn allocate_world_numbers(
        &self,
        config: &proto::config::EngineConfig,
        first: u64,
    ) -> anyhow::Result<Vec<u64>> {
        let hosts = world_hosts(config)?;
        Ok(std::iter::once(first)
            .chain((1..hosts.len()).map(|_| self.launch_number()))
            .collect())
    }

    /// The next launch number of the deployment: the identity of one engine process, which its
    /// launch states, its process link's hello states and every command and report names.
    ///
    /// This control is the deployment's one allocator of them: every engine it starts, a
    /// standby, the engines of an epoch update's target and an adopted deployment's later
    /// engines all take their number here, so one number names one process across the
    /// deployment's hosts.
    pub(crate) fn launch_number(&self) -> u64 {
        self.next_engine.fetch_add(1, Ordering::Relaxed)
    }

    /// Starts the deployment of `args` as one engine per host of its worker group, numbered
    /// `numbers` in [`world_hosts`]'s order (the scheduler node's first), and returns the scheduler
    /// node's client, which holds the peers'.
    fn start_world(
        &self,
        args: EngineArgs,
        numbers: &[u64],
        stats: StatsSink,
    ) -> anyhow::Result<EngineClient> {
        let (launches, inherit) = self.world(args, numbers)?;
        let epoch = launches[0].epoch;
        let parked = launches[0].parked();

        // Every process starts before any is awaited: the scheduler node's waits for its peers.
        let mut controls = Vec::with_capacity(launches.len());
        for (launch, inherit) in launches.iter().zip(inherit) {
            controls.push(self.spawn(launch, inherit)?);
        }
        let mut links = Vec::with_capacity(launches.len());
        let mut versions = Vec::with_capacity(launches.len());
        for (launch, control) in launches.iter().zip(controls.iter_mut()) {
            let (reader, writer, version) = self.welcome(launch.engine, control)?;
            links.push((reader, writer));
            versions.push(version);
        }
        let started = await_started(&mut links, &mut controls, &launches, parked)?;

        let mut clients = Vec::with_capacity(launches.len());
        let mut sinks = std::iter::once(stats);
        for ((((reader, writer), control), version), (launch, (info, state))) in links
            .into_iter()
            .zip(controls)
            .zip(versions)
            .zip(launches.iter().zip(started))
        {
            // A peer holds no scheduler, so it reports no statistics.
            let sink = sinks.next().unwrap_or_else(|| Box::new(|_| {}));
            let process = EngineProcess {
                engine: launch.engine,
                processes: self.processes.clone(),
                control: Some(control),
            };
            clients.push(
                EngineClient::new(reader, writer, epoch, info, state, sink, process)?
                    .on_host(&launch.host)
                    .speaking(version),
            );
        }
        let mut clients = clients.into_iter();
        let scheduler = clients.next().context("a deployment of no engine")?;
        Ok(scheduler.with_peers(clients.collect()))
    }

    /// The launch files of the world of `args` ([`place_world`]), numbered `numbers` (the
    /// scheduler node's first), and the reservations each process inherits. A world of several
    /// hosts meets at two sockets reserved on the scheduler node, which that node's process
    /// inherits and every launch names.
    ///
    /// # Errors
    ///
    /// Fails as [`place_world`] fails, and when the scheduler node does not reserve the sockets.
    fn world(
        &self,
        args: EngineArgs,
        numbers: &[u64],
    ) -> anyhow::Result<(Vec<EngineArgs>, Vec<Vec<u64>>)> {
        let processes = self.processes.endpoint.to_string();
        let interfaces = Interfaces {
            deployment: &self.processes.deployment,
            requests: &self.request_address,
            processes: &processes,
        };
        let mut launches = place_world(args, numbers, &interfaces)?;

        let mut inherit = vec![Vec::new(); launches.len()];
        if launches.len() > 1 {
            let (channel, store) = self.reserve_world(&launches[0].host)?;
            let world = proto::config::World {
                scheduler: numbers[0],
                channel: channel.address.clone(),
                store: store.address.clone(),
                peers: u32::try_from(launches.len() - 1).unwrap_or(u32::MAX),
                inherited: None,
            };
            for launch in &mut launches {
                launch.world = Some(world.clone());
            }
            if let Some(scheduler) = launches[0].world.as_mut() {
                scheduler.inherited = Some(proto::config::Sockets {
                    channel: channel.descriptor,
                    store: store.descriptor,
                });
            }
            inherit[0] = vec![channel.reservation, store.reservation];
            tracing::info!(
                hosts = ?launches.iter().map(|launch| launch.host.as_str()).collect::<Vec<_>>(),
                engines = ?numbers,
                channel = %world.channel,
                store = %world.store,
                "a world whose worker group spans hosts"
            );
        }
        Ok((launches, inherit))
    }

    /// Reserves on `host` the world's two sockets, which the scheduler node's process inherits:
    /// its peer channel's listener and its ranks' host-collective rendezvous.
    fn reserve_world(&self, host: &str) -> anyhow::Result<(process::Reserved, process::Reserved)> {
        let (mut control, _) = self.processes.connect()?;
        let mut reserve = |id| -> anyhow::Result<process::Reserved> {
            control.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id,
                    kind: Some(request::Kind::Reserve(process::Reserve {
                        host: host.to_owned(),
                        group: ENGINE_GROUP.to_owned(),
                        engine: None,
                        routable: true,
                    })),
                })),
            })?;
            let reply = await_reply(&mut control, id).context("awaiting a reservation")?;
            anyhow::ensure!(
                reply.error.is_empty(),
                "reserving a socket on {host}: {}",
                reply.error
            );
            match reply.kind {
                Some(reply::Kind::Reserved(reserved)) => Ok(reserved),
                _ => anyhow::bail!("the daemon sent another reply to a reservation"),
            }
        };
        let channel = reserve(1)?;
        let store = reserve(2)?;
        Ok((channel, store))
    }

    /// Accepts engine `engine`'s request link and welcomes it ([`welcome`]); returns the link's
    /// two ends and the version of the engine interface it agreed on.
    fn welcome(
        &self,
        engine: u64,
        control: &mut Connection,
    ) -> anyhow::Result<(Connection, Connection, u32)> {
        let (reader, mut writer, hello) = self.accept(engine, Exits::Owned(control), None)?;
        let version = welcome(&mut writer, &hello, engine)?;
        tracing::info!(engine, build = %hello.build, version, "the engine process connected; awaiting its start");
        Ok((reader, writer, version))
    }

    /// The deployment the engines serve, which names its storage at the Storage Servers.
    pub(crate) fn deployment(&self) -> &str {
        &self.processes.deployment
    }

    /// The daemon's process socket the engines are supervised through, which stops them.
    pub(crate) fn processes(&self) -> &ProcessSocket {
        &self.processes
    }

    /// The request socket's address, which an engine attaches to
    /// (`EngineClient::attach`).
    /// The host this control's engines run on.
    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn request_address(&self) -> &str {
        &self.request_address
    }

    /// The launch number [`Self::launch_number`] hands out next, which an exec hands to the next
    /// image ([`Self::adopt`]) and which numbers a deployment's first epoch.
    pub fn next_engine(&self) -> u64 {
        self.next_engine.load(Ordering::Relaxed)
    }

    /// Joins an epoch update's target world, which executes `epoch`: every engine of `processes`
    /// (by host and launch generation, the scheduler node's first) the update started dials this
    /// daemon's request socket, is welcomed, and states that it parked. The update commands them
    /// on their process links, so these connections carry only requests once they serve; the
    /// scheduler node's client holds its peers'. `stats` receives its schedulers' statistics.
    ///
    /// Every engine is welcomed before any start is awaited, as a start of this control's own
    /// welcomes its world ([`Self::start`]): an engine starts nothing before its welcome, and the
    /// scheduler node's start waits for every peer of a world that spans hosts to register on the
    /// world's peer channel, so a peer left unwelcomed until the scheduler node parked would hold
    /// both starts until the world's join bound failed them. The starts are then awaited
    /// together, and the first that fails or whose link closes ends the join.
    ///
    /// The update supervises its targets' processes on a connection of its own, so this daemon
    /// is not told here of a target that exits before it dials: the update is, and abandons
    /// itself, and its follower then cancels `abandoned`, which ends the wait for the dial. The
    /// start itself has no bound: an engine loads its ranks, its package's module and captures
    /// its graphs before it states that it parked, and one that exits meanwhile closes its
    /// request link, which ends the wait ([`await_starts`]).
    ///
    /// # Errors
    ///
    /// Fails when `abandoned` is cancelled or the request socket closes ([`Self::close`]) before
    /// every engine dialled, and when an engine speaks no version of the engine interface this
    /// daemon speaks, fails to start, or exits before it stated that it parked.
    pub fn join_target(
        &self,
        processes: &[(String, u64)],
        epoch: u64,
        stats: StatsSink,
        abandoned: &Cancellation,
    ) -> anyhow::Result<EngineClient> {
        let mut links = Vec::with_capacity(processes.len());
        for (_, engine) in processes {
            let (reader, mut writer, hello) =
                self.accept(*engine, Exits::Unreported, Some(abandoned))?;
            let version = welcome(&mut writer, &hello, *engine)?;
            links.push((reader, writer, hello, version));
        }

        let mut readers: Vec<&mut Connection> =
            links.iter_mut().map(|(reader, ..)| reader).collect();
        let started = await_starts(&mut readers, processes)?;

        let mut clients = Vec::with_capacity(processes.len());
        let mut sinks = std::iter::once(stats);
        for (((reader, writer, hello, version), (info, known)), (host, engine)) in
            links.into_iter().zip(started).zip(processes)
        {
            tracing::info!(engine, host, build = %hello.build, version, "the update's target joined this daemon");
            // A peer holds no scheduler, so it reports no statistics.
            let sink = sinks.next().unwrap_or_else(|| Box::new(|_| {}));
            // The update supervises the process on a connection of its own; this daemon's
            // supervision stops it all the same, by its launch number.
            let process = EngineProcess {
                engine: *engine,
                processes: self.processes.clone(),
                control: None,
            };
            clients.push(
                EngineClient::new(reader, writer, epoch, info, known, sink, process)?
                    .speaking(version)
                    .on_host(host),
            );
        }
        let mut clients = clients.into_iter();
        let scheduler = clients.next().context("a target of no engine")?;
        Ok(scheduler.with_peers(clients.collect()))
    }

    /// Takes over the engine `engine` a daemon this one replaced started,
    /// which executes `epoch` and lives under `control`: the engine connects
    /// to this daemon's request socket, as the replaced daemon commanded it
    /// (`EngineClient::attach`), is welcomed, and reports itself ready.
    /// Later engines this control starts take the identities from
    /// `next_engine` on. `stats` receives its schedulers' statistics.
    /// With no control connection, this is a borrowed front: another daemon
    /// retains process ownership and performs recovery, and this daemon learns
    /// nothing of the process's exit, so the wait for the dial ends once its
    /// caller cancels `abandoned`.
    ///
    /// # Errors
    ///
    /// Fails when the engine's process exits or its request link closes before it states its
    /// state, when `abandoned` is cancelled or the request socket closes ([`Self::close`])
    /// before it dialled, when it speaks no version of the engine interface this daemon speaks
    /// (an engine attaching to the next image of another build offers the one version it speaks),
    /// is another engine, or reports anything but ready.
    pub fn adopt(
        &self,
        engine: u64,
        next_engine: u64,
        epoch: u64,
        mut control: Option<Connection>,
        stats: StatsSink,
        abandoned: Option<&Cancellation>,
    ) -> anyhow::Result<EngineClient> {
        self.next_engine.fetch_max(next_engine, Ordering::Relaxed);
        let exits = control.as_mut().map_or(Exits::Unreported, Exits::Passed);
        let (mut reader, mut writer, hello) = self.accept(engine, exits, abandoned)?;
        let version = welcome(&mut writer, &hello, engine)?;
        loop {
            // An attaching engine states its state right after the welcome.
            let message: wire::FromEngine = reader.recv_next()?;
            if let Some(wire::from_engine::Kind::State(state)) = message.kind {
                anyhow::ensure!(
                    state.state == wire::EngineState::Serving as i32,
                    "engine {engine} attached while it does not serve: {}",
                    state.error
                );
                let info = state.info.context("the engine reported no info")?;
                tracing::info!(engine, build = %hello.build, version, "the engine attached");
                // A daemon adopts the engine of its own node, which runs on this host: the
                // updater names the processes it drains and commands by their host
                // (`EngineClient::processes`), as it does for an engine this control started.
                let process = EngineProcess {
                    engine,
                    processes: self.processes.clone(),
                    control,
                };
                return EngineClient::new(
                    reader,
                    writer,
                    epoch,
                    info.try_into()?,
                    EngineState::Serving,
                    stats,
                    process,
                )
                .map(|client| {
                    client
                        .on_host(&self.host)
                        .speaking(version)
                        .built(&hello.build)
                });
            }
        }
    }

    /// Adopts an already-running engine world across a daemon exec or planned leader handover:
    /// accepts the scheduler engine (`processes[0]`, optionally passing its handed-over `control`
    /// connection) and every peer engine (`processes[1..]`), tagging each with its recorded host
    /// identity.
    pub fn adopt_world(
        &self,
        processes: &[(String, u64)],
        next_engine: u64,
        epoch: u64,
        control: Option<Connection>,
        stats: StatsSink,
        abandoned: Option<&Cancellation>,
    ) -> anyhow::Result<EngineClient> {
        let ((head_host, head_engine), rest) = processes
            .split_first()
            .context("an adopted engine world names no process")?;
        let scheduler = self
            .adopt(*head_engine, next_engine, epoch, control, stats, abandoned)?
            .on_host(head_host);
        if rest.is_empty() {
            return Ok(scheduler);
        }
        let mut peers = Vec::with_capacity(rest.len());
        for (peer_host, peer_engine) in rest {
            let peer = self
                .adopt(
                    *peer_engine,
                    next_engine,
                    epoch,
                    None,
                    Box::new(|_| {}),
                    abandoned,
                )?
                .on_host(peer_host);
            peers.push(peer);
        }
        Ok(scheduler.with_peers(peers))
    }

    /// Executes a cluster-wide node control operation over the daemon's process socket.
    ///
    /// # Errors
    ///
    /// Fails when a node's daemon cannot be reached, closes the connection, or refuses the
    /// operation.
    pub fn node_op(&self, op: NodeOp<'_>) -> anyhow::Result<NodeReply> {
        match op {
            NodeOp::StorageReports => self.storage_reports().map(NodeReply::StorageReports),
            NodeOp::PublishEpochs { epochs, hosts } => {
                self.publish_epochs(epochs, hosts)?;
                Ok(NodeReply::Empty)
            }
            NodeOp::RetireEpochs {
                host,
                epoch,
                scopes,
                retire,
            } => {
                self.retire_epochs(host, epoch, scopes, retire)?;
                Ok(NodeReply::Empty)
            }
            NodeOp::ThrottleTransfers { halve } => self
                .throttle_transfers(halve)
                .map(NodeReply::ThrottledHosts),
            NodeOp::ConfigureStorage(settings) => {
                self.configure_storage(settings)?;
                Ok(NodeReply::Empty)
            }
            NodeOp::NodeSpans { since } => self.node_spans(since).map(NodeReply::NodeSpans),
        }
    }

    /// The Storage Server TCP endpoints (`host:port`) the leader knows for the deployment's nodes,
    /// keyed by host identity: empty entries (nodes not serving peers or not yet claimed) are
    /// omitted.
    ///
    /// # Errors
    ///
    /// Fails when the leader's process socket cannot be reached.
    pub(crate) fn storage_endpoints(
        &self,
    ) -> anyhow::Result<std::collections::BTreeMap<String, String>> {
        let (_, nodes) = self.processes.connect()?;
        Ok(nodes
            .into_iter()
            .filter(|node| !node.storage_tcp.is_empty())
            .map(|node| (node.host, node.storage_tcp))
            .collect())
    }

    /// The quotas every node's Storage Server keeps for the deployment, one report per node.
    /// Each node's daemon reads them over its claim, so no engine is asked.
    fn storage_reports(&self) -> anyhow::Result<Vec<NodeUsage>> {
        let (mut connection, nodes) = self.processes.connect()?;
        let mut reports = Vec::with_capacity(nodes.len());
        for (index, node) in nodes.iter().enumerate() {
            let host = node.host.clone();
            connection.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id: index as u64 + 1,
                    kind: Some(request::Kind::Usage(process::UsageQuery {
                        host: host.clone(),
                        deployment: self.processes.deployment.clone(),
                    })),
                })),
            })?;
            let message: process::Downstream = connection
                .recv_next()
                .context("the daemon closed the connection before it reported its quotas")?;
            let Some(downstream::Kind::Reply(reply)) = message.kind else {
                anyhow::bail!("the daemon did not reply to its quota query");
            };
            anyhow::ensure!(
                reply.error.is_empty(),
                "the quotas of {host}: {}",
                reply.error
            );
            let Some(reply::Kind::Usage(report)) = reply.kind else {
                anyhow::bail!("the daemon returned no quota");
            };
            let usage: storage::protocol::Usage = storage::protocol::decode(&report.usage)
                .with_context(|| format!("reading the quotas of {host}"))?;
            reports.push(NodeUsage {
                host,
                quotas: usage.quotas,
                host_storage: usage.host,
                tasks: usage.tasks,
            });
        }
        Ok(reports)
    }

    /// Publishes the committed `epochs` at the Storage Server of each node of `hosts`, through the
    /// claim of the deployment that node's daemon holds: `hosts` are the nodes that claimed the
    /// epochs, and only those hold storage of theirs to publish. A node that holds no claim of
    /// the deployment, or none of an epoch, refuses, and the publication fails naming it.
    /// Publication is atomic within each Storage Server and idempotent, so a caller may ask
    /// again.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, and at the first node that refuses or does not
    /// reply in time.
    fn publish_epochs(&self, epochs: &[u64], hosts: &[String]) -> anyhow::Result<()> {
        let (mut connection, _) = self.processes.connect()?;
        for host in hosts {
            connection.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id: 1,
                    kind: Some(request::Kind::PublishEpochs(process::PublishEpochs {
                        host: host.clone(),
                        deployment: self.processes.deployment.clone(),
                        epochs: epochs.to_vec(),
                    })),
                })),
            })?;
            let message: process::Downstream = connection
                .recv_next()
                .context("the daemon closed the connection before it reported epoch publication")?;
            let Some(downstream::Kind::Reply(reply)) = message.kind else {
                anyhow::bail!("the daemon did not reply to epoch publication");
            };
            anyhow::ensure!(
                reply.error.is_empty(),
                "publishing epochs at {host}: {}",
                reply.error
            );
            anyhow::ensure!(
                matches!(reply.kind, Some(reply::Kind::EpochsPublished(_))),
                "the daemon returned no publication result"
            );
        }
        Ok(())
    }

    /// Claims the deployment at the Storage Server of `host` for `epoch`, keeping `scopes`, and
    /// retires `retire` there with the claim ([`NodeOp::RetireEpochs`]).
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, or the node refuses the claim or does not reply.
    fn retire_epochs(
        &self,
        host: &str,
        epoch: u64,
        scopes: &[process::Scope],
        retire: &[u64],
    ) -> anyhow::Result<()> {
        let (mut connection, _) = self.processes.connect()?;
        connection.deliver(&process::Upstream {
            kind: Some(upstream::Kind::Request(process::Request {
                id: 1,
                kind: Some(request::Kind::Claim(process::Claim {
                    host: host.to_owned(),
                    deployment: self.processes.deployment.clone(),
                    scopes: scopes.to_vec(),
                    // The node's daemon states the deployment's Storage Server settings, the
                    // leader's the deployment's peer secret.
                    storage: None,
                    epoch,
                    retire: retire.to_vec(),
                    release: Vec::new(),
                    peer_secret: Vec::new(),
                })),
            })),
        })?;
        let message: process::Downstream = connection
            .recv_next()
            .context("the daemon closed the connection before it replied to the claim")?;
        let Some(downstream::Kind::Reply(reply)) = message.kind else {
            anyhow::bail!("the daemon did not reply to the claim");
        };
        anyhow::ensure!(
            reply.error.is_empty(),
            "retiring epochs {retire:?} at {host}: {}",
            reply.error
        );
        Ok(())
    }

    /// Has every node's daemon halve, or restore when not `halve`, the byte
    /// budgets of the links the deployment's transfers use, and returns the
    /// hosts that took it. A node that holds no claim of the deployment has
    /// nothing to throttle and says so in its reply.
    ///
    /// # Errors
    ///
    /// Fails when a node's daemon cannot be reached or refuses.
    fn throttle_transfers(&self, halve: bool) -> anyhow::Result<Vec<String>> {
        let (mut connection, nodes) = self.processes.connect()?;
        let mut hosts = Vec::with_capacity(nodes.len());
        for node in nodes {
            connection.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id: 1,
                    kind: Some(request::Kind::ThrottleTransfers(
                        process::ThrottleTransfers {
                            host: node.host.clone(),
                            deployment: self.processes.deployment.clone(),
                            halve,
                        },
                    )),
                })),
            })?;
            let message: process::Downstream = connection
                .recv_next()
                .context("the daemon closed the connection before it reported the throttle")?;
            let Some(downstream::Kind::Reply(reply)) = message.kind else {
                anyhow::bail!("the daemon did not reply to the throttle");
            };
            anyhow::ensure!(
                reply.error.is_empty(),
                "throttling transfers at {}: {}",
                node.host,
                reply.error
            );
            hosts.push(node.host);
        }
        Ok(hosts)
    }

    /// Has every node's daemon have the deployment's Storage Server there serve with
    /// `settings` (`Request::ConfigureStorage`), and returns once each node's server serves
    /// with them: a running server takes the settings it reads when it acts at once, and the
    /// others across its daemon's next exec.
    ///
    /// # Errors
    ///
    /// Fails when a node's daemon cannot be reached, and at the first node whose server cannot
    /// take the settings, naming it.
    fn configure_storage(&self, settings: &storage::Settings) -> anyhow::Result<()> {
        let (mut connection, nodes) = self.processes.connect()?;
        for (index, node) in nodes.iter().enumerate() {
            connection.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id: index as u64 + 1,
                    kind: Some(request::Kind::ConfigureStorage(process::ConfigureStorage {
                        host: node.host.clone(),
                        deployment: self.processes.deployment.clone(),
                        storage: Some(settings.into()),
                    })),
                })),
            })?;
            let reply = await_reply(&mut connection, index as u64 + 1)
                .context("awaiting the Storage Server's settings")?;
            anyhow::ensure!(
                reply.error.is_empty(),
                "the Storage Server of {}: {}",
                node.host,
                reply.error
            );
            anyhow::ensure!(
                matches!(reply.kind, Some(reply::Kind::StorageConfigured(_))),
                "the daemon of {} responded to the settings with no result",
                node.host
            );
        }
        Ok(())
    }

    /// The spans every node of the deployment keeps in its rings that ended at or after `since`
    /// (nanoseconds since the Unix epoch), each node's daemon's and Storage Server's together
    /// with the node's host (`Request::Spans`).
    ///
    /// # Errors
    ///
    /// Fails when a node's daemon cannot be reached or cannot read them.
    fn node_spans(&self, since: u64) -> anyhow::Result<Vec<(String, Vec<service::span::Span>)>> {
        let (mut connection, nodes) = self.processes.connect()?;
        let mut spans = Vec::new();
        let mut id = 0;
        for node in &nodes {
            // Each reply is one page of the node's spans, which fits a message; the read asks
            // for pages until the last.
            let mut read = Vec::new();
            let mut start = Some(since);
            while let Some(since) = start {
                id += 1;
                connection.deliver(&process::Upstream {
                    kind: Some(upstream::Kind::Request(process::Request {
                        id,
                        kind: Some(request::Kind::Spans(process::SpansQuery {
                            host: node.host.clone(),
                            deployment: self.processes.deployment.clone(),
                            since,
                        })),
                    })),
                })?;
                let reply = await_reply(&mut connection, id).context("awaiting a node's spans")?;
                anyhow::ensure!(
                    reply.error.is_empty(),
                    "the spans of {}: {}",
                    node.host,
                    reply.error
                );
                let Some(reply::Kind::Spans(page)) = reply.kind else {
                    anyhow::bail!(
                        "the daemon of {} responded to its spans with none",
                        node.host
                    );
                };
                let decoded: Vec<service::span::Span> = service::msgpack::decode(&page.spans)
                    .with_context(|| format!("reading the spans of {}", node.host))?;
                read.extend(decoded);
                start = page.next;
            }
            spans.push((node.host.clone(), read));
        }
        Ok(spans)
    }

    /// What an epoch update starts the world of one target replica with: the launch file of each of
    /// its engines, numbered `numbers` (the launch generations, the scheduler node's first), with
    /// the reservations it inherits ([`Self::world`]).
    ///
    /// # Errors
    ///
    /// As [`Self::world`].
    pub(crate) fn target_world(
        &self,
        args: &EngineArgs,
        numbers: &[u64],
    ) -> anyhow::Result<Vec<(EngineArgs, Vec<u64>)>> {
        let (launches, inherit) = self.world(args.clone(), numbers)?;
        Ok(launches.into_iter().zip(inherit).collect())
    }

    /// Has the daemon of `launch`'s host start the engine `launch` describes, inheriting the
    /// sockets of `inherit`; returns the control connection the process lives under.
    fn spawn(&self, launch: &EngineArgs, inherit: Vec<u64>) -> anyhow::Result<Connection> {
        let engine = launch.engine;
        let host = launch.host.as_str();
        // A host of the deployment that has not joined yet is waited for by the leader's service,
        // which holds the copy and the spawn below until it joins or refuses them naming it.
        let (mut control, _) = self.processes.connect()?;
        anyhow::ensure!(
            host == self.host || matches!(self.processes.endpoint, service::Endpoint::Tcp { .. }),
            "a remote engine needs the deployment's network control address"
        );

        // The engine builds the deployment's module from its node's copy of the source, and
        // compiles the kernel sources its node keeps by their digests.
        control.deliver(&process::Upstream {
            kind: Some(upstream::Kind::Request(process::Request {
                id: 2,
                kind: Some(request::Kind::CopySource(crate::package::copy::request(
                    host,
                    launch.engine_config.package.as_ref(),
                    &launch.engine_config.builtins,
                ))),
            })),
        })?;
        let reply =
            await_reply(&mut control, 2).context("awaiting the copy of the module's source")?;
        anyhow::ensure!(
            reply.error.is_empty(),
            "copying the source of the deployment's module to {host}: {}",
            reply.error
        );

        // The engine finds the modules the deployment's revision records by their keys: a
        // relaunch, a standby and a restarted node compile none of them.
        let mut launch = launch.clone();
        launch.module_keys =
            crate::package::revision::recorded_module_keys(&self.processes.deployment)?;
        control.deliver(&process::Upstream {
            kind: Some(upstream::Kind::Request(process::Request {
                id: 1,
                kind: Some(request::Kind::Spawn(process::Spawn {
                    host: host.to_owned(),
                    group: ENGINE_GROUP.to_owned(),
                    rank: launch.rank,
                    generation: engine,
                    inherit,
                    // The node that starts the process runs it from its daemon's image and passes
                    // it the launch.
                    launch: serde_json::to_vec(&launch).context("encoding the launch file")?,
                })),
            })),
        })?;
        let reply = await_reply(&mut control, 1).context("awaiting the engine's start")?;
        anyhow::ensure!(
            reply.error.is_empty(),
            "starting the engine process on {host}: {}",
            reply.error
        );
        if let Some(reply::Kind::Spawned(spawned)) = reply.kind {
            tracing::info!(
                engine,
                host,
                pid = spawned.pid,
                "started the engine process"
            );
        }
        Ok(control)
    }

    /// Accepts engine `engine`'s connection to the request socket.
    ///
    /// The wait blocks on the request socket and on what ends it otherwise ([`Exits`]): the
    /// engine's exit where this daemon is told of it, `abandoned` once what awaits the engine
    /// lets go of it, and the request socket's close ([`Self::close`]). An engine dials as the
    /// first thing it does. Engines dial in any order; one that dials before it is awaited waits
    /// in `incoming` under the number it states, and the accept awaiting it, if any, is woken.
    ///
    /// # Errors
    ///
    /// Fails when the engine's exit is reported first, when `abandoned` is cancelled or the
    /// request socket closes first, and when accepting fails.
    fn accept(
        &self,
        engine: u64,
        mut exits: Exits<'_>,
        abandoned: Option<&Cancellation>,
    ) -> anyhow::Result<Link> {
        let mut woken = Waker::new().context("creating the accept's wake")?;
        // Registered before the first look, so a dial another accept takes meanwhile wakes this
        // one rather than leaving it to poll a socket the dial already left.
        let _awaiting = Awaiting::register(&self.incoming, engine, woken.wake());
        loop {
            if let Some(link) = self.take(engine)? {
                return Ok(link);
            }
            anyhow::ensure!(
                !self.closed.is_cancelled(),
                "this daemon's request socket closed before engine {engine} dialled: the daemon \
                 serves its deployment no more"
            );
            anyhow::ensure!(
                !abandoned.is_some_and(Cancellation::is_cancelled),
                "the wait for engine {engine}'s dial was abandoned: what awaited it ended"
            );
            match &mut exits {
                Exits::Unreported => {}
                Exits::Owned(control) => {
                    anyhow::ensure!(
                        still_serving(control)?,
                        "the control connection engine {engine}'s process lived under closed \
                         before it dialled: the daemon's service ended the process with it"
                    );
                }
                Exits::Passed(control) => match still_serving(control) {
                    Ok(true) => {}
                    // The handover's own connection, whose accepted side was not passed on:
                    // this end reads closed at the first look. Which peer ended is the whole
                    // content of the failure, and this one is the previous image - the engine may
                    // be serving perfectly well, and the dial below is what says so.
                    Ok(false) => {
                        tracing::info!(
                            engine,
                            "the adopted control connection closed; waiting for the engine \
                             to dial this daemon's request socket"
                        );
                        exits = Exits::Unreported;
                    }
                    Err(error) => {
                        tracing::warn!(
                            engine,
                            %error,
                            "the engine's process connection closed while this daemon was adopting it"
                        );
                        return Err(error);
                    }
                },
            }
            // A dial, a wake, an exit's report, the abandonment or the close ends the wait.
            let mut descriptors = vec![
                readable(self.requests.as_raw_fd()),
                woken.poll_fd(),
                self.closed.poll_fd(),
            ];
            descriptors.extend(
                self.attaching
                    .as_ref()
                    .map(|attaching| readable(attaching.as_raw_fd())),
            );
            descriptors.extend(abandoned.map(Cancellation::poll_fd));
            if let Exits::Owned(control) | Exits::Passed(control) = &exits {
                descriptors.extend(control.poll_fds());
            }
            service::wait_ready(&mut descriptors, None)?;
            woken.drain();
        }
    }

    /// Engine `engine`'s link, if it dialled: one another accept filed, or one waiting in the
    /// request socket's queue. Every other link the queue holds is filed under the number its
    /// hello states, and the accept awaiting that number is woken.
    ///
    /// # Errors
    ///
    /// Fails when accepting fails, or a link closes before its hello.
    fn take(&self, engine: u64) -> anyhow::Result<Option<Link>> {
        let mut incoming = ::service::lock(&self.incoming);
        if let Some(link) = incoming.links.remove(&engine) {
            return Ok(Some(link));
        }
        loop {
            // The previous image's engines dial the socket it passed on, every other engine
            // the one this control bound.
            let attached = match &self.attaching {
                Some(attaching) => attaching.try_accept(),
                None => Ok(None),
            };
            let accepted = match attached.context("accepting the engine's connection")? {
                Some(accepted) => Some(accepted),
                None => self
                    .requests
                    .try_accept()
                    .context("accepting the engine's connection")?,
            };
            let Some(mut reader) = accepted else {
                return Ok(None);
            };
            let writer = reader.writer()?;
            // An engine's first message on its request link is its hello.
            let hello: wire::Hello = reader
                .recv_next()
                .context("the engine closed its request link before its hello")?;
            // Whose dial this is: the next image waits for one engine's front, and a connection it
            // cannot use is otherwise indistinguishable from one that never arrived — the
            // difference between an engine that dialled the wrong daemon and one that never
            // dialled at all.
            tracing::info!(
                awaited = engine,
                stated = hello.engine,
                interface = hello.interface,
                "an engine connected to this daemon's request socket"
            );
            if hello.engine == engine {
                return Ok(Some((reader, writer, hello)));
            }
            if let Some(awaiting) = incoming.awaited.get(&hello.engine) {
                awaiting.wake();
            }
            incoming.links.insert(hello.engine, (reader, writer, hello));
        }
    }
}

/// An accept's registration as the one awaiting its engine's dial ([`Incoming::awaited`]), which
/// ends with the accept however it returns.
struct Awaiting<'a> {
    incoming: &'a std::sync::Mutex<Incoming>,
    engine: u64,
}

impl<'a> Awaiting<'a> {
    fn register(incoming: &'a std::sync::Mutex<Incoming>, engine: u64, wake: Wake) -> Self {
        ::service::lock(incoming).awaited.insert(engine, wake);
        Self { incoming, engine }
    }
}

impl Drop for Awaiting<'_> {
    fn drop(&mut self) {
        ::service::lock(self.incoming).awaited.remove(&self.engine);
    }
}

/// Responds to the hello `hello` that engine `engine` said on its request link with this daemon's
/// welcome, written on `writer`, the link's write half: the daemon's half of the request
/// interface's handshake, wherever the link was made (this control's request socket, or a pair a
/// test made). The engine is served in the newest version of the engine interface both windows
/// hold (this daemon's, [`crate::supervision::engine_window`]), which the welcome states; an
/// engine whose window shares none with this daemon's, or one that states another number, is
/// refused in the welcome with the typed refusal. Returns the version agreed on.
///
/// # Errors
///
/// When the welcome cannot be written, or the engine is refused (the refusal, as the error).
pub(crate) fn welcome(
    writer: &mut Connection,
    hello: &wire::Hello,
    engine: u64,
) -> anyhow::Result<u32> {
    let agreed = proto::agree(
        hello.oldest,
        hello.newest,
        crate::supervision::engine_window(),
    )
    .map_err(wire::Refusal::of_versions)
    .and_then(|version| {
        if hello.engine == engine {
            Ok(version)
        } else {
            Err(wire::Refusal {
                reason: Some(wire::refusal::Reason::Engine(wire::EngineMismatch {
                    stated: hello.engine,
                    expected: engine,
                })),
            })
        }
    });
    writer.deliver(&wire::Welcome {
        build: proto::BUILD.to_owned(),
        refusal: agreed.as_ref().err().cloned(),
        event_window: crate::engine::client::EVENT_WINDOW,
        version: agreed.as_ref().map_or(0, |version| *version),
    })?;
    agreed.map_err(|refusal| anyhow::Error::new(refusal).context("refused the engine"))
}

/// What the state `state` an engine states on its request link says of its start: the state the
/// start ended in, parked or serving, with what the engine serves; `None` while it starts.
///
/// # Errors
///
/// When the start failed, with the engine's reason, or the engine states no info with the state
/// its start ended in.
pub(crate) fn start_state(state: wire::State) -> anyhow::Result<Option<(EngineInfo, EngineState)>> {
    let ended = match wire::EngineState::try_from(state.state) {
        Ok(wire::EngineState::Parked) => EngineState::Parked,
        Ok(wire::EngineState::Serving) => EngineState::Serving,
        Ok(wire::EngineState::Failed) => {
            anyhow::bail!("the engine failed to start: {}", state.error)
        }
        _ => return Ok(None),
    };
    let info = state.info.context("the engine reported no info")?;
    Ok(Some((info.try_into()?, ended)))
}

/// Reads the request links `readers` of the engines `engines` (by host and launch number, in the
/// links' order), which this daemon welcomed, until each engine states how its start ended, and
/// returns that in the same order: the state, parked or serving, with what the engine serves. The
/// wait blocks on every link at once, so the first start that fails or link that closes ends it
/// whichever engine it is.
///
/// # Errors
///
/// When a start failed, with the engine's reason; when a link fails or closes before its engine
/// stated how its start ended; and as [`start_state`] refuses a state.
fn await_starts(
    readers: &mut [&mut Connection],
    engines: &[(String, u64)],
) -> anyhow::Result<Vec<(EngineInfo, EngineState)>> {
    let mut started: Vec<Option<(EngineInfo, EngineState)>> =
        (0..readers.len()).map(|_| None).collect();
    loop {
        for (index, reader) in readers.iter_mut().enumerate() {
            let (host, engine) = &engines[index];
            while started[index].is_none() {
                let message = reader
                    .try_recv::<wire::FromEngine>()
                    .with_context(|| format!("engine {engine} on {host} as it started"))?;
                let Some(message) = message else {
                    break;
                };
                if let Some(wire::from_engine::Kind::State(state)) = message.kind {
                    started[index] =
                        start_state(state).with_context(|| format!("engine {engine} on {host}"))?;
                }
            }
        }
        if started.iter().all(Option::is_some) {
            return Ok(started.into_iter().flatten().collect());
        }

        // A state, or a close, on any link still starting ends the wait.
        let mut descriptors = Vec::new();
        for (index, reader) in readers.iter().enumerate() {
            if started[index].is_none() {
                descriptors.extend(reader.poll_fds());
            }
        }
        service::wait_ready(&mut descriptors, None)?;
    }
}

/// Reads the reply `id` on a control connection. The daemon's service responds to every request on
/// it, so the read ends with the reply or with the connection's end.
fn await_reply(control: &mut Connection, id: u64) -> anyhow::Result<process::Reply> {
    loop {
        let message: process::Downstream = control.recv_next()?;
        if let Some(downstream::Kind::Reply(reply)) = message.kind
            && reply.id == id
        {
            return Ok(reply);
        }
    }
}

/// Waits until every process of a world reported that it serves, or that it stands by when
/// `standby`, and returns what each reported. The first failure ends the wait: a process that
/// reports its start failed, or exits, as its control connection says. The wait blocks on every
/// process's request link and control connection at once.
fn await_started(
    links: &mut [(Connection, Connection)],
    controls: &mut [Connection],
    launches: &[EngineArgs],
    parked: bool,
) -> anyhow::Result<Vec<(EngineInfo, EngineState)>> {
    let mut started: Vec<Option<(EngineInfo, EngineState)>> =
        (0..links.len()).map(|_| None).collect();
    loop {
        for (index, (reader, _)) in links.iter_mut().enumerate() {
            if started[index].is_some() {
                continue;
            }
            let engine = launches[index].engine;
            let host = &launches[index].host;
            while let Some(message) = reader.try_recv::<wire::FromEngine>()? {
                let Some(wire::from_engine::Kind::State(state)) = message.kind else {
                    continue;
                };
                match wire::EngineState::try_from(state.state) {
                    Ok(reported @ (wire::EngineState::Serving | wire::EngineState::Parked))
                        if (reported == wire::EngineState::Parked) == parked =>
                    {
                        let info = state.info.context("the engine reported no info")?;
                        let state = if parked {
                            tracing::info!(
                                engine,
                                host,
                                "the engine parked beside the previous image"
                            );
                            EngineState::Parked
                        } else {
                            tracing::info!(
                                engine,
                                host,
                                schedulers = info.schedulers,
                                "the engine serves"
                            );
                            EngineState::Serving
                        };
                        started[index] = Some((info.try_into()?, state));
                        break;
                    }
                    Ok(wire::EngineState::Failed) => {
                        // The failed engine closes its workers and exits;
                        // their storage is free once it has.
                        await_exit(reader, &mut controls[index]);
                        anyhow::bail!("the engine on {host} failed to start: {}", state.error);
                    }
                    _ => {}
                }
            }
        }
        if started.iter().all(Option::is_some) {
            return Ok(started.into_iter().flatten().collect());
        }
        let mut descriptors = Vec::new();
        for (index, control) in controls.iter_mut().enumerate() {
            if started[index].is_none() {
                exited(control)
                    .with_context(|| format!("the engine on {}", launches[index].host))?;
                descriptors.extend(control.poll_fds());
                descriptors.extend(links[index].0.poll_fds());
            }
        }
        // A state on a request link or an exit on a control connection ends the wait.
        service::wait_ready(&mut descriptors, None)?;
    }
}

/// Whether the control connection still reports a serving engine: `Ok(false)` when it has
/// closed, which is a connection ending rather than an engine exit.
fn still_serving(control: &mut Connection) -> anyhow::Result<bool> {
    match exited(control) {
        Ok(()) => Ok(true),
        Err(error) => match error.downcast_ref::<std::io::Error>() {
            Some(closed) if closed.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
            _ => Err(error),
        },
    }
}

/// Waits until the engine process that reported its failure exited: the daemon reports the exit
/// on its control connection `control`, and the process's end closes its request link `reader`.
/// Whichever comes first ends the wait.
fn await_exit(reader: &mut Connection, control: &mut Connection) {
    loop {
        if exited(control).is_err() {
            return;
        }
        // A process that goes closes this connection, and the daemon then forgets it without
        // reporting an exit on `control`.
        loop {
            match reader.try_recv::<wire::FromEngine>() {
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(_) => return,
            }
        }
        let mut descriptors = control.poll_fds().to_vec();
        descriptors.extend(reader.poll_fds());
        if service::wait_ready(&mut descriptors, None).is_err() {
            return;
        }
    }
}

/// Fails when the daemon reported the engine process's exit on its control
/// connection, with its exit status and the error it stated as it ended (its exit reason).
fn exited(control: &mut Connection) -> anyhow::Result<()> {
    while let Some(message) = control.try_recv::<process::Downstream>()? {
        if let Some(downstream::Kind::Event(process::Event {
            kind: Some(event::Kind::Exit(exit)),
        })) = message.kind
        {
            if exit.reason.is_empty() {
                anyhow::bail!("the engine process exited ({})", exit.status);
            }
            anyhow::bail!(
                "the engine process exited ({}): {}",
                exit.status,
                exit.reason
            );
        }
    }
    Ok(())
}

/// A `pollfd` waiting for `fd` to become readable.
fn readable(fd: std::os::fd::RawFd) -> libc::pollfd {
    libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    }
}

/// What a node's engine reaches, as its launch file states it.
pub(crate) struct Interfaces<'a> {
    /// The deployment the process serves, by its name.
    pub(crate) deployment: &'a str,
    /// The leader daemon's request interface.
    pub(crate) requests: &'a str,
    /// The daemon's process interface.
    pub(crate) processes: &'a str,
}

/// The launch files of the world of `args`, one engine per host of its worker groups in
/// [`world_hosts`]'s order (the scheduler node's first), numbered `numbers`: each process with its
/// host's place in a world of every rank of the deployment ([`world_size`]), all in the epoch of
/// the first. Where the processes meet is stated by the start that reserves the world's sockets.
///
/// # Errors
///
/// Fails when `numbers` does not number every host, and as [`world_hosts`] and [`place_on`] fail.
fn place_world(
    args: EngineArgs,
    numbers: &[u64],
    interfaces: &Interfaces<'_>,
) -> anyhow::Result<Vec<EngineArgs>> {
    let hosts = world_hosts(&args.engine_config)?;
    anyhow::ensure!(
        numbers.len() == hosts.len(),
        "{} engine numbers for the engines of {} hosts",
        numbers.len(),
        hosts.len()
    );
    let world_size = world_size(&args.engine_config)?;
    let mut launches = hosts
        .iter()
        .zip(numbers)
        .map(|(host, number)| place_on(args.clone(), *number, interfaces, host, world_size))
        .collect::<anyhow::Result<Vec<_>>>()?;

    // A new epoch takes its first engine's number, on every host.
    let epoch = launches[0].epoch;
    for launch in &mut launches {
        launch.epoch = epoch;
    }
    Ok(launches)
}

/// The ranks of the deployment's worker groups one host holds: an engine's place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HostRanks {
    /// The host, by host identity.
    pub(crate) host: String,
    /// The deployment rank of the first rank it holds, in the numbering of every worker group's
    /// ranks in the order the groups are stated: the rank its launch states and its process is
    /// supervised under. The host's other ranks need not follow it, since each group of a
    /// deployment may place ranks on several hosts.
    pub(crate) first: u32,
    /// The CUDA ordinals of its ranks, in rank order, each once: a device may hold ranks of
    /// several groups.
    pub(crate) devices: Vec<u32>,
}

/// The Storage Server scopes of `config`'s ranks on `host`: each rank's worker
/// group and its number in the deployment, its place among the ranks of the
/// deployment's groups in their order
/// ([`proto::config::WorkerGroupConfig::first_ranks`]), as the engine numbers
/// its ranks. A rank's workers retain their tensors under this scope, and a
/// claim of the epoch states the scopes it places on the node: one that leaves
/// a scope out ends the epoch's retention of it.
pub(crate) fn host_scopes(
    config: &proto::config::EngineConfig,
    host: &str,
) -> Vec<proto::process::Scope> {
    host_ranks(config, host)
        .into_iter()
        .map(|(scope, _)| scope)
        .collect()
}

/// The ranks of `config` on `host`, in the order of their numbers: each rank's
/// Storage Server scope ([`host_scopes`]) with the CUDA ordinal of the device the
/// rank runs on (`None` for a device of another kind), which the rank's
/// storage lies on.
pub(crate) fn host_ranks(
    config: &proto::config::EngineConfig,
    host: &str,
) -> Vec<(proto::process::Scope, Option<u32>)> {
    let groups = &config.parallel.worker_groups;
    let firsts = proto::config::WorkerGroupConfig::first_ranks(groups);
    let mut ranks = Vec::new();
    for (first, group) in firsts.into_iter().zip(groups) {
        for (position, rank) in group.ranks.iter().enumerate() {
            if rank.host != host {
                continue;
            }
            if let Ok(number) = u32::try_from(first + position) {
                let scope = proto::process::Scope {
                    group: group.id.0.clone(),
                    rank: number,
                };
                ranks.push((scope, rank.device.cuda_ordinal()));
            }
        }
    }
    ranks.sort_unstable_by_key(|(scope, _)| scope.rank);
    ranks
}

/// The hosts of the deployment's worker groups, in the order of the first rank each holds, each
/// with that rank and the devices of its ranks: one engine per host serves an epoch
/// (`docs/architecture.md`, The channel), the engine host's first, holding rank 0 and the
/// schedulers.
///
/// A host's ranks may lie anywhere in the deployment's numbering: a deployment that places one
/// replica of each of two groups on each of two hosts numbers the first group's ranks of both
/// hosts before the second group's.
///
/// # Errors
///
/// Fails when the engine host does not hold rank 0, or as [`local_devices`] fails.
pub(crate) fn world_hosts(config: &proto::config::EngineConfig) -> anyhow::Result<Vec<HostRanks>> {
    let engine_host = config.parallel.engine_host.as_str();
    // Each host with the deployment rank of the first rank it holds.
    let firsts = proto::config::WorkerGroupConfig::hosts(&config.parallel.worker_groups);
    let first_host = firsts.first().map(|(host, _)| *host);
    anyhow::ensure!(
        first_host == Some(engine_host),
        "the deployment's first rank runs on {first_host:?} and its engine host is {engine_host}: \
         the engine host's engine holds rank 0 and the schedulers"
    );

    firsts
        .into_iter()
        .map(|(host, first)| {
            Ok(HostRanks {
                host: host.to_owned(),
                first: u32::try_from(first)
                    .context("a deployment of more ranks than u32 numbers")?,
                devices: local_devices(host, config)?,
            })
        })
        .collect()
}

/// The number of the deployment's ranks, every worker group's on every host: the members of the
/// host group its engines' ranks meet in, each under its deployment rank. A device that holds
/// ranks of several groups counts once for each.
///
/// # Errors
///
/// Fails for a deployment of more ranks than u32 numbers.
fn world_size(config: &proto::config::EngineConfig) -> anyhow::Result<u32> {
    let ranks: usize = config
        .parallel
        .worker_groups
        .iter()
        .map(|group| group.ranks.len())
        .sum();
    u32::try_from(ranks).context("a deployment of more ranks than u32 numbers")
}

/// The launch file's contents for the process `engine` on `host`, in a world of `world_size`
/// ranks: `args`, with the process's place and the interfaces `interfaces` states.
///
/// A value the file requires and the daemon cannot state is an error here rather than a default:
/// the engine refuses a launch file that lacks one, and a default would be a fact the daemon
/// invented about the process.
fn place_on(
    mut args: EngineArgs,
    engine: u64,
    interfaces: &Interfaces<'_>,
    host: &HostRanks,
    world_size: u32,
) -> anyhow::Result<EngineArgs> {
    let config = &args.engine_config;
    anyhow::ensure!(
        !config.model.model.is_empty(),
        "the engine configuration names no model"
    );
    let scheduler_node = host.host == config.parallel.engine_host;
    // A new epoch takes the identity of its first engine; an engine that
    // replaces a lost one goes on with its epoch.
    if args.epoch == 0 {
        args.epoch = engine;
    }
    args.world_size = world_size;
    args.deployment = interfaces.deployment.to_owned();
    args.host = host.host.clone();
    args.requests = interfaces.requests.to_owned();
    args.processes = interfaces.processes.to_owned();
    args.engine = engine;
    args.devices = host.devices.clone();
    args.group = ENGINE_GROUP.to_owned();
    args.rank = host.first;
    args.scheduler_node = scheduler_node;
    // The world is stated by the start that reserves its sockets.
    args.world = None;
    Ok(args)
}

/// The CUDA ordinals `host`'s ranks serve, in rank order and without repeats.
///
/// A deployment that states no `device_config.devices` still gives each
/// host's ranks the ordinals the shorthand numbers them from zero; one that
/// does state an order has already had it folded into the ranks by
/// [`proto::config::WorkerGroupConfig::shorthand`]. Reading the ranks is the
/// one account of both, and it is what the launch file states as the devices
/// of this node's process.
///
/// # Errors
///
/// Fails when a rank of `host` does not run on a CUDA device, or when no rank
/// of the deployment runs on `host`.
fn local_devices(host: &str, config: &proto::config::EngineConfig) -> anyhow::Result<Vec<u32>> {
    let mut devices = Vec::new();
    for group in &config.parallel.worker_groups {
        for rank in &group.ranks {
            if rank.host != host {
                continue;
            }
            let ordinal = rank.device.cuda_ordinal().with_context(|| {
                format!(
                    "host {host} runs a rank on {}: an engine serves CUDA devices",
                    rank.device
                )
            })?;
            if !devices.contains(&ordinal) {
                devices.push(ordinal);
            }
        }
    }
    anyhow::ensure!(
        !devices.is_empty(),
        "the rank layout names no device for this rank: no rank of the deployment runs on {host}"
    );
    Ok(devices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    /// A launch places the scheduler node's process on the engine host's devices, as the
    /// deployment's ranks name them, with the interfaces the leader states and none it does not.
    #[test]
    fn a_launch_places_the_process_on_the_engine_hosts_devices() {
        let mut options = Config {
            model: Some("model".to_owned()),
            hosts: vec!["host-0".to_owned()],
            tensor_parallel_size: std::num::NonZeroUsize::new(2).unwrap(),
            ..Default::default()
        };
        options.device_config.devices = vec![6, 7];
        let args = EngineArgs::new(
            crate::config::engine_config(&options).expect("the configuration resolves"),
        );
        let interfaces = Interfaces {
            deployment: "",
            requests: "",
            processes: "",
        };

        let [placed] = place_world(args, &[1], &interfaces)
            .expect("the process places")
            .try_into()
            .expect("one host, one process");
        assert_eq!(placed.devices, vec![6, 7]);
        assert_eq!(placed.host, "host-0");
        assert_eq!(placed.engine, 1);
        // A new epoch takes its first engine's number.
        assert_eq!(placed.epoch, 1);
        assert_eq!((placed.rank, placed.world_size), (0, 2));
        assert!(placed.scheduler_node);
        assert!(placed.world.is_none());
        assert!(placed.requests.is_empty() && placed.processes.is_empty());
    }

    /// A worker group whose ranks spread over two hosts has one engine per host, the engine
    /// host's first and holding rank 0, each with its own run of the group's ranks.
    #[test]
    fn a_group_over_two_hosts_is_one_process_per_host() {
        let mut options = Config {
            model: Some("model".to_owned()),
            hosts: vec!["host-0".to_owned()],
            tensor_parallel_size: std::num::NonZeroUsize::new(4).unwrap(),
            ..Default::default()
        };
        options.device_config.worker_hosts = vec!["host-1".to_owned()];
        let config = crate::config::engine_config(&options).expect("the configuration resolves");
        let hosts = world_hosts(&config).expect("the hosts of the group");
        assert_eq!(
            hosts,
            vec![
                HostRanks {
                    host: "host-0".to_owned(),
                    first: 0,
                    devices: vec![0, 1],
                },
                HostRanks {
                    host: "host-1".to_owned(),
                    first: 2,
                    devices: vec![0, 1],
                },
            ]
        );
    }

    /// A worker group `id` of `role` whose ranks are `ranks`, each a host and a GPU of it, in rank
    /// order.
    fn group(
        id: &str,
        role: proto::config::WorkerGroupRole,
        ranks: &[(&str, u32)],
    ) -> proto::config::WorkerGroupConfig {
        proto::config::WorkerGroupConfig {
            id: proto::config::WorkerGroupId(id.to_owned()),
            role,
            copies: 1,
            ranks: ranks
                .iter()
                .map(|&(host, device)| proto::config::WorkerRank {
                    host: host.to_owned(),
                    device: proto::config::DeviceKind::Cuda.rank_device(device),
                })
                .collect(),
            blocks: BTreeMap::new(),
            queue_depth: 2,
            mem_fraction_static: None,
        }
    }

    /// The launches of a deployment of the worker groups `groups`, whose hosts are `host-0`, the
    /// engine host, and `host-1`: one engine per host, numbered 1 and 2, with each launch's host,
    /// first rank, devices, world size, whether it is the scheduler node, and epoch.
    fn two_host_launches(
        groups: Vec<proto::config::WorkerGroupConfig>,
    ) -> Vec<(String, u32, Vec<u32>, u32, bool, u64)> {
        let options = Config {
            model: Some("model".to_owned()),
            hosts: vec!["host-0".to_owned()],
            ..Default::default()
        };
        let mut config =
            crate::config::engine_config(&options).expect("the configuration resolves");
        config.parallel.worker_groups = groups;
        let args = EngineArgs::new(config);
        let interfaces = Interfaces {
            deployment: "",
            requests: "",
            processes: "",
        };

        place_world(args, &[1, 2], &interfaces)
            .expect("the world places")
            .into_iter()
            .map(|launch| {
                (
                    launch.host,
                    launch.rank,
                    launch.devices,
                    launch.world_size,
                    launch.scheduler_node,
                    launch.epoch,
                )
            })
            .collect()
    }

    /// Each host of a two-host deployment runs one engine from the first deployment rank it holds,
    /// on the devices of its ranks, in a world of every rank of the deployment; the engine host's
    /// is the scheduler node, and every engine is in the epoch of the first. A host's ranks may lie
    /// on either side of another host's.
    #[test]
    fn each_host_of_a_two_host_deployment_starts_from_its_first_rank_in_a_world_of_every_rank() {
        use proto::config::WorkerGroupRole::{Experts, Model};

        // Two groups, each with a replica on each host's four devices: the first group's ranks
        // are 0-3 (`host-0`) and 4-7 (`host-1`), the second group's ranks 8-11 and 12-15.
        let spread = |id| {
            let ranks: Vec<(&str, u32)> = ["host-0", "host-1"]
                .into_iter()
                .flat_map(|host| (0..4).map(move |device| (host, device)))
                .collect();
            group(id, Model, &ranks)
        };
        assert_eq!(
            two_host_launches(vec![spread("first"), spread("second")]),
            vec![
                ("host-0".to_owned(), 0, vec![0, 1, 2, 3], 16, true, 1),
                ("host-1".to_owned(), 4, vec![0, 1, 2, 3], 16, false, 1),
            ]
        );

        // A model group on `host-0` (ranks 0 and 1) and its expert group on `host-1` (ranks 2
        // and 3).
        assert_eq!(
            two_host_launches(vec![
                group("model", Model, &[("host-0", 0), ("host-0", 1)]),
                group("experts", Experts, &[("host-1", 0), ("host-1", 1)]),
            ]),
            vec![
                ("host-0".to_owned(), 0, vec![0, 1], 4, true, 1),
                ("host-1".to_owned(), 2, vec![0, 1], 4, false, 1),
            ]
        );
    }

    /// A leader that began to lead several nodes in this image, its process socket now on its
    /// network address, serves its request socket there for the engines it starts on any node,
    /// and still takes the dial of each engine the previous image told to dial the Unix request
    /// socket it passed on.
    #[test]
    fn a_control_resumed_beside_a_network_process_socket_takes_dials_at_both_request_sockets() {
        let directory = tempfile::tempdir().unwrap();
        let passed = service::Endpoint::unix(directory.path().join("requests.sock"));
        let (descriptor, _) = Listener::bind(&passed).unwrap().hand_over();
        let control = EngineControl::resume(
            descriptor,
            &passed.to_string(),
            "127.0.0.1:9".to_owned(),
            "leader".to_owned(),
            "model".to_owned(),
        )
        .unwrap();
        let started: service::Endpoint = control.request_address().parse().unwrap();
        assert!(
            matches!(&started, service::Endpoint::Tcp { host, .. } if host == "127.0.0.1"),
            "the engines this control starts dial {started}"
        );

        let dial = |endpoint: &service::Endpoint, engine: u64| {
            let mut connection = Connection::connect(endpoint).unwrap();
            connection
                .deliver(&wire::Hello {
                    oldest: proto::ENGINE_INTERFACE.oldest(),
                    newest: proto::ENGINE_INTERFACE.newest(),
                    build: String::new(),
                    engine,
                    interface: proto::process::Interface::Requests as i32,
                })
                .unwrap();
            connection
        };
        let _adopted = dial(&passed, 5);
        let _new = dial(&started, 6);
        for engine in [6, 5] {
            let (_, _, hello) = control.accept(engine, Exits::Unreported, None).unwrap();
            assert_eq!(hello.engine, engine);
        }
    }

    /// An epoch update's target starts from a launch that states its own launch generation, the
    /// epoch and the daemon's interfaces; one that names the engine it
    /// succeeds starts parked, and one that names none serves.
    #[test]
    fn a_targets_launch_states_its_generation_and_whether_it_parks() {
        let directory = tempfile::tempdir().unwrap();
        let control = EngineControl::new(
            &directory.path().join("requests.sock"),
            service::Endpoint::unix(directory.path().join("processes.sock")).to_string(),
            "host-0".into(),
            "model".into(),
        )
        .unwrap();
        let mut options = Config {
            model: Some("model".to_owned()),
            served_model_name: Some("model".to_owned()),
            hosts: vec!["host-0".to_owned()],
            ..Default::default()
        };
        options.device_config.devices = vec![0];
        let mut args = EngineArgs::new(
            crate::config::engine_config(&options).expect("the configuration resolves"),
        );
        args.epoch = 3;

        let world = control.target_world(&args, &[9]).unwrap();
        let (launch, inherit) = &world[0];
        assert_eq!(world.len(), 1);
        assert!(inherit.is_empty(), "a world of one host reserves nothing");
        assert_eq!(launch.engine, 9);
        assert_eq!(launch.epoch, 3);
        assert_eq!(
            launch.processes,
            service::Endpoint::unix(directory.path().join("processes.sock")).to_string()
        );
        assert_eq!(launch.requests, control.request_address());
        assert_eq!(launch.world_size, 1);
        assert!(!launch.parked());

        args.predecessor = Some(wire::Predecessor { epoch: 3 });
        let parked = control.target_world(&args, &[10]).unwrap();
        assert!(parked[0].0.parked());
        assert_eq!(parked[0].0.epoch, 3);
        assert!(
            control.target_world(&args, &[11, 12]).is_err(),
            "one number for each host of the world"
        );
    }

    /// Every independent replica of an epoch is launched in the epoch's one number, whichever
    /// engine number its process gets: the replicas' storages, claims and buffer pool sessions
    /// are the epoch's, and the next epoch's number lies above all of them.
    #[test]
    fn every_replica_of_an_epoch_is_launched_in_its_number() {
        let directory = tempfile::tempdir().unwrap();
        let control = EngineControl::new(
            &directory.path().join("requests.sock"),
            service::Endpoint::unix(directory.path().join("processes.sock")).to_string(),
            "host-0".into(),
            "model".into(),
        )
        .unwrap();
        let mut options = Config {
            model: Some("model".to_owned()),
            served_model_name: Some("model".to_owned()),
            hosts: vec!["host-0".to_owned()],
            data_parallel_size: std::num::NonZeroUsize::new(2).unwrap(),
            ..Default::default()
        };
        options.device_config.devices = vec![0, 1];
        let config = crate::config::engine_config(&options).expect("the configuration resolves");

        // The deployment's first epoch is numbered as its first engine is.
        let epoch = control.next_engine();
        let launches: Vec<EngineArgs> = config
            .parallel
            .worker_groups
            .iter()
            .enumerate()
            .map(|(ordinal, group)| {
                let mut replica = config.clone();
                replica.parallel.data_parallel_size = std::num::NonZeroUsize::MIN;
                replica.parallel.worker_groups = vec![group.clone()];
                let mut args = EngineArgs::new(replica);
                args.epoch = epoch;
                args.replica = ordinal as u32;
                args
            })
            .collect();
        assert_eq!(launches.len(), 2, "two independent replicas");
        let placed: Vec<EngineArgs> = launches
            .iter()
            .zip([epoch, epoch + 1])
            .map(|(args, engine)| control.target_world(args, &[engine]).unwrap()[0].0.clone())
            .collect();
        let epochs: Vec<u64> = placed.iter().map(|launch| launch.epoch).collect();
        assert_eq!(epochs, vec![epoch, epoch]);
        let groups: Vec<Vec<&str>> = placed
            .iter()
            .map(|launch| {
                let groups = &launch.engine_config.parallel.worker_groups;
                groups.iter().map(|group| group.id.0.as_str()).collect()
            })
            .collect();
        assert_eq!(groups, vec![vec!["model-0"], vec!["model-1"]]);
    }

    /// A handoff's control connection whose accepted side is gone closed with the
    /// previous's service, and that is the previous image leaving, not an engine exit:
    /// the next image waits for the engine's own dial instead of refusing the adoption.
    #[test]
    fn a_closed_control_connection_is_not_an_engine_exit() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("processes.sock");
        let endpoint = service::Endpoint::unix(&path);
        let listener = Listener::bind(&endpoint).unwrap();
        // The previous image's client end, whose accepted side closed with its service.
        let mut control = Connection::connect(&endpoint).unwrap();
        drop(listener.try_accept().expect("the accepted connection"));
        drop(listener);

        // The close reaches this end once no process holds the accepted side's socket, and a
        // child another thread of this process is spawning holds a copy until it starts its
        // program: wait for the close, as the adopting daemon's wait does, rather than look once.
        let closed = control.recv_next::<process::Downstream>();
        assert_eq!(
            closed.map(drop).map_err(|error| error.kind()),
            Err(std::io::ErrorKind::UnexpectedEof)
        );
        assert!(
            !still_serving(&mut control).expect("a closed connection is not an engine exit"),
            "a closed control connection reports that the daemon's own client is gone"
        );
    }
}
