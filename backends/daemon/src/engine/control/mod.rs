//! Starting the deployment's engine process and connecting to it.
//!
//! The leader daemon starts each engine process as a child of a node's
//! supervision, through the process interface like any process of the
//! deployment: [`EngineControl`] connects to the daemon's process socket and
//! asks it to spawn `hlse engine` on the node, which connects back to the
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
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use proto::admin::NodeUsage;
use proto::process::{self, downstream, event, reply, request, upstream};
use proto::request::wire;
use service::{Cancel, Cancellation, Connection, Listener, Wake, Waker};

pub(crate) use super::ENGINE_GROUP;
pub use super::ProcessSocket;
use super::await_reply;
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
    /// Reads Storage Server quotas from every joined node, each with the memory of every GPU
    /// they name as the node's NVML reads it now (`NodeUsage::devices`).
    MemoryReports,
    /// Publishes committed `epochs` on every host in `hosts`.
    PublishEpochs {
        epochs: &'a [u64],
        hosts: &'a [String],
    },
    /// Expires every pending Storage Server admission or reclaim request of `epoch` across every
    /// joined node, lifting any reclaim demands held solely for that epoch (used when an epoch
    /// update is abandoned, rolled back, or fails preparation).
    ExpirePending { epoch: u64 },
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
    ExpiredPending(u64),
    ThrottledHosts(Vec<String>),
    NodeSpans(Vec<(String, Vec<service::span::Span>)>),
}

/// The control connections an exec hands over with an engine world: the scheduler engine's
/// (`head`) and each peer engine's (`peers`, in the order of the world's processes after the
/// scheduler's). Each engine process lives under the connection that asked for its launch, and the
/// node that runs it ends it when that connection closes, so the image that adopts the world keeps
/// every one of them; an engine with none is adopted as a borrowed front.
#[derive(Default)]
pub struct WorldControls {
    pub head: Option<Connection>,
    pub peers: Vec<Option<Connection>>,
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
    /// Instance-scoped engine-interface version window spoken by this control.
    window: super::VersionWindow,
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

    /// Restores the request socket checkpointed by the previous daemon image, for engines as
    /// [`EngineControl::new`] states them: the engines the previous image told to dial again find
    /// it listening.
    ///
    /// A request socket is reached as the process socket is ([`EngineControl::new`]). A Unix
    /// socket restored beside a TCP process socket is a leader's that began to lead several
    /// nodes in this image: the engines it adopts dial the restored socket, and the engines it
    /// starts, on any node, dial a request socket bound on the process socket's interface.
    ///
    /// # Errors
    ///
    /// Fails when the snapshot's descriptor or the process socket does not read, or a socket
    /// cannot be restored or bound.
    pub fn restore(
        snap: service::ListenerSnapshot,
        fds: &mut service::FdTable,
        processes: String,
        host: String,
        deployment: String,
        inheritance: &service::Inheritance,
    ) -> anyhow::Result<Self> {
        use service::Checkpointable as _;
        let endpoint = snap.endpoint.clone();
        let passed = Listener::restore(snap, fds, inheritance)
            .with_context(|| format!("restoring the request socket {endpoint}"))?;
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

    /// Captures a non-destructive [`service::ListenerSnapshot`] of the request socket into `fds`
    /// for a daemon checkpoint ([`EngineControl::restore`]).
    ///
    /// # Errors
    ///
    /// Fails when the descriptor cannot be duplicated.
    pub(crate) fn checkpoint_requests(
        &self,
        fds: &mut service::FdTable,
    ) -> std::io::Result<service::ListenerSnapshot> {
        let fd = fds.push(self.requests.duplicate()?);
        Ok(service::ListenerSnapshot {
            fd,
            endpoint: self.requests.endpoint().clone(),
        })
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
            window: super::VersionWindow::new(),
        })
    }

    /// Binds this control and its process socket handle to the owning daemon's [`VersionWindow`].
    #[must_use]
    pub(crate) fn with_window(mut self, window: super::VersionWindow) -> Self {
        self.processes = self.processes.with_window(window.clone());
        self.window = window;
        self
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
        let mut abis = Vec::with_capacity(launches.len());
        for (launch, control) in launches.iter().zip(controls.iter_mut()) {
            let (reader, writer, version, abi_identity) = self.welcome(launch.engine, control)?;
            links.push((reader, writer));
            versions.push(version);
            abis.push(abi_identity);
        }
        let started = await_started(&mut links, &mut controls, &launches, parked)?;

        let mut clients = Vec::with_capacity(launches.len());
        let hosts: Vec<&str> = launches.iter().map(|launch| launch.host.as_str()).collect();
        let sinks = world_stats_sinks(stats, &hosts);
        for ((((((reader, writer), control), version), abi_identity), sink), (launch, ready)) in
            links
                .into_iter()
                .zip(controls)
                .zip(versions)
                .zip(abis)
                .zip(sinks)
                .zip(launches.iter().zip(started))
        {
            let process = EngineProcess {
                engine: launch.engine,
                processes: self.processes.clone(),
                control: Some(control),
            };
            clients.push(
                EngineClient::with_initial(reader, writer, epoch, ready, sink, process)?
                    .on_host(&launch.host)
                    .speaking(version)
                    .with_abi_identity(&abi_identity),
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
        let interfaces = LaunchEndpoints {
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
    ) -> anyhow::Result<(Connection, Connection, u32, String)> {
        let (reader, mut writer, hello) = self.accept(engine, Exits::Owned(control), None)?;
        let version = welcome(&mut writer, &hello, engine, self.window.current())?;
        tracing::info!(engine, build = %hello.build, version, "the engine process connected; awaiting its start");
        Ok((reader, writer, version, hello.abi_identity))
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

    /// The launch number [`Self::launch_number`] hands out next, which an exec or a leader
    /// handover hands to the daemon that replaces this one ([`Self::continue_numbers`]) and which
    /// numbers a deployment's first epoch.
    pub fn next_engine(&self) -> u64 {
        self.next_engine.load(Ordering::Relaxed)
    }

    /// Continues the deployment's launch numbers from `next_engine`, the number the daemon this
    /// one replaced (the image before an exec, or the leader before a handover) would have
    /// handed out next: every later [`Self::launch_number`] lies above every number that daemon
    /// gave out. Those numbers outlive it whether or not an engine of theirs still runs: the
    /// Storage Server, which an exec does not restart, keeps the sessions and the regions they
    /// named (`slots {engine} {group}`), and the updater keeps the launches whose ends prove a
    /// closed epoch's storage free. A number handed out again would state another layout for
    /// a region a closed session left, which the buffer pool refuses, or prove the wrong
    /// launch ended. A lower `next_engine` changes nothing.
    pub fn continue_numbers(&self, next_engine: u64) {
        self.next_engine.fetch_max(next_engine, Ordering::Relaxed);
    }

    /// Joins an epoch update's target world, which executes `epoch`: every engine of `processes`
    /// (by host and launch generation, the scheduler node's first) the update started dials this
    /// daemon's request socket, is welcomed, and states that it parked. The update commands them
    /// on their process links, so these connections carry only requests once they serve; the
    /// scheduler node's client holds its peers'. `stats` receives its schedulers' statistics.
    ///
    /// Dialing, welcoming, and awaiting startup run inside a single event-driven poll loop so:
    /// - every engine is welcomed as soon as it dials (letting peers register with the scheduler
    ///   node in any dial order without deadlocking);
    /// - a failure or link close on any already-welcomed host ends the join immediately without
    ///   waiting for remaining hosts to dial;
    /// - `abandoned` and [`Self::close`] cancel the join immediately at every stage (pre-dial and
    ///   post-dial), releasing the blocking thread without leaks;
    /// - each engine must either dial within `progress_bound` or emit periodic
    ///   `EngineState::Starting` progress frames at least once per `progress_bound` (resetting its
    ///   deadline on every progress report so healthy long startups never falsely time out while
    ///   silent or hung engines fail predictably).
    ///
    /// # Errors
    ///
    /// Fails when `abandoned` is cancelled or the request socket closes ([`Self::close`]) before
    /// every engine joins, when an engine speaks no version of the engine interface this daemon
    /// speaks, fails to start, exits before it states that it parked, or stays silent without
    /// connecting or reporting startup progress past `progress_bound`.
    pub fn join_target(
        &self,
        processes: &[(String, u64)],
        epoch: u64,
        stats: StatsSink,
        abandoned: &Cancellation,
        progress_bound: Duration,
    ) -> anyhow::Result<EngineClient> {
        anyhow::ensure!(!processes.is_empty(), "a target of no engine");

        let mut woken = Waker::new().context("creating the target join's wake")?;
        // Register every engine before taking from the request socket so dials filed by another
        // concurrent join wake this loop instead of sleeping on a socket the dial already left.
        let mut awaiting: Vec<Option<Awaiting<'_>>> = processes
            .iter()
            .map(|(_, engine)| Some(Awaiting::register(&self.incoming, *engine, woken.wake())))
            .collect();

        let started_at = Instant::now();
        let mut slots: Vec<TargetSlot> = (0..processes.len())
            .map(|_| TargetSlot::Dialing { since: started_at })
            .collect();

        loop {
            anyhow::ensure!(
                !self.closed.is_cancelled(),
                "this daemon's request socket closed before every target engine joined: the \
                 daemon serves its deployment no more"
            );
            anyhow::ensure!(
                !abandoned.is_cancelled(),
                "the wait for the update's target engines was abandoned: what awaited them ended"
            );

            // Accept any newly dialled target engine and welcome it at once so multi-host peers
            // can proceed into `meet()` regardless of dial order.
            for (index, (_, engine)) in processes.iter().enumerate() {
                if !matches!(slots[index], TargetSlot::Dialing { .. }) {
                    continue;
                }
                if let Some((reader, mut writer, hello)) = self.take(*engine)? {
                    let version = welcome(&mut writer, &hello, *engine, self.window.current())?;
                    awaiting[index] = None;
                    slots[index] = TargetSlot::Starting {
                        reader,
                        writer,
                        hello,
                        version,
                        last_progress: Instant::now(),
                        stage: String::new(),
                    };
                }
            }

            // Drain every already-welcomed target's state stream so an early failure or link close
            // on one host fails the whole world immediately, even while another host still dials.
            for (index, (host, engine)) in processes.iter().enumerate() {
                let mut completed = None;
                if let TargetSlot::Starting {
                    reader,
                    last_progress,
                    stage,
                    ..
                } = &mut slots[index]
                {
                    while let Some((message, descriptors)) = reader
                        .try_recv_with::<wire::FromEngine>()
                        .with_context(|| format!("engine {engine} on {host} as it started"))?
                    {
                        let Some(wire::from_engine::Kind::State(state)) = message.kind else {
                            continue;
                        };
                        if state.state == wire::EngineState::Starting as i32 {
                            *last_progress = Instant::now();
                            if !state.stage.is_empty() && state.stage != *stage {
                                tracing::info!(
                                    engine,
                                    host,
                                    stage = %state.stage,
                                    "update target startup progress"
                                );
                                *stage = state.stage;
                            }
                            continue;
                        }
                        let live_pages = super::client::open_live_pages(&state, &descriptors);
                        if let Some((info, ended)) = start_state(state)
                            .with_context(|| format!("engine {engine} on {host}"))?
                        {
                            completed = Some(super::client::ReadyEngine {
                                info,
                                state: ended,
                                live_pages,
                            });
                            break;
                        }
                    }
                }
                if let Some(ready) = completed {
                    let previous = std::mem::replace(
                        &mut slots[index],
                        TargetSlot::Dialing { since: started_at },
                    );
                    if let TargetSlot::Starting {
                        reader,
                        writer,
                        hello,
                        version,
                        ..
                    } = previous
                    {
                        slots[index] = TargetSlot::Ready {
                            reader,
                            writer,
                            hello,
                            version,
                            ready,
                        };
                    }
                }
            }

            if slots
                .iter()
                .all(|slot| matches!(slot, TargetSlot::Ready { .. }))
            {
                break;
            }

            anyhow::ensure!(
                !self.closed.is_cancelled(),
                "this daemon's request socket closed before every target engine joined: the \
                 daemon serves its deployment no more"
            );
            anyhow::ensure!(
                !abandoned.is_cancelled(),
                "the wait for the update's target engines was abandoned: what awaited them ended"
            );

            let now = Instant::now();
            let mut earliest_deadline: Option<Instant> = None;
            let mut any_dialing = false;
            let mut descriptors = vec![self.closed.poll_fd(), abandoned.poll_fd()];

            for (index, slot) in slots.iter().enumerate() {
                let (host, engine) = &processes[index];
                match slot {
                    TargetSlot::Dialing { since } => {
                        any_dialing = true;
                        let due = *since + progress_bound;
                        anyhow::ensure!(
                            now < due,
                            "engine {engine} on {host} did not connect to the daemon's request \
                             socket within {progress_bound:?}"
                        );
                        earliest_deadline =
                            Some(earliest_deadline.map_or(due, |prev| prev.min(due)));
                    }
                    TargetSlot::Starting {
                        reader,
                        last_progress,
                        stage,
                        ..
                    } => {
                        let due = *last_progress + progress_bound;
                        if now >= due {
                            if stage.is_empty() {
                                anyhow::bail!(
                                    "engine {engine} on {host} reported no startup progress for \
                                     {progress_bound:?}"
                                );
                            }
                            anyhow::bail!(
                                "engine {engine} on {host} reported no startup progress for \
                                 {progress_bound:?} (last stage: {stage})"
                            );
                        }
                        earliest_deadline =
                            Some(earliest_deadline.map_or(due, |prev| prev.min(due)));
                        descriptors.extend(reader.poll_fds());
                    }
                    TargetSlot::Ready { .. } => {}
                }
            }

            if any_dialing {
                descriptors.push(readable(self.requests.as_raw_fd()));
                descriptors.push(woken.poll_fd());
                descriptors.extend(
                    self.attaching
                        .as_ref()
                        .map(|attaching| readable(attaching.as_raw_fd())),
                );
            }

            let timeout = earliest_deadline.map(|due| due.saturating_duration_since(now));
            service::wait_ready(&mut descriptors, timeout)?;
            woken.drain();
        }
        drop(awaiting);

        let mut clients = Vec::with_capacity(processes.len());
        let hosts: Vec<&str> = processes.iter().map(|(host, _)| host.as_str()).collect();
        let sinks = world_stats_sinks(stats, &hosts);
        for ((slot, sink), (host, engine)) in slots.into_iter().zip(sinks).zip(processes) {
            let TargetSlot::Ready {
                reader,
                writer,
                hello,
                version,
                ready,
            } = slot
            else {
                unreachable!("join_target exited its wait loop with a non-ready slot");
            };
            tracing::info!(
                engine,
                host,
                build = %hello.build,
                version,
                "the update's target joined this daemon"
            );
            // The update supervises the process on a connection of its own; this daemon's
            // supervision stops it all the same, by its launch number.
            let process = EngineProcess {
                engine: *engine,
                processes: self.processes.clone(),
                control: None,
            };
            clients.push(
                EngineClient::with_initial(reader, writer, epoch, ready, sink, process)?
                    .speaking(version)
                    .on_host(host)
                    .with_abi_identity(&hello.abi_identity),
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
    /// `stats` receives its schedulers' statistics. The caller continued the
    /// launch numbers of the daemon it replaced first ([`Self::continue_numbers`]).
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
        epoch: u64,
        control: Option<Connection>,
        stats: StatsSink,
        abandoned: Option<&Cancellation>,
    ) -> anyhow::Result<EngineClient> {
        let sink = world_stats_sinks(stats, &[self.host.as_str()])
            .into_iter()
            .next()
            .context("single-host stats sink fan-out was empty")?;
        self.adopt_one(engine, epoch, control, sink, abandoned)
    }

    fn adopt_one(
        &self,
        engine: u64,
        epoch: u64,
        mut control: Option<Connection>,
        stats: StatsSink,
        abandoned: Option<&Cancellation>,
    ) -> anyhow::Result<EngineClient> {
        let exits = control.as_mut().map_or(Exits::Unreported, Exits::Passed);
        let (mut reader, mut writer, hello) = self.accept(engine, exits, abandoned)?;
        let version = welcome(&mut writer, &hello, engine, self.window.current())?;
        loop {
            // An attaching engine states its state right after the welcome, carrying any local
            // scheduler `AtomicPage` descriptors beside the frame.
            let (message, descriptors) = reader.recv_next_with::<wire::FromEngine>()?;
            if let Some(wire::from_engine::Kind::State(state)) = message.kind {
                anyhow::ensure!(
                    state.state == wire::EngineState::Serving as i32,
                    "engine {engine} attached while it does not serve: {}",
                    state.error
                );
                let live_pages = super::client::open_live_pages(&state, &descriptors);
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
                return EngineClient::with_initial(
                    reader,
                    writer,
                    epoch,
                    super::client::ReadyEngine {
                        info: info.try_into()?,
                        state: EngineState::Serving,
                        live_pages,
                    },
                    stats,
                    process,
                )
                .map(|client| {
                    client
                        .on_host(&self.host)
                        .speaking(version)
                        .built(&hello.build)
                        .with_abi_identity(&hello.abi_identity)
                });
            }
        }
    }

    /// Adopts an already-running engine world across a daemon exec or planned leader handover:
    /// accepts the scheduler engine (`processes[0]`) and every peer engine (`processes[1..]`),
    /// each under the control connection `controls` hands over for it, tagging each with its
    /// recorded host identity and forwarding process-level GPU, weight, and conformance reports
    /// from every node.
    pub fn adopt_world(
        &self,
        processes: &[(String, u64)],
        epoch: u64,
        controls: WorldControls,
        stats: StatsSink,
        abandoned: Option<&Cancellation>,
    ) -> anyhow::Result<EngineClient> {
        let ((head_host, head_engine), rest) = processes
            .split_first()
            .context("an adopted engine world names no process")?;
        let hosts: Vec<&str> = processes.iter().map(|(host, _)| host.as_str()).collect();
        let mut sinks = world_stats_sinks(stats, &hosts).into_iter();
        let head_sink = sinks
            .next()
            .context("adopted engine world stats sink fan-out was empty")?;
        let WorldControls {
            head,
            peers: peer_controls,
        } = controls;
        let scheduler = self
            .adopt_one(*head_engine, epoch, head, head_sink, abandoned)?
            .on_host(head_host);
        if rest.is_empty() {
            return Ok(scheduler);
        }
        // A peer the handoff names no connection for is adopted as a borrowed front.
        let mut peer_controls = peer_controls.into_iter();
        let mut peers = Vec::with_capacity(rest.len());
        for ((peer_host, peer_engine), sink) in rest.iter().zip(sinks) {
            let control = peer_controls.next().flatten();
            let peer = self
                .adopt_one(*peer_engine, epoch, control, sink, abandoned)?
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
            NodeOp::StorageReports => self.storage_reports(false).map(NodeReply::StorageReports),
            NodeOp::MemoryReports => self.storage_reports(true).map(NodeReply::StorageReports),
            NodeOp::PublishEpochs { epochs, hosts } => {
                self.publish_epochs(epochs, hosts)?;
                Ok(NodeReply::Empty)
            }
            NodeOp::ExpirePending { epoch } => {
                self.expire_pending(epoch).map(NodeReply::ExpiredPending)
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

    /// The quotas every node's Storage Server keeps for the deployment, one report per node, with
    /// the memory of every GPU they name when `devices` asks for it. Each node's daemon reads them
    /// over its claim, so no engine is asked.
    fn storage_reports(&self, devices: bool) -> anyhow::Result<Vec<NodeUsage>> {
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
                        devices,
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
                devices: report
                    .devices
                    .iter()
                    .filter_map(|device| {
                        Some(proto::admin::GpuMemory {
                            gpu: device.gpu.as_slice().try_into().ok()?,
                            total: device.total,
                            free: device.free,
                        })
                    })
                    .collect(),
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

    /// Expires pending Storage Server requests of `epoch` on every joined node
    /// ([`NodeOp::ExpirePending`]), returning the total count expired across nodes.
    ///
    /// # Errors
    ///
    /// Fails when a node's daemon cannot be reached or refuses.
    fn expire_pending(&self, epoch: u64) -> anyhow::Result<u64> {
        let (mut connection, nodes) = self.processes.connect()?;
        let mut total = 0_u64;
        for (index, node) in nodes.iter().enumerate() {
            connection.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id: index as u64 + 1,
                    kind: Some(request::Kind::ExpirePending(process::ExpirePending {
                        host: node.host.clone(),
                        deployment: self.processes.deployment.clone(),
                        epoch,
                    })),
                })),
            })?;
            let message: process::Downstream = connection
                .recv_next()
                .context("the daemon closed the connection before it reported pending expiry")?;
            let Some(downstream::Kind::Reply(reply)) = message.kind else {
                anyhow::bail!("the daemon did not reply to ExpirePending");
            };
            anyhow::ensure!(
                reply.error.is_empty(),
                "expiring pending requests for epoch {epoch} at {}: {}",
                node.host,
                reply.error
            );
            if let Some(reply::Kind::PendingExpired(expired)) = reply.kind {
                total = total.saturating_add(expired.expired);
            }
        }
        Ok(total)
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

    /// The launch of each host of the world of `args` as a description of the target reads it
    /// ([`Self::describe`]): each host's place and devices, as [`place_world`] states them, with
    /// no engine number and no world, since nothing starts and nothing meets.
    ///
    /// # Errors
    ///
    /// As [`place_world`].
    pub(crate) fn host_launches(&self, args: &EngineArgs) -> anyhow::Result<Vec<EngineArgs>> {
        let processes = self.processes.endpoint.to_string();
        let interfaces = LaunchEndpoints {
            deployment: &self.processes.deployment,
            requests: &self.request_address,
            processes: &processes,
        };
        let hosts = world_hosts(&args.engine_config)?.len();
        place_world(args.clone(), &vec![0; hosts], &interfaces)
    }

    /// A connection to the daemon's process socket over which `launch`'s host holds the source
    /// of the deployment's module, and `launch` with the module keys the deployment's revision
    /// records: what a process of the launch on that host needs before it opens the
    /// deployment's model.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, a remote host is named without the deployment's
    /// network control address, the copy is refused, or the revision cannot be read.
    fn copied(&self, launch: &EngineArgs) -> anyhow::Result<(Connection, EngineArgs)> {
        let host = launch.host.as_str();
        // A host of the deployment that has not joined yet is waited for by the leader's service,
        // which holds the copy and what follows it until it joins or refuses them naming it.
        let (mut control, _) = self.processes.connect()?;
        anyhow::ensure!(
            host == self.host || matches!(self.processes.endpoint, service::Endpoint::Tcp { .. }),
            "a remote engine needs the deployment's network control address"
        );

        // The process builds the deployment's module from its node's copy of the source, and
        // compiles the kernel sources its node keeps by their digests.
        copy_source(
            &mut control,
            host,
            (
                launch.engine_config.package.as_deref(),
                &launch.engine_config.builtins,
            ),
        )?;

        // The process finds the modules the deployment's revision records by their keys: a
        // relaunch, a standby, a restarted node and a description compile none of them.
        let mut launch = launch.clone();
        launch.module_keys =
            crate::package::revision::recorded_module_keys(&self.processes.deployment)?;
        Ok((control, launch))
    }

    /// Has the node of `host` hold the source of `packages`' module and every kernel source of
    /// `packages` (the deployment's package, if any, and the built-in packages) by its digest,
    /// where every process of that host reads them (`crate::package::copy`): what a serving
    /// engine's process on `host` needs before it is asked a question about another package's
    /// modules, as [`Self::copied`] is what a process of a launch needs before it starts.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, no reply comes, or the copy is refused; the
    /// error names the host.
    pub(crate) fn hold_source(
        &self,
        host: &str,
        packages: (Option<&proto::config::Package>, &proto::config::Package),
    ) -> anyhow::Result<()> {
        let (mut control, _) = self.processes.connect()?;
        copy_source(&mut control, host, packages)
    }

    /// Replicates precompiled sealed `.wasm` + `.slice` artifacts for `digests` from the leader's
    /// package cache to `host` over the daemon supervision link (off the engine token-event link),
    /// so sibling replicas on `host` load them directly from cache instead of recompiling.
    ///
    /// # Errors
    ///
    /// Fails when the supervision socket cannot be reached or the peer refuses the copy.
    pub(crate) fn copy_modules(&self, host: &str, digests: &[String]) -> anyhow::Result<()> {
        if host == self.host || !matches!(self.processes.endpoint, service::Endpoint::Tcp { .. }) {
            return Ok(());
        }
        let req = crate::package::copy::modules_request(host, digests);
        if req.modules.is_empty() {
            return Ok(());
        }
        let (mut control, _) = self.processes.connect()?;
        control.deliver(&process::Upstream {
            kind: Some(upstream::Kind::Request(process::Request {
                id: 1,
                kind: Some(request::Kind::CopySource(req)),
            })),
        })?;
        let reply =
            await_reply(&mut control, 1).context("awaiting replication of compiled modules")?;
        anyhow::ensure!(
            reply.error.is_empty(),
            "replicating compiled modules to {host}: {}",
            reply.error
        );
        Ok(())
    }

    /// What placing each rank `launch` places on its host on each GPU the launch gives them
    /// costs, as that host's node describes the target from its model opened on the meta device
    /// and the weights the host retains (`process::Describe`). Nothing starts.
    ///
    /// # Errors
    ///
    /// Fails when the daemon cannot be reached, the source cannot be copied, the node refuses or
    /// fails the description, or its result cannot be read; the error names the host.
    pub(crate) fn describe(
        &self,
        launch: &EngineArgs,
    ) -> anyhow::Result<proto::config::Description> {
        let host = launch.host.clone();
        let described = || -> anyhow::Result<proto::config::Description> {
            let (mut control, launch) = self.copied(launch)?;
            control.deliver(&process::Upstream {
                kind: Some(upstream::Kind::Request(process::Request {
                    id: 1,
                    kind: Some(request::Kind::Describe(process::Describe {
                        host: launch.host.clone(),
                        launch: serde_json::to_vec(&launch).context("encoding the launch")?,
                    })),
                })),
            })?;
            let reply = await_reply(&mut control, 1).context("awaiting the description")?;
            anyhow::ensure!(reply.error.is_empty(), "{}", reply.error);
            let Some(reply::Kind::Described(described)) = reply.kind else {
                anyhow::bail!("the node replied without a description");
            };
            serde_json::from_slice(&described.description).context("reading the description")
        };
        described().with_context(|| format!("describing the target on {host}"))
    }

    /// Has the daemon of `launch`'s host start the engine `launch` describes, inheriting the
    /// sockets of `inherit`; returns the control connection the process lives under.
    fn spawn(&self, launch: &EngineArgs, inherit: Vec<u64>) -> anyhow::Result<Connection> {
        let engine = launch.engine;
        let host = launch.host.as_str();
        let (mut control, launch) = self.copied(launch)?;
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
/// hold (`window`), which the welcome states; an engine whose window shares none with `window`,
/// or one that states another number, is refused in the welcome with the typed refusal. Returns
/// the version agreed on.
///
/// # Errors
///
/// When the welcome cannot be written, or the engine is refused (the refusal, as the error).
pub(crate) fn welcome(
    writer: &mut Connection,
    hello: &wire::Hello,
    engine: u64,
    window: service::Versions,
) -> anyhow::Result<u32> {
    let agreed = proto::agree(hello.oldest, hello.newest, window)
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

/// Lifecycle state of one engine process inside [`EngineControl::join_target`].
enum TargetSlot {
    /// Waiting for the engine process to connect to the daemon's request socket and send `Hello`.
    Dialing { since: Instant },
    /// Welcomed on the request socket; waiting for `Parked` or `Serving` while observing
    /// `Starting` progress frames against `progress_bound`.
    Starting {
        reader: Connection,
        writer: Connection,
        hello: wire::Hello,
        version: u32,
        last_progress: Instant,
        stage: String,
    },
    /// Reported `Parked` or `Serving` with its initial [`super::client::ReadyEngine`] metadata.
    Ready {
        reader: Connection,
        writer: Connection,
        hello: wire::Hello,
        version: u32,
        ready: super::client::ReadyEngine,
    },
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
) -> anyhow::Result<Vec<super::client::ReadyEngine>> {
    let mut started: Vec<Option<super::client::ReadyEngine>> =
        (0..links.len()).map(|_| None).collect();
    loop {
        for (index, (reader, _)) in links.iter_mut().enumerate() {
            if started[index].is_some() {
                continue;
            }
            let engine = launches[index].engine;
            let host = &launches[index].host;
            while let Some((message, descriptors)) = reader.try_recv_with::<wire::FromEngine>()? {
                let Some(wire::from_engine::Kind::State(state)) = message.kind else {
                    continue;
                };
                match wire::EngineState::try_from(state.state) {
                    Ok(reported @ (wire::EngineState::Serving | wire::EngineState::Parked))
                        if (reported == wire::EngineState::Parked) == parked =>
                    {
                        let live_pages = super::client::open_live_pages(&state, &descriptors);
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
                        started[index] = Some(super::client::ReadyEngine {
                            info: info.try_into()?,
                            state,
                            live_pages,
                        });
                        break;
                    }
                    Ok(wire::EngineState::Failed) => {
                        // The failed engine closes its workers and exits;
                        // their storage is free once it has.
                        await_exit(reader, &mut controls[index]);
                        anyhow::bail!("the engine on {host} failed to start: {}", state.error);
                    }
                    Ok(wire::EngineState::Starting) if !state.stage.is_empty() => {
                        tracing::debug!(engine, host, stage = %state.stage, "engine startup progress");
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
pub(crate) struct LaunchEndpoints<'a> {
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
    interfaces: &LaunchEndpoints<'_>,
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
/// its ranks; then the scope the engine's sanitizer publishes its
/// baseline under on the host ([`proto::SANITIZER_BASELINE_GROUP`], numbered by
/// the host's first rank). A rank's workers retain their tensors under its
/// scope, and a claim of the epoch states the scopes it places on the node:
/// one that leaves a scope out ends the epoch's retention of it.
pub(crate) fn host_scopes(
    config: &proto::config::EngineConfig,
    host: &str,
) -> Vec<proto::process::Scope> {
    let mut scopes: Vec<proto::process::Scope> = host_ranks(config, host)
        .into_iter()
        .map(|(scope, _)| scope)
        .collect();
    if let Some(first) = scopes.first().map(|scope| scope.rank) {
        scopes.push(proto::process::Scope {
            group: proto::SANITIZER_BASELINE_GROUP.to_owned(),
            rank: first,
        });
    }
    scopes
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

/// The id of the copy of a source on a connection to the daemon's process socket. The request
/// that follows the copy on the same connection (a spawn or a description) is id 1.
const COPY_REQUEST: u64 = 2;

/// Has the node of `host` hold the copy of the source of `package`'s module and every kernel
/// source of `package` and `builtins` by its digest (`crate::package::copy::request`), asked over
/// `control`, a connection to the daemon's process socket, and waits for the node's reply. The
/// leader's service fills the request with the bytes the leader keeps and carries it to `host`.
///
/// # Errors
///
/// Fails when the request cannot be sent, no reply comes, or the node refuses the copy.
fn copy_source(
    control: &mut Connection,
    host: &str,
    (package, builtins): (Option<&proto::config::Package>, &proto::config::Package),
) -> anyhow::Result<()> {
    control.deliver(&process::Upstream {
        kind: Some(upstream::Kind::Request(process::Request {
            id: COPY_REQUEST,
            kind: Some(request::Kind::CopySource(crate::package::copy::request(
                host, package, builtins,
            ))),
        })),
    })?;
    let reply =
        await_reply(control, COPY_REQUEST).context("awaiting the copy of the module's source")?;
    anyhow::ensure!(
        reply.error.is_empty(),
        "copying the source of the deployment's module to {host}: {}",
        reply.error
    );
    Ok(())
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
    interfaces: &LaunchEndpoints<'_>,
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

/// Fans out one deployment [`StatsSink`] across every engine node in a world (`hosts[0..N]`),
/// stamping each node's `host` onto its process-level [`Stats::Memory`], [`Stats::Weights`], and
/// [`Stats::Conformance`] reports and forwarding [`Stats::Ended`] exactly once after the final
/// node's link closes (or its sink drops on partial world startup failure).
pub(crate) fn world_stats_sinks(stats: StatsSink, hosts: &[&str]) -> Vec<StatsSink> {
    struct SharedStats {
        sink: StatsSink,
        remaining: AtomicUsize,
        last_epoch: AtomicU64,
    }

    impl SharedStats {
        fn finish_one(&self, epoch: u64) {
            if epoch != 0 {
                self.last_epoch.store(epoch, Ordering::Release);
            }
            if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let final_epoch = if epoch != 0 {
                    epoch
                } else {
                    self.last_epoch.load(Ordering::Acquire)
                };
                (self.sink)(super::protocol::Stats::Ended { epoch: final_epoch });
            }
        }
    }

    struct NodeSinkGuard {
        shared: Arc<SharedStats>,
        finished: AtomicBool,
    }

    impl NodeSinkGuard {
        fn finish(&self, epoch: u64) {
            if !self.finished.swap(true, Ordering::AcqRel) {
                self.shared.finish_one(epoch);
            }
        }
    }

    impl Drop for NodeSinkGuard {
        fn drop(&mut self) {
            self.finish(0);
        }
    }

    if hosts.is_empty() {
        return Vec::new();
    }
    let shared = Arc::new(SharedStats {
        sink: stats,
        remaining: AtomicUsize::new(hosts.len()),
        last_epoch: AtomicU64::new(0),
    });
    hosts
        .iter()
        .map(|&host| {
            let host = host.to_owned();
            let guard = NodeSinkGuard {
                shared: Arc::clone(&shared),
                finished: AtomicBool::new(false),
            };
            let sink: StatsSink = Box::new(move |report| {
                use super::protocol::Stats;
                match report {
                    Stats::Memory {
                        epoch,
                        host: reported_host,
                        devices,
                    } => {
                        let host = if reported_host.is_empty() {
                            host.clone()
                        } else {
                            reported_host
                        };
                        (guard.shared.sink)(Stats::Memory {
                            epoch,
                            host,
                            devices,
                        });
                    }
                    Stats::Weights {
                        epoch,
                        host: reported_host,
                        ranks,
                    } => {
                        let host = if reported_host.is_empty() {
                            host.clone()
                        } else {
                            reported_host
                        };
                        (guard.shared.sink)(Stats::Weights { epoch, host, ranks });
                    }
                    Stats::Conformance {
                        epoch,
                        host: reported_host,
                        checked,
                    } => {
                        let host = if reported_host.is_empty() {
                            host.clone()
                        } else {
                            reported_host
                        };
                        (guard.shared.sink)(Stats::Conformance {
                            epoch,
                            host,
                            checked,
                        });
                    }
                    Stats::Ended { epoch } => guard.finish(epoch),
                    other => (guard.shared.sink)(other),
                }
            });
            sink
        })
        .collect()
}

#[cfg(test)]
mod tests;
