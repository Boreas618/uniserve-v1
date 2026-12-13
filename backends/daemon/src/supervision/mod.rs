//! Supervision: what every node's daemon does for the processes of its
//! node.
//!
//! The daemons are peers. A daemon supervises the processes of its node
//! (`supervisor`): it starts them as its children, reaps them and reports
//! their exits. It keeps the deployment's Storage Server on the node serving
//! with the deployment's settings, and holds the node's claim at
//! the Storage Server (`claims`), so a claim outlives every engine.
//!
//! The daemons talk the process interface (`proto::process`). Each member
//! daemon joins the leader at the leader's address; the leader then accepts
//! engines on its process socket, replies to their requests for its own node
//! and forwards the others to the member that owns the node (`service`).
//!
//! An exec hands a running daemon's service to the next image
//! ([`Daemon::hand_over`], [`Daemon::resume`]): the next image goes on with
//! its sockets, connections, processes and claims.

mod claims;
pub(crate) mod describe;
pub(crate) mod gpus;
pub mod lease;

pub(crate) mod processes;
mod service;

mod supervisor;
pub use supervisor::{ExitKind, Reaped};
pub(crate) use supervisor::{PreviousImage, STOP_BOUND};

pub(crate) use service::{
    IncomingSwitchover, LeaseRenewer, Local, MemberExecReport, MemberState, Negotiated,
    ServiceSnapshot, SwitchoverDecision, SwitchoverTarget,
};

/// How a member daemon's service ended: stopped cleanly, received a planned leader switchover,
/// or received a coordinated member-daemon exec / commit / rollback command.
pub(crate) enum MemberEnded {
    Stopped,
    Switchover(Box<IncomingSwitchover>),
    Exec {
        request: proto::process::MemberExec,
        state: Box<MemberState>,
    },
    ExecCommit(Box<MemberState>),
    ExecRollback {
        id: u64,
        state: Box<MemberState>,
    },
}

/// The process link of an engine that greeted the leader: its engine number, the build its hello
/// states and the version of the engine interface it agreed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EngineHello {
    pub(crate) engine: u64,
    pub(crate) build: String,
    pub(crate) version: u32,
}

/// The start of an engine process by the leader's service for another asker than the updater:
/// the daemon's engine control, which starts a deployment's first epoch, relaunches a lost engine
/// and starts a standby. The updater records it as it records the launches it starts itself, so
/// every engine of the deployment is a row of the process table and its states are `process`
/// events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Start {
    /// The node it runs on.
    pub(crate) host: String,
    /// The worker group and rank it is one process of.
    pub(crate) group: String,
    pub(crate) rank: u32,
    /// Its launch generation.
    pub(crate) generation: u64,
    /// Its process id on its node.
    pub(crate) pid: u32,
    /// The epoch its launch states: the epoch the engine claims and serves, which its row of the
    /// process table states from its start on, so a retention of the epoch names it once it
    /// ended. `None` for a launch that states none the service could read.
    pub(crate) epoch: Option<u64>,
}

/// The leader's request socket, which its engine processes connect back
/// to: this process's own, in the daemon's instance directory `instance`. An exec's
/// next serves in the previous image's instance beside it, so each daemon process names
/// its own.
pub fn request_socket(instance: &std::path::Path) -> PathBuf {
    instance.join(format!("requests.{}.sock", std::process::id()))
}

/// The settings of the Storage Server of every host the deployment serves on: its
/// `storage_config`, with the Mooncake connector `kv_cache_config.mooncake` states. A
/// deployment of several nodes has its servers accept other hosts on every interface, on a
/// port each picks, unless `storage_config.tcp` states an endpoint: the other nodes'
/// Transfer Servers read their storage. Each server keeps a staging for each of the other
/// hosts (`peer_hosts`), whose room every GPU's quota states.
pub fn storage_settings(config: &crate::config::Config) -> storage::Settings {
    let mut server = config.service.storage.clone();
    server.peer_hosts =
        u32::try_from(config.placement.hosts.len().saturating_sub(1)).unwrap_or(u32::MAX);
    if server.tcp.is_none() && config.placement.hosts.len() > 1 {
        server.tcp = Some(::service::Endpoint::Tcp {
            host: std::net::Ipv4Addr::UNSPECIFIED.to_string(),
            port: 0,
        });
    }
    storage::Settings {
        server,
        connector: config.engine.kv_cache.mooncake.clone(),
    }
}

/// The options of this node's daemon of the deployment `deployment`, whose runtime directory
/// is `runtime`. The leader's process socket lies in the daemon's instance directory
/// `instance`; the deployment's Storage Server on the node serves with the deployment's
/// [`storage_settings`].
pub fn daemon_options(
    config: &crate::config::Config,
    identity: &crate::config::Identity,
    instance: &std::path::Path,
    runtime: ::service::RuntimeDirectory,
    deployment: &str,
) -> DaemonOptions {
    DaemonOptions {
        deployment: deployment.to_owned(),
        runtime,
        gpus: gpus::node(),
        devices: gpus::Devices::of_environment(),
        nnodes: identity.nodes,
        node_rank: identity.rank,
        host: identity.host.clone(),
        address: identity.address,
        dist_init_addr: identity.join.clone(),
        socket: instance.join("process.sock"),
        join_timeout: JOIN_TIMEOUT,
        join_wait: JOIN_WAIT,
        node_lease: config.service.admin.node_lease,
        storage: storage_settings(config),
        image: PathBuf::from(RUNNING_IMAGE),
    }
}

/// The kernel's name of the executable image this process runs. The engines and the servers a
/// daemon starts for its deployment (the Storage Server) are commands of the
/// running build, so the daemon starts them from its own image: the path names that image even
/// after the file it was loaded from is replaced or removed.
pub(crate) const RUNNING_IMAGE: &str = "/proc/self/exe";

pub(crate) use crate::engine::{VersionWindow, Within};

use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ::service::{Connection, Listener, Wake, Waker};
use anyhow::Context as _;
use proto::process::{Hello, Join, Welcome, hello};

use claims::StorageNode;
use service::Stop;
use supervisor::Supervisor;

/// How long the leader waits for every other node's daemon to join, and a
/// member to reach the leader: the nodes of a deployment are started
/// together, so this covers one that is starting rather than one waiting to
/// be scheduled.
pub const JOIN_TIMEOUT: Duration = Duration::from_secs(300);

/// How long a leader that accepts other nodes holds a request that starts something on a node of
/// the deployment that has not joined it (the copy of the module's source, a reserved socket, a
/// process's start) before it refuses the request naming the node: the node joins once its
/// operator runs `hlse serve` with the deployment's package there, as after an update that
/// added it to `hosts`. It is shorter than the bound the updater gives a node to reply to a spawn
/// (two minutes), so an update whose node never joined ends with this refusal.
pub const JOIN_WAIT: Duration = Duration::from_secs(90);

/// A sender to the daemon's service thread that wakes it: the thread blocks on its sockets and its
/// processes' exits, and what another thread hands it through a channel reaches it with the wake
/// this sender fires after each message.
pub(crate) struct ToService<T> {
    sender: std::sync::mpsc::Sender<T>,
    wake: Wake,
}

impl<T> Clone for ToService<T> {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            wake: self.wake.clone(),
        }
    }
}

impl<T> ToService<T> {
    /// Sends on `sender` and wakes with `wake`.
    pub(crate) fn new(sender: std::sync::mpsc::Sender<T>, wake: Wake) -> Self {
        Self { sender, wake }
    }

    /// Sends `value` and wakes the service thread.
    ///
    /// # Errors
    ///
    /// Gives `value` back when the service thread ended.
    pub(crate) fn send(&self, value: T) -> Result<(), std::sync::mpsc::SendError<T>> {
        self.sender.send(value)?;
        self.wake.wake();
        Ok(())
    }
}

/// Where a daemon runs and how it reaches the other nodes' daemons.
#[derive(Debug, Clone)]
pub struct DaemonOptions {
    /// The deployment, by its policy package's name: the daemon's Storage Server on the node is
    /// the deployment's own.
    pub deployment: String,
    /// The node's runtime directory, the user's ([`::service::RuntimeDirectory::of_user`]):
    /// the deployment's Storage Server keeps its socket in the deployment's directory there.
    pub runtime: ::service::RuntimeDirectory,
    /// The node's GPU registration file, where the daemon claims the GPUs its engines run on
    /// for the deployment ([`gpus::node`] on every node).
    pub gpus: PathBuf,
    /// Nodes of the deployment.
    pub nnodes: u32,
    /// This node's rank; the leader is rank 0.
    pub node_rank: u32,
    /// This node's name in the deployment, its entry of `hosts`, as rank layouts name it.
    pub host: String,
    /// The address the other nodes reach this node at: its processes' sockets and its Storage
    /// Server's listener are reached there. Required with several nodes; `None` for one node,
    /// whose processes all run on its host.
    pub address: Option<IpAddr>,
    /// The leader's join endpoint: on the leader, the host its members reach it at; on a
    /// member, the endpoint the leader bound. Required with several nodes.
    pub dist_init_addr: Option<::service::Endpoint>,
    /// The leader's process socket, which engines connect to.
    pub socket: PathBuf,
    /// How long the leader waits for the members, and a member for the leader's welcome.
    pub join_timeout: Duration,
    /// How long a leader that accepts other nodes holds a request for a node that has not joined
    /// it ([`JOIN_WAIT`]).
    pub join_wait: Duration,
    /// The lease the leader grants every member that joins (`admin_config.node_lease`,
    /// [`lease`]); a member takes the term its leader's welcome states.
    pub node_lease: Duration,
    /// The settings of the deployment's Storage Server on every node it serves on
    /// (`Config::storage_settings`). The leader gives them to every claim of the
    /// deployment, so the Storage Server a node starts for it serves with them.
    pub storage: storage::Settings,
    /// The GPUs of the node the daemon places engines on, by the ordinals launches state: the
    /// devices its environment narrows it to at its start ([`gpus::Devices::of_environment`]).
    pub devices: gpus::Devices,
    /// The executable image the node's engines run, as its `engine` command
    /// (`proto::ENGINE_COMMAND`): the running `hlse`'s own ([`RUNNING_IMAGE`]), so every engine
    /// a daemon starts runs the build the daemon runs.
    pub image: PathBuf,
}

/// The daemon's downward path to the engines its service supervises, and the
/// reports they send up: the daemon commands an engine and reads its `Report`s
/// without holding its connection, which the service owns.
///
/// A clone of this shares the same ends. The reports have one consumer, the
/// updater's [`processes::Processes`], so that every acknowledgement and every
/// failure an engine states reaches the update in flight.
#[derive(Clone)]
pub struct ProcessCommands {
    /// Commands, by the engine that is to execute them.
    pub(crate) commands: ToService<(u64, proto::process::Command)>,
    /// Every report an engine sent, by the engine that sent it.
    pub(crate) reports:
        Arc<std::sync::Mutex<std::sync::mpsc::Receiver<(u64, proto::process::Report)>>>,
}

impl std::fmt::Debug for ProcessCommands {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ProcessCommands")
    }
}

impl ProcessCommands {
    /// Sends `command` to engine `engine`.
    ///
    /// # Errors
    ///
    /// Fails when the service stopped: nothing would carry the command.
    pub fn send(&self, engine: u64, command: proto::process::Command) -> anyhow::Result<()> {
        self.commands
            .send((engine, command))
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))
    }

    /// The next report an engine sent, with the engine that sent it,
    /// waiting at most `timeout` for one.
    pub fn report(&self, timeout: Duration) -> Option<(u64, proto::process::Report)> {
        let deadline = Instant::now() + timeout;
        let reports = ::service::lock(&self.reports);
        // A report, the deadline, or a service that stopped sending each end
        // the wait.
        match reports.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(report) => Some(report),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => None,
        }
    }
}

/// The ends of the engines' outbound connection asks on the leader's service: every ask an
/// engine sends on its process link (`Report::dial`, `send`, `receive`, `hangup`), with the engine
/// that sent it, and where each answer goes (`Command::dialed`, `sent`, `received`, `hung_up`),
/// carried to that engine's process link. The leader's node carries the asks out over its
/// connections (`crate::node::egress`). A report of no kind states that the engine's process link
/// closed: the node releases the listeners its packages held.
pub(crate) struct EgressLink {
    pub(crate) asks: std::sync::mpsc::Receiver<(u64, proto::process::Report)>,
    pub(crate) answers: ToService<(u64, proto::process::Command)>,
}

/// A running daemon. Dropping it stops its service and ends every process
/// it supervises.
pub struct Daemon {
    /// The updater's ends of the service on the leader: its requests down,
    /// and the peers and exits up. `None` on a member. Taken once, by the
    /// updater's [`processes::Processes`]; behind a lock because a `Daemon` is
    /// shared between the HTTP threads and the channel ends are not
    /// themselves `Sync`.
    link: std::sync::Mutex<Option<processes::ProcessLink>>,
    /// The ends of the engines' outbound connection asks on the leader ([`EgressLink`]); `None`
    /// on a member, and once taken.
    egress: std::sync::Mutex<Option<EgressLink>>,
    /// The processes this node supervises, which the service keeps current:
    /// the updater and the deployment's status rows read them.
    table: Option<service::ProcessTable>,
    /// The versions the leader's connections agreed on, which the service keeps current; `None`
    /// on a member.
    spoken: Option<service::NegotiatedVersions>,
    /// One token per thing the updater has to read, so the thread that
    /// advances the update waits instead of polling.
    awake: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    /// Planned leader switchover commands to the leader's service; `None` on a member.
    switchover: Option<ToService<service::SwitchoverOp>>,
    /// The process socket engines connect to, on the leader. Its listener, which the service
    /// owns, removes a Unix socket's file when it closes.
    address: Option<String>,
    requested: Arc<AtomicBool>,
    checkpoint: Arc<AtomicBool>,
    /// The service's waker, fired with a stop.
    wake: Wake,
    /// The service thread, which ends stopped (`None`), or stopped for an exec with what it
    /// served, beside the stop it read, which goes on with the service if the exec does not
    /// happen.
    thread: Option<JoinHandle<Served>>,
    /// The updater's ends and the stop of a service checkpointed for an exec
    /// ([`Daemon::checkpoint`]), for the service to go on with should the exec not replace the
    /// image ([`Daemon::take_back`]).
    passed: Option<(Option<service::Updater>, Stop)>,
}

/// How a service thread ended ([`service::Ended`]), and the stop it read.
type Served = (anyhow::Result<service::Ended>, Stop);

/// The leader's channel ends handed to [`Daemon::running`].
struct RunningEnds {
    link: processes::ProcessLink,
    egress: EgressLink,
    awake: std::sync::mpsc::Receiver<()>,
    table: service::ProcessTable,
    spoken: service::NegotiatedVersions,
    switchover: ToService<service::SwitchoverOp>,
}

/// The ends of the leader's service: the service's own ([`service::Updater`]) and the
/// updater's ([`processes::ProcessLink`]), with the token channel that wakes the updater's thread
/// and the process table both read.
struct LeaderEnds {
    service: service::Updater,
    running: RunningEnds,
}

impl LeaderEnds {
    /// The two ends of a leader's service whose waker fires `wake`.
    fn new(wake: &Wake) -> Self {
        let (commands, commands_rx) = std::sync::mpsc::channel();
        let (reports, reports_rx) = std::sync::mpsc::channel();
        let (asks, asks_rx) = std::sync::mpsc::channel();
        let (requests, requests_rx) = std::sync::mpsc::channel();
        let (greetings, greetings_rx) = std::sync::mpsc::channel();
        let spoken: service::NegotiatedVersions = Default::default();
        let (exits, exits_rx) = std::sync::mpsc::channel();
        let (started, started_rx) = std::sync::mpsc::channel();
        let (activity, awake) = std::sync::mpsc::channel();
        let (switchover_tx, switchover_rx) = std::sync::mpsc::channel();
        let table: service::ProcessTable = Default::default();
        Self {
            service: service::Updater {
                commands: commands_rx,
                reports,
                egress: asks,
                requests: requests_rx,
                greetings,
                exits,
                started,
                wake: activity,
                processes: Arc::clone(&table),
                spoken: Arc::clone(&spoken),
                switchover: switchover_rx,
            },
            running: RunningEnds {
                egress: EgressLink {
                    asks: asks_rx,
                    answers: ToService::new(commands.clone(), wake.clone()),
                },
                link: processes::ProcessLink {
                    requests: ToService::new(requests, wake.clone()),
                    greetings: greetings_rx,
                    exits: exits_rx,
                    started: started_rx,
                    commands: ProcessCommands {
                        commands: ToService::new(commands, wake.clone()),
                        reports: Arc::new(std::sync::Mutex::new(reports_rx)),
                    },
                },
                awake,
                table,
                spoken,
                switchover: ToService::new(switchover_tx, wake.clone()),
            },
        }
    }
}

/// A node's daemon while it starts, and the stop that ends its start ([`Starting::stopper`]).
///
/// The leader's start waits until every other node joined it, and a member's until the leader
/// welcomed it. A stop requested from another thread ends either wait at once, so a node told to
/// stop while it starts ends without bringing a service up rather than waiting out the join
/// timeout. The stopper is the service's own: once the service runs, the same stopper stops it.
pub(crate) struct Starting {
    options: DaemonOptions,
    /// The leader's join listener its caller bound ([`Daemon::bind_join`]).
    join: Option<Listener>,
    stop: Stop,
    /// Fires the waker of `stop`.
    wake: Wake,
}

impl Starting {
    /// The start of this node's daemon with `options`; `join` is the join listener a leader of
    /// several nodes waits for its members at.
    ///
    /// # Errors
    ///
    /// Fails when the node's rank lies outside the deployment's nodes, a deployment of several
    /// nodes names no leader address, or the daemon's waker cannot be made.
    pub(crate) fn new(options: DaemonOptions, join: Option<Listener>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            options.nnodes >= 1 && options.node_rank < options.nnodes,
            "node rank {} lies outside {} nodes",
            options.node_rank,
            options.nnodes
        );
        anyhow::ensure!(
            options.nnodes == 1 || options.dist_init_addr.is_some(),
            "a deployment of several nodes needs the leader's address (`--dist-init-addr`)"
        );
        let waker = Waker::new().context("creating the daemon's waker")?;
        let wake = waker.wake();
        Ok(Self {
            options,
            join,
            stop: Stop {
                requested: Arc::new(AtomicBool::new(false)),
                checkpoint: Arc::new(AtomicBool::new(false)),
                waker,
            },
            wake,
        })
    }

    /// What stops this start from another thread while [`Starting::run`] waits, and the daemon's
    /// service once it runs.
    pub(crate) fn stopper(&self) -> Stopper {
        Stopper {
            requested: Arc::clone(&self.stop.requested),
            wake: self.wake.clone(),
        }
    }

    /// Starts the daemon. The leader binds its process socket and waits until every member below
    /// `nnodes` joined at its join listener; a member joins the leader. Returns once the service
    /// runs, or `None` when a stop ([`Starting::stopper`]) ended the start first: what had joined
    /// is closed, and no service runs.
    ///
    /// # Errors
    ///
    /// Fails when a socket cannot be bound, a member does not join in time,
    /// or the leader cannot be reached or refuses this member.
    pub(crate) fn run(self) -> anyhow::Result<Option<Daemon>> {
        let Self {
            options,
            join,
            mut stop,
            wake,
        } = self;
        let requested = Arc::clone(&stop.requested);
        let checkpoint = Arc::clone(&stop.checkpoint);

        let (address, thread, ends) = if options.node_rank == 0 {
            let Some((joins, members)) = join_members(&options, join, &mut stop)? else {
                return Ok(None);
            };
            let leader_address = node_address(&options)?;
            // Engines may run on any joined node. A deployment with a
            // network address exposes process control on that interface;
            // single-host deployments retain their Unix socket.
            let listener = match leader_address {
                Some(ip) => bind_processes(ip)?,
                None => {
                    let endpoint = ::service::Endpoint::unix(&options.socket);
                    Listener::bind(&endpoint)
                        .with_context(|| format!("binding the process socket {endpoint}"))?
                }
            };
            let address = listener.endpoint().to_string();
            // While nodes may join, their processes reach this node's
            // Storage Server too: their Transfer Servers read its storage.
            let local = local(&options, leader_address, joins.is_some())?;
            let host = options.host.clone();
            let node_lease = options.node_lease;
            let LeaderEnds { service, running } = LeaderEnds::new(&wake);
            let thread = std::thread::Builder::new()
                .name("daemon".into())
                .spawn(move || {
                    let served = service::serve_leader(
                        service::LeaderStart {
                            host,
                            local,
                            listener,
                            joins,
                            node_lease,
                            members,
                            updater: service,
                        },
                        &mut stop,
                    );
                    (served, stop)
                })
                .context("starting the daemon's service")?;
            (Some(address), thread, Some(running))
        } else {
            let Some((leader, version, lease)) = join_leader(&options, &mut stop)? else {
                return Ok(None);
            };
            let local = local(&options, node_address(&options)?, true)?;
            let thread = std::thread::Builder::new()
                .name("daemon".into())
                .spawn(move || {
                    let served = service::serve_member(local, leader, version, lease, &mut stop);
                    (served, stop)
                })
                .context("starting the daemon's service")?;
            (None, thread, None)
        };
        Ok(Some(Daemon::running(
            address, requested, checkpoint, wake, thread, ends,
        )))
    }
}

/// Binds the leader's join listener for the endpoint `dist_init_addr` states: its port on
/// every interface (port 0 picks one). Returns the listener and the endpoint members join at,
/// the stated host with the bound port, which the leader's readiness record states.
fn bind_join_listener(
    dist_init_addr: &::service::Endpoint,
) -> anyhow::Result<(Listener, ::service::Endpoint)> {
    let ::service::Endpoint::Tcp { host, port } = dist_init_addr else {
        anyhow::bail!("the leader's join endpoint {dist_init_addr} is no TCP endpoint");
    };
    let listener = Listener::bind(&::service::Endpoint::Tcp {
        host: std::net::Ipv4Addr::UNSPECIFIED.to_string(),
        port: *port,
    })
    .with_context(|| format!("binding the leader's join endpoint {dist_init_addr}"))?;
    let bound = listener
        .endpoint()
        .port()
        .context("a TCP listener has a port")?;
    Ok((
        listener,
        ::service::Endpoint::Tcp {
            host: host.clone(),
            port: bound,
        },
    ))
}

/// The service checkpoint restored across a daemon's succession, with its [`::service::FdTable`],
/// the storage server switched over before it, and the retained previous image when an uncommitted
/// update may still restart adopted engines of that build.
pub(crate) struct AdoptedService {
    pub(crate) snapshot: ServiceSnapshot,
    pub(crate) fds: ::service::FdTable,
    pub(crate) storage: Option<storage_server::Storage>,
    pub(crate) previous: Option<PreviousImage>,
    pub(crate) window: VersionWindow,
    /// Whose the restored listeners' socket files are: the predecessor's until this process
    /// serves in its place.
    pub(crate) inheritance: ::service::Inheritance,
}

impl Daemon {
    /// Binds the leader's join listener for the endpoint `dist_init_addr` states: its port on
    /// every interface (port 0 picks one). Returns the listener and the endpoint members join at,
    /// the stated host with the bound port, which the leader's readiness record states.
    ///
    /// # Errors
    ///
    /// Fails when the endpoint is no TCP endpoint or its port cannot be bound.
    pub fn bind_join(
        dist_init_addr: &::service::Endpoint,
    ) -> anyhow::Result<(Listener, ::service::Endpoint)> {
        bind_join_listener(dist_init_addr)
    }

    /// Starts this node's daemon ([`Starting::run`]), for a caller that never stops it while it
    /// starts. Returns once the service runs.
    ///
    /// # Errors
    ///
    /// As [`Starting::new`] and [`Starting::run`].
    pub fn start(options: DaemonOptions, join: Option<Listener>) -> anyhow::Result<Self> {
        Starting::new(options, join)?
            .run()?
            .context("the daemon's start was stopped")
    }

    /// A running daemon of the service thread `thread`, which `wake` wakes; `ends` are the
    /// updater's ends of a leader's service, `None` on a member.
    fn running(
        address: Option<String>,
        requested: Arc<AtomicBool>,
        checkpoint: Arc<AtomicBool>,
        wake: Wake,
        thread: JoinHandle<Served>,
        ends: Option<RunningEnds>,
    ) -> Self {
        let (link, egress, awake, table, spoken, switchover) = match ends {
            Some(RunningEnds {
                link,
                egress,
                awake,
                table,
                spoken,
                switchover,
            }) => (
                Some(link),
                Some(egress),
                Some(awake),
                Some(table),
                Some(spoken),
                Some(switchover),
            ),
            None => (None, None, None, None, None, None),
        };
        Self {
            table,
            spoken,
            link: std::sync::Mutex::new(link),
            egress: std::sync::Mutex::new(egress),
            awake: std::sync::Mutex::new(awake),
            switchover,
            address,
            requested,
            checkpoint,
            wake,
            thread: Some(thread),
            passed: None,
        }
    }

    /// Restores the service checkpointed by the previous process ([`Daemon::checkpoint`]), with
    /// `storage`, the storage server switched over before ([`Daemon::switch_storage`]), on host
    /// `host`, the name the configuration this image serves with gives the node; `address` is the
    /// leader's process socket, `None` on a member. A leader grants the nodes that join from now
    /// on the lease `node_lease`, this image's `admin_config.node_lease`; each node that joined
    /// before keeps the lease it was granted. `network` is the sockets a leader that accepted no
    /// other node binds as this image makes it the leader of several ([`Network`]); `address` is
    /// then its process socket.
    ///
    /// # Errors
    ///
    /// Fails when the service thread cannot start.
    pub(crate) fn restore(
        host: String,
        address: Option<String>,
        mut adopted: AdoptedService,
        node_lease: Duration,
        network: Option<Network>,
    ) -> anyhow::Result<Self> {
        if let ServiceSnapshot::Leader {
            node_lease: granted,
            ..
        } = &mut adopted.snapshot
        {
            *granted = node_lease;
        }
        let waker = Waker::new().context("creating the daemon's waker")?;
        let wake = waker.wake();
        let requested = Arc::new(AtomicBool::new(false));
        let checkpoint = Arc::new(AtomicBool::new(false));
        let mut stop = Stop {
            requested: Arc::clone(&requested),
            checkpoint: Arc::clone(&checkpoint),
            waker,
        };
        let leader = matches!(adopted.snapshot, ServiceSnapshot::Leader { .. });
        let LeaderEnds {
            service: ends,
            running,
        } = LeaderEnds::new(&wake);
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::restore(host, adopted, ends, network, &mut stop);
                (served, stop)
            })
            .context("starting the daemon's service")?;
        Ok(Self::running(
            address,
            requested,
            checkpoint,
            wake,
            thread,
            leader.then_some(running),
        ))
    }

    /// Stops the service between two rounds and checkpoints everything it serves into a
    /// [`ServiceSnapshot`] and [`::service::FdTable`], for the next image to restore
    /// ([`Daemon::restore`]): its processes and connections outlive this daemon, and the process
    /// socket's file stays for the next image.
    ///
    /// # Errors
    ///
    /// Fails when the service ended or failed before it checkpointed, and when its checkpoint
    /// failed with nothing passed on: the service then goes on serving every process and
    /// connection it held, in a thread of its own again, and the error says why.
    pub(crate) fn checkpoint(&mut self) -> anyhow::Result<(ServiceSnapshot, ::service::FdTable)> {
        self.checkpoint.store(true, Ordering::Release);
        self.wake.wake();
        let thread = self
            .thread
            .take()
            .context("the daemon's service is not running")?;
        let (served, mut stop) = thread
            .join()
            .map_err(|_| anyhow::anyhow!("the daemon's service panicked"))?;
        match served? {
            service::Ended::Passed(passed) => {
                let passed = *passed;
                self.passed = Some((passed.updater, stop));
                Ok((passed.snapshot, passed.fds))
            }
            service::Ended::Stopped
            | service::Ended::Switchover(_)
            | service::Ended::MemberExec { .. }
            | service::Ended::MemberExecCommit(_)
            | service::Ended::MemberExecRollback { .. } => {
                anyhow::bail!("the daemon's service stopped before it checkpointed")
            }
            service::Ended::Refused(service::Refused { error, serving }) => {
                stop.checkpoint.store(false, Ordering::Release);
                let thread = std::thread::Builder::new()
                    .name("daemon".into())
                    .spawn(move || {
                        let served = serving(&mut stop);
                        (served, stop)
                    })
                    .context("starting the daemon's service again after its checkpoint failed")?;
                self.thread = Some(thread);
                Err(error.context("the daemon's service did not checkpoint and goes on serving"))
            }
        }
    }

    /// Restores the service this daemon checkpointed ([`Daemon::checkpoint`]) when the successor
    /// did not go on: the service thread starts again from its own snapshot and [`::service::FdTable`],
    /// with `storage`, the storage server the successor returned, and with the updater's ends and
    /// stop it had.
    ///
    /// # Errors
    ///
    /// Fails when no service was checkpointed or its thread cannot start.
    pub(crate) fn take_back(
        &mut self,
        host: String,
        snapshot: ServiceSnapshot,
        fds: ::service::FdTable,
        storage: Option<storage_server::Storage>,
    ) -> anyhow::Result<()> {
        let (updater, mut stop) = self
            .passed
            .take()
            .context("the daemon's service was not checkpointed")?;
        stop.checkpoint.store(false, Ordering::Release);
        // A member's service has no updater's ends: it restores with ends nothing reads.
        let updater = updater.unwrap_or_else(|| LeaderEnds::new(&self.wake).service);
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::restore(
                    host,
                    AdoptedService {
                        snapshot,
                        fds,
                        storage,
                        previous: None,
                        window: VersionWindow::new(),
                        // This process resumes the service it checkpointed itself.
                        inheritance: ::service::Inheritance::owned(),
                    },
                    updater,
                    None,
                    &mut stop,
                );
                (served, stop)
            })
            .context("starting the daemon's service again")?;
        self.thread = Some(thread);
        Ok(())
    }

    /// The versions the connections of the leader's service agreed on, as the service last
    /// published them (every round): the engine interface's on its engines' links, its members'
    /// and its clients', and the Storage Server protocol's on its claim. None on a member.
    pub(crate) fn spoken(&self) -> Negotiated {
        self.spoken
            .as_ref()
            .map(|spoken| ::service::lock(spoken).clone())
            .unwrap_or_default()
    }

    /// The ends of the engines' outbound connection asks: `None` on a member daemon, and once
    /// taken, `None` again: one owner carries them out.
    pub(crate) fn egress_link(&self) -> Option<EgressLink> {
        ::service::lock(&self.egress).take()
    }

    /// The updater's ends of this node's service: `None` on a member daemon,
    /// and once taken, `None` again: one owner reads them.
    pub(crate) fn process_link(&self) -> Option<processes::ProcessLink> {
        ::service::lock(&self.link).take()
    }

    /// Takes the leader's service ends, wake receiver, and shared process table for building the
    /// deployment's updater; `None` on a member daemon or once already taken.
    pub(crate) fn take_leader_handles(
        &self,
    ) -> Option<(
        processes::ProcessLink,
        std::sync::mpsc::Receiver<()>,
        crate::epoch::ProcessTable,
    )> {
        let link = self.process_link()?;
        let awake = ::service::lock(&self.awake).take()?;
        let table = self.table.clone()?;
        Some((link, awake, table))
    }

    /// The leader's process socket, which engines connect to; `None` on a
    /// member.
    pub fn address(&self) -> Option<&str> {
        self.address.as_deref()
    }

    /// What stops this daemon's service from another thread while one waits for its end
    /// ([`Daemon::wait`]): the stop [`Daemon::stop`] asks for, without the join.
    pub fn stopper(&self) -> Stopper {
        Stopper {
            requested: Arc::clone(&self.requested),
            wake: self.wake.clone(),
        }
    }

    /// Checks that `target` is currently joined and speaks `proto::HANDOVER`.
    pub(crate) fn switchover_check(&self, target: &str) -> anyhow::Result<SwitchoverTarget> {
        let switchover = self
            .switchover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        switchover
            .send(service::SwitchoverOp::Check {
                target: target.to_owned(),
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped before answering"))?
    }

    /// Streams a planned leader switchover payload to `target` and waits for its decisive reply
    /// (or for `target` to restart as a member without taking `revision`). Never resumes on silence.
    pub(crate) fn switchover_send(
        &self,
        target: &str,
        revision: u64,
        state: Vec<u8>,
    ) -> anyhow::Result<SwitchoverDecision> {
        let switchover = self
            .switchover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        switchover
            .send(service::SwitchoverOp::Send {
                target: target.to_owned(),
                revision,
                state,
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv().map_err(|_| {
            anyhow::anyhow!("the daemon's service stopped while awaiting switchover reply")
        })
    }

    /// Completes a taken leader switchover: redirects remaining members to `new_join`, waits for
    /// `target`'s `HandoverDone` (after engines attached), reaps any processes left on this host
    /// (`OldStop`), then stops the local Storage Server (`OldEnd`).
    pub(crate) fn switchover_finish(
        &self,
        target: &str,
        revision: u64,
        new_join: Option<String>,
        new_hosts: Vec<String>,
    ) -> anyhow::Result<()> {
        let switchover = self
            .switchover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        switchover
            .send(service::SwitchoverOp::Finish {
                target: target.to_owned(),
                revision,
                new_join,
                new_hosts,
                done: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped during switchover finish"))?
    }

    /// Cancels a pending switchover wait in the leader's service.
    pub(crate) fn switchover_cancel(&self) {
        if let Some(switchover) = &self.switchover {
            let _ = switchover.send(service::SwitchoverOp::Cancel);
        }
    }

    /// Asks every connected member daemon to switch to a successor running `image` (verified
    /// against `digest` when non-empty) with the stated `HLSE_SYSROOT` (`None` keeps the member's
    /// environment, `Some(None)` unsets it, `Some(Some(path))` sets it), returning once every
    /// member has replied or disconnected.
    pub(crate) fn member_exec(
        &self,
        image: String,
        digest: String,
        sysroot: Option<Option<String>>,
    ) -> anyhow::Result<MemberExecReport> {
        let switchover = self
            .switchover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (has_sysroot, sysroot) = match sysroot {
            None => (false, String::new()),
            Some(None) => (true, String::new()),
            Some(Some(path)) => (true, path),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        switchover
            .send(service::SwitchoverOp::MemberExec {
                image,
                digest,
                has_sysroot,
                sysroot,
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv().map_err(|_| {
            anyhow::anyhow!("the daemon's service stopped while awaiting member exec replies")
        })
    }

    /// Asks connected member daemons (all supporting members, or only `hosts` when specified)
    /// to exec back to the previous image and sysroot they kept before their last `member_exec`.
    pub(crate) fn member_exec_rollback(
        &self,
        hosts: Option<Vec<String>>,
    ) -> anyhow::Result<MemberExecReport> {
        let switchover = self
            .switchover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        switchover
            .send(service::SwitchoverOp::MemberExecRollback { hosts, reply: tx })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv().map_err(|_| {
            anyhow::anyhow!(
                "the daemon's service stopped while awaiting member exec rollback replies"
            )
        })
    }

    /// Has the node's storage server switch over to the daemon's successor process at the
    /// other end of `channel` while the service serves on (`StorageNode::switch_storage`): the
    /// receiver is told `Ok` once the successor serves the node's storage, and why otherwise.
    /// `None` when no storage server serves the node.
    ///
    /// # Errors
    ///
    /// Fails when this daemon leads no deployment, its service stopped, or the server starts.
    pub(crate) fn switch_storage(
        &self,
        channel: std::os::unix::net::UnixStream,
    ) -> anyhow::Result<Option<std::sync::mpsc::Receiver<Result<(), String>>>> {
        let switchover = self
            .switchover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        switchover
            .send(service::SwitchoverOp::SwitchStorage { channel, reply: tx })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv().map_err(|_| {
            anyhow::anyhow!("the daemon's service stopped before it switched over its storage")
        })?
    }

    /// Has the service go on with `storage`, the storage server a successor that did not go on
    /// returned, in place of the one it switched over ([`Daemon::switch_storage`]). A service that
    /// stopped drops it, which stops the server.
    pub(crate) fn take_storage_back(&self, storage: storage_server::Storage) {
        match &self.switchover {
            Some(switchover) => {
                if switchover
                    .send(service::SwitchoverOp::TakeStorageBack(Box::new(storage)))
                    .is_err()
                {
                    tracing::warn!(
                        "the daemon's service stopped: the storage server it returned stops"
                    );
                }
            }
            None => tracing::warn!(
                "this daemon leads no deployment: the storage server returned to it stops"
            ),
        }
    }

    /// Suppresses child restarts in this node's storage server (e.g., Transfer Server) once the
    /// daemon enters shutdown, while keeping the storage server itself alive until [`Self::stop`].
    pub(crate) fn begin_stopping(&self) {
        if let Some(switchover) = &self.switchover {
            let _ = switchover.send(service::SwitchoverOp::BeginStopping);
        }
    }

    /// Notifies connected member daemons that the update committed so they may drop their held
    /// previous-image rollback descriptors.
    pub(crate) fn member_exec_commit(&self) {
        if let Some(switchover) = &self.switchover {
            let _ = switchover.send(service::SwitchoverOp::MemberExecCommit);
        }
    }

    /// Cancels an active member-exec wait in the leader's service.
    pub(crate) fn member_exec_cancel(&self) {
        if let Some(switchover) = &self.switchover {
            let _ = switchover.send(service::SwitchoverOp::MemberExecCancel);
        }
    }

    /// Waits for a member daemon's service thread, returning why it yielded.
    pub(crate) fn wait_member(mut self) -> anyhow::Result<MemberEnded> {
        let Some(thread) = self.thread.take() else {
            return Ok(MemberEnded::Stopped);
        };
        let (served, _stop) = thread
            .join()
            .map_err(|_| anyhow::anyhow!("the daemon's service panicked"))?;
        match served? {
            service::Ended::Switchover(incoming) => Ok(MemberEnded::Switchover(incoming)),
            service::Ended::MemberExec { request, state } => {
                Ok(MemberEnded::Exec { request, state })
            }
            service::Ended::MemberExecCommit(state) => Ok(MemberEnded::ExecCommit(state)),
            service::Ended::MemberExecRollback { id, state } => {
                Ok(MemberEnded::ExecRollback { id, state })
            }
            service::Ended::Stopped | service::Ended::Passed(_) | service::Ended::Refused(_) => {
                Ok(MemberEnded::Stopped)
            }
        }
    }

    /// Resumes serving as a member from a live [`MemberState`], preserving its supervised
    /// processes, Storage Server, and leader connection.
    pub(crate) fn resume_member_state(state: MemberState) -> anyhow::Result<Self> {
        let waker = Waker::new().context("creating the daemon's waker")?;
        let wake = waker.wake();
        let requested = Arc::new(AtomicBool::new(false));
        let checkpoint = Arc::new(AtomicBool::new(false));
        let mut stop = Stop {
            requested: Arc::clone(&requested),
            checkpoint: Arc::clone(&checkpoint),
            waker,
        };
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::serve_member(
                    state.local,
                    state.leader,
                    state.version,
                    state.lease,
                    &mut stop,
                );
                (served, stop)
            })
            .context("resuming member daemon service")?;
        Ok(Self::running(
            None, requested, checkpoint, wake, thread, None,
        ))
    }

    /// Resumes serving as a member after a switchover was refused, preserving `incoming`'s live
    /// supervisor, Storage Server, and leader connection.
    pub(crate) fn resume_member(incoming: IncomingSwitchover) -> anyhow::Result<Self> {
        Self::resume_member_state(MemberState {
            local: incoming.local,
            leader: incoming.leader,
            version: incoming.version,
            lease: incoming.lease,
        })
    }

    /// Promotes a member daemon's live [`service::Local`] (already supervising this host's engines
    /// and Storage Server) into a running leader daemon on `process_listener` (and optional `join`
    /// listener when multi-node).
    pub(crate) fn promote_from_member(
        host: String,
        mut local: Local,
        process_listener: Listener,
        join: Option<Listener>,
        node_lease: Duration,
        deployment: String,
    ) -> anyhow::Result<Self> {
        local.supervisor.rebind_to_updater();
        let address = process_listener.endpoint().to_string();
        let waker = Waker::new().context("creating the daemon's waker")?;
        let wake = waker.wake();
        let requested = Arc::new(AtomicBool::new(false));
        let checkpoint = Arc::new(AtomicBool::new(false));
        let mut stop = Stop {
            requested: Arc::clone(&requested),
            checkpoint: Arc::clone(&checkpoint),
            waker,
        };
        let LeaderEnds { service, running } = LeaderEnds::new(&wake);
        let joins = join
            .map(|listener| service::Joins::new(listener, node_lease, JOIN_WAIT, Some(deployment)));
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::serve_leader(
                    service::LeaderStart {
                        host,
                        local,
                        listener: process_listener,
                        joins,
                        node_lease,
                        members: Vec::new(),
                        updater: service,
                    },
                    &mut stop,
                );
                (served, stop)
            })
            .context("starting promoted leader daemon service")?;
        Ok(Self::running(
            Some(address),
            requested,
            checkpoint,
            wake,
            thread,
            Some(running),
        ))
    }

    /// Binds a process socket for a promoted leader: TCP on `address` when `multi_node`, else a
    /// Unix socket at `socket`.
    pub(crate) fn bind_process_socket(
        socket: &std::path::Path,
        address: Option<IpAddr>,
    ) -> anyhow::Result<Listener> {
        match address {
            Some(ip) => bind_processes(ip),
            None => {
                let endpoint = ::service::Endpoint::unix(socket);
                Listener::bind(&endpoint)
                    .with_context(|| format!("binding the process socket {endpoint}"))
            }
        }
    }

    /// Waits until the service ends: on a member, when the leader's
    /// connection closes; on any node, once a [`Stopper`] stopped it.
    ///
    /// # Errors
    ///
    /// Returns the service's failure.
    pub fn wait(mut self) -> anyhow::Result<()> {
        self.join()
    }

    /// Stops the service and ends every process it supervises.
    pub fn stop(&mut self) -> anyhow::Result<()> {
        self.requested.store(true, Ordering::Release);
        self.wake.wake();
        self.join()
    }

    fn join(&mut self) -> anyhow::Result<()> {
        let Some(thread) = self.thread.take() else {
            return Ok(());
        };
        let (served, _stop) = thread
            .join()
            .map_err(|_| anyhow::anyhow!("the daemon's service panicked"))?;
        served.map(drop)
    }
}

/// Stops a daemon's service from any thread ([`Daemon::stopper`]).
#[derive(Clone)]
pub struct Stopper {
    requested: Arc<AtomicBool>,
    wake: Wake,
}

impl Stopper {
    /// Asks the service to stop: it ends every process it supervises and its thread ends, which
    /// ends the [`Daemon::wait`] of whoever waits for it.
    pub fn stop(&self) {
        self.requested.store(true, Ordering::Release);
        self.wake.wake();
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// This node's supervisor and claims. `remote_pages` says whether another
/// node's processes reach this node's Storage Server: a member node's
/// server serves the engine on the leader's page requests, and every node's
/// server of a deployment that other nodes may join exposes its storage to
/// their Transfer Servers' reads.
fn local(
    options: &DaemonOptions,
    address: Option<IpAddr>,
    remote_pages: bool,
) -> anyhow::Result<Local> {
    Ok(Local::new(
        Supervisor::new(
            options.host.clone(),
            gpus::Gpus::open(&options.gpus, &options.deployment, options.devices.clone())
                .with_context(|| {
                    format!(
                        "opening the GPU registration file {}",
                        options.gpus.display()
                    )
                })?,
            options.image.clone(),
        ),
        StorageNode::new(
            options.runtime.clone(),
            options.deployment.clone(),
            options.host.clone(),
            remote_pages,
            address,
            options.storage.clone(),
        ),
        address,
    )
    .with_gpus_path(options.gpus.clone()))
}

/// The members that joined before the leader serves, at the join listener the caller bound
/// (`join`, [`Daemon::bind_join`]) when the deployment names a join endpoint
/// (`dist_init_addr`): every node rank below `nnodes` (other than the leader's) within the join
/// timeout; `None` once `stop` was requested first. The wait blocks on the listener, the joining
/// connections and the stop's waker, so a join or a stop ends it as it arrives. The listener
/// stays bound while the leader serves, so a node may join the running deployment later
/// (`Joins`).
fn join_members(
    options: &DaemonOptions,
    join: Option<Listener>,
    stop: &mut Stop,
) -> anyhow::Result<Option<(Option<service::Joins>, Vec<service::Membership>)>> {
    let Some(listener) = join else {
        anyhow::ensure!(
            options.nnodes == 1,
            "a leader of {} nodes needs its join listener",
            options.nnodes
        );
        return Ok(Some((None, Vec::new())));
    };
    tracing::info!(endpoint = %listener.endpoint(), nodes = options.nnodes, "awaiting the deployment's other nodes");

    let mut joins = service::Joins::new(
        listener,
        options.node_lease,
        options.join_wait,
        Some(options.deployment.clone()),
    );
    let deadline = Instant::now() + options.join_timeout;
    let mut members: Vec<service::Membership> = Vec::new();
    let awaited = |members: &[service::Membership]| {
        (1..options.nnodes)
            .filter(|rank| !members.iter().any(|member| member.node_rank == *rank))
            .count()
    };
    loop {
        // A stop ends the wait; dropping the joins closes the listener and every member's
        // connection, so the members that joined end too.
        if stop.requested() {
            tracing::info!("the node stopped while it awaited the deployment's other nodes");
            return Ok(None);
        }
        let admitted = joins.admit(&members, proto::ENGINE_INTERFACE)?;
        members.extend(admitted);
        if awaited(&members) == 0 {
            return Ok(Some((Some(joins), members)));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        anyhow::ensure!(
            !remaining.is_zero(),
            "{} of {} nodes joined within {:?}",
            options.nnodes as usize - awaited(&members),
            options.nnodes,
            options.join_timeout
        );
        let mut descriptors: Vec<libc::pollfd> = joins
            .poll_fds()
            .chain(std::iter::once(stop.waker.poll_fd()))
            .collect();
        ::service::wait_ready(&mut descriptors, Some(remaining))?;
    }
}

/// The address the other nodes reach this node at (`DaemonOptions::address`): `None` for a
/// deployment that names no join endpoint, whose processes all run on this host.
///
/// # Errors
///
/// Fails when a node of several states no address.
fn node_address(options: &DaemonOptions) -> anyhow::Result<Option<IpAddr>> {
    if options.dist_init_addr.is_none() {
        return Ok(None);
    }
    options.address.map(Some).with_context(|| {
        format!(
            "node {} of a deployment of {} nodes states no address the other nodes reach it at",
            options.host, options.nnodes
        )
    })
}

/// Binds the leader's process socket on `address`, the address the other nodes reach its node at,
/// on a port the kernel picks: the engines of every node connect to it there.
///
/// # Errors
///
/// Fails when the address is not one of this host's, or no port can be bound on it.
fn bind_processes(address: IpAddr) -> anyhow::Result<Listener> {
    let endpoint = ::service::Endpoint::tcp(std::net::SocketAddr::new(address, 0));
    Listener::bind(&endpoint).with_context(|| format!("binding the process socket {endpoint}"))
}

/// The sockets the other nodes of a deployment reach its leader at: the join listener they join
/// at and the process socket on the leader's address, which their engines connect to.
///
/// A leader started as the one node of its deployment binds neither: its process socket is a
/// Unix socket and it accepts no node. An update that makes it the leader of several nodes takes
/// the daemon's exec ([`crate::config::hosts_effect`]), whose next image binds them before it goes
/// on with anything ([`Network::bind`]) and hands them to the service it resumes
/// ([`Daemon::resume`]), which accepts nodes from then on and serves its process socket there.
pub(crate) struct Network {
    /// The address the other nodes reach this node at.
    pub(crate) address: IpAddr,
    /// The process socket on `address`.
    pub(crate) processes: Listener,
    /// The join listener, on every interface.
    pub(crate) join: Listener,
}

impl Network {
    /// Binds the join listener for `join`, the endpoint the deployment's configuration states
    /// (its first host and `admin_config.join`, [`Daemon::bind_join`]), and the process socket on
    /// `address`. Returns them with the endpoint members join at, which the leader's readiness
    /// record states.
    ///
    /// # Errors
    ///
    /// Fails when either cannot be bound: the join port is taken, or `address` is not this
    /// host's.
    pub(crate) fn bind(
        address: IpAddr,
        join: &::service::Endpoint,
    ) -> anyhow::Result<(Self, ::service::Endpoint)> {
        let (join, endpoint) = bind_join_listener(join)?;
        let processes = bind_processes(address)?;
        Ok((
            Self {
                address,
                processes,
                join,
            },
            endpoint,
        ))
    }
}

/// A member's join: connects to the leader at the join endpoint the leader reported bound
/// (`dist_init_addr`, from the leader's readiness record), states this node, the address the
/// other nodes reach it at and the versions of the engine interface it speaks, and
/// reads the leader's welcome; `None` once `stop` was requested before the welcome arrived.
/// Returns the connection, the version the leader agreed on, and the lease the welcome grants
/// from the instant this node asked to join (none from a leader of an earlier version).
/// The member identity presented in a `Join` hello when connecting to a leader.
pub(super) struct JoinPeer<'a> {
    pub(super) deployment: &'a str,
    pub(super) node_rank: u32,
    pub(super) host: &'a str,
    pub(super) reached_at: IpAddr,
}

fn join_leader(
    options: &DaemonOptions,
    stop: &mut Stop,
) -> anyhow::Result<Option<(Connection, u32, lease::Lease)>> {
    let address = options
        .dist_init_addr
        .as_ref()
        .context("a member needs the leader's address")?;
    let reached_at = node_address(options)?.context("a member states its address")?;
    join_endpoint(
        address,
        JoinPeer {
            deployment: &options.deployment,
            node_rank: options.node_rank,
            host: &options.host,
            reached_at,
        },
        options.join_timeout,
        proto::ENGINE_INTERFACE,
        stop,
    )
}

/// Connects to a leader's join endpoint, sending this member's `Join` hello (carrying any durable
/// `switchover.toml` outcome for `peer.deployment`) and awaiting its `Welcome`.
pub(super) fn join_endpoint(
    address: &::service::Endpoint,
    peer: JoinPeer<'_>,
    join_timeout: Duration,
    window: ::service::Versions,
    stop: &mut Stop,
) -> anyhow::Result<Option<(Connection, u32, lease::Lease)>> {
    let JoinPeer {
        deployment,
        node_rank,
        host,
        reached_at,
    } = peer;
    let mut connection =
        Connection::connect(address).with_context(|| format!("joining the leader at {address}"))?;
    // Report any recorded switchover outcome so a leader waiting on `handing` learns immediately if
    // this node restarted without taking the revision (`Leadership.tla::Resume`).
    let answer = crate::package::revision::directory(deployment)
        .ok()
        .and_then(|dir| crate::package::revision::Revisions::open(dir).ok())
        .and_then(|revs| revs.switchover_answer().ok().flatten());
    let (handover_revision, handover_taken, handover_refused) = match answer {
        Some(answer) => match answer.outcome {
            crate::package::revision::SwitchoverDecision::Taken => {
                (answer.revision, true, String::new())
            }
            crate::package::revision::SwitchoverDecision::Refused { reason } => {
                (answer.revision, false, reason)
            }
        },
        None => (0, false, String::new()),
    };
    // The lease the welcome grants runs from the instant this node asked, which precedes the
    // leader's hearing of it.
    let asked = lease::monotonic_ns();
    connection.deliver(&Hello {
        oldest: window.oldest(),
        newest: window.newest(),
        build: proto::BUILD.to_owned(),
        peer: Some(hello::Peer::Join(Join {
            node_rank,
            host: host.to_owned(),
            address: reached_at.to_string(),
            handover_revision,
            handover_taken,
            handover_refused,
            supports_exec: true,
        })),
    })?;
    // The welcome, or a stop: the wait blocks on the connection and the stop's waker.
    let deadline = Instant::now() + join_timeout;
    let welcome: Welcome = loop {
        if let Some(welcome) = connection.try_recv()? {
            break welcome;
        }
        if stop.requested() {
            tracing::info!(leader = %address, "the node stopped while it awaited the leader's welcome");
            return Ok(None);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        anyhow::ensure!(
            !remaining.is_zero(),
            "the leader did not reply to this node's hello within {:?}",
            join_timeout
        );
        let [socket, local] = connection.poll_fds();
        ::service::wait_ready(&mut [socket, local, stop.waker.poll_fd()], Some(remaining))?;
    };
    if let Some(refusal) = welcome.refusal {
        return Err(anyhow::Error::new(refusal).context("the leader refused this node"));
    }
    let version = proto::agreed(window, welcome.version).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        welcome.lease_ms > 0,
        "the leader at {address} granted no node lease (`lease_ms == 0`)"
    );
    let config = lease::LeaseConfig::from_term(Duration::from_millis(welcome.lease_ms));
    let lease = lease::Lease::with_config(config, asked);
    tracing::info!(leader = %address, node_rank, version, lease_ms = welcome.lease_ms, "joined the leader");
    Ok(Some((connection, version, lease)))
}

/// Queries a target node's join listener for whether it took switchover `revision` of `deployment`
/// (`Leadership.tla::RestartNode` recovery when a switching node restarts).
pub(crate) fn query_switchover(
    address: &::service::Endpoint,
    deployment: &str,
    revision: u64,
    timeout: Duration,
    window: ::service::Versions,
) -> anyhow::Result<proto::process::HandoverStatus> {
    let mut connection = Connection::connect(address)
        .with_context(|| format!("querying handover status at {address}"))?;
    connection.deliver(&Hello {
        oldest: window.oldest(),
        newest: window.newest(),
        build: proto::BUILD.to_owned(),
        peer: Some(hello::Peer::HandoverQuery(proto::process::HandoverQuery {
            deployment: deployment.to_owned(),
            revision,
        })),
    })?;
    let deadline = Instant::now() + timeout;
    let welcome: Welcome = loop {
        if let Some(welcome) = connection.try_recv()? {
            break welcome;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        anyhow::ensure!(!remaining.is_zero(), "handover status query timed out");
        let [socket, local] = connection.poll_fds();
        ::service::wait_ready(&mut [socket, local], Some(remaining))?;
    };
    if let Some(refusal) = welcome.refusal {
        return Err(anyhow::Error::new(refusal).context("target refused handover query"));
    }
    welcome
        .handover_status
        .context("target welcome omitted handover status")
}

#[cfg(test)]
mod tests;
