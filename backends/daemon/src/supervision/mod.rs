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
pub(crate) mod gpus;
pub mod lease;

pub(crate) mod processes;
mod service;

mod supervisor;
pub use supervisor::Reaped;

pub(crate) use service::{
    HandoverOutcome, HandoverTarget, IncomingHandover, IncomingMemberExec, MemberExecOutcome,
    MemberState, ServiceHandoff, Spoken,
};

/// How a member daemon's service ended: stopped cleanly, received a planned leader handover,
/// or received a coordinated member-daemon exec / commit / rollback command.
pub(crate) enum MemberEnded {
    Stopped,
    Handover(Box<IncomingHandover>),
    Exec(Box<IncomingMemberExec>),
    ExecCommit(Box<MemberState>),
    ExecRollback { id: u64, state: Box<MemberState> },
}

/// The process link of an engine that greeted the leader: its engine number, the build its hello
/// states and the version of the engine interface it agreed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Greeting {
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
    let mut server = config.storage_config.clone();
    server.peer_hosts = u32::try_from(config.hosts.len().saturating_sub(1)).unwrap_or(u32::MAX);
    if server.tcp.is_none() && config.hosts.len() > 1 {
        server.tcp = Some(::service::Endpoint::Tcp {
            host: std::net::Ipv4Addr::UNSPECIFIED.to_string(),
            port: 0,
        });
    }
    storage::Settings {
        server,
        connector: config.kv_cache_config.mooncake.clone(),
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
        nnodes: identity.nodes,
        node_rank: identity.rank,
        host: identity.host.clone(),
        address: identity.address,
        dist_init_addr: identity.join.clone(),
        socket: instance.join("process.sock"),
        join_timeout: JOIN_TIMEOUT,
        join_wait: JOIN_WAIT,
        node_lease: config.admin_config.node_lease,
        storage: storage_settings(config),
        image: PathBuf::from(RUNNING_IMAGE),
    }
}

/// The kernel's name of the executable image this process runs. The engines and the servers a
/// daemon starts for its deployment (the Storage Server) are commands of the
/// running build, so the daemon starts them from its own image: the path names that image even
/// after the file it was loaded from is replaced or removed.
pub(crate) const RUNNING_IMAGE: &str = "/proc/self/exe";

/// The window of the previous image while this daemon may execute it again ([`Within`]).
static PREVIOUS_WINDOW: std::sync::Mutex<Option<::service::Versions>> = std::sync::Mutex::new(None);

/// The window of the engine interface this daemon speaks on every connection it greets or is
/// greeted on: its image's (`proto::ENGINE_INTERFACE`), narrowed to the window of the image it
/// may hand its connections back to while it holds one ([`Within`]).
///
/// A daemon executed for a change holds the image that executed it until the change converged,
/// and executes it again with every connection should the change not converge. That image goes
/// on only with connections that speak versions it speaks, so a connection greeted in the
/// meantime agrees on a version both images speak, and the connections agreed earlier speak one
/// already. Once the change converged the daemon speaks its image's whole window again; what a
/// connection agreed on stays its version until it closes.
pub(crate) fn engine_window() -> ::service::Versions {
    let previous = *::service::lock(&PREVIOUS_WINDOW);
    previous
        .and_then(|previous| proto::ENGINE_INTERFACE.intersect(previous))
        .unwrap_or(proto::ENGINE_INTERFACE)
}

/// This daemon speaking the engine interface within the window of an image it may hand its
/// connections back to ([`engine_window`]), from [`Within::window`] until it is dropped.
#[derive(Debug)]
pub(crate) struct Within(());

impl Within {
    /// Narrows what this daemon speaks to the versions `previous` holds too. A handoff is taken
    /// only when the two windows share a version, so the narrowed window holds one.
    pub(crate) fn window(previous: ::service::Versions) -> Self {
        *::service::lock(&PREVIOUS_WINDOW) = Some(previous);
        Self(())
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        *::service::lock(&PREVIOUS_WINDOW) = None;
    }
}

use std::net::IpAddr;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ::service::{Connection, Listener, Wake, Waker};
use anyhow::Context as _;
use proto::process::{Hello, Join, Welcome, hello};

use claims::ClaimHolder;
use service::{Local, Stop};
use supervisor::Supervisor;

/// How long the leader waits for every other node's daemon to join, and a
/// member to reach the leader: the nodes of a deployment are started
/// together, so this covers one that is starting rather than one waiting to
/// be scheduled.
pub const JOIN_TIMEOUT: Duration = Duration::from_secs(300);

/// How long a leader that accepts other nodes holds a request that starts something on a node of
/// the deployment that has not joined it (the copy of the module's source, a reserved socket, a
/// process's start) before it refuses the request naming the node: the node joins once its
/// operator runs `evoserve serve` with the deployment's package there, as after an update that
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
    /// The executable image the node's engines run, as its `engine` command
    /// (`proto::ENGINE_COMMAND`): the running `evoserve`'s own ([`RUNNING_IMAGE`]), so every engine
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
/// connections (`crate::node::egress`).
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
    spoken: Option<service::SpokenTable>,
    /// One token per thing the updater has to read, so the thread that
    /// advances the update waits instead of polling.
    awake: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    /// Planned leader handover commands to the leader's service; `None` on a member.
    handover: Option<ToService<service::HandoverOp>>,
    /// The process socket engines connect to, on the leader. Its listener, which the service
    /// owns, removes a Unix socket's file when it closes.
    address: Option<String>,
    requested: Arc<AtomicBool>,
    handoff: Arc<AtomicBool>,
    /// The service's waker, fired with a stop.
    wake: Wake,
    /// The service thread, which ends stopped (`None`), or stopped for an exec with what it
    /// served, beside the stop it read, which goes on with the service if the exec does not
    /// happen.
    thread: Option<JoinHandle<Served>>,
    /// The updater's ends and the stop of a service handed over for an exec
    /// ([`Daemon::hand_over`]), for the service to go on with should the exec not replace the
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
    spoken: service::SpokenTable,
    handover: ToService<service::HandoverOp>,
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
        let spoken: service::SpokenTable = Default::default();
        let (exits, exits_rx) = std::sync::mpsc::channel();
        let (started, started_rx) = std::sync::mpsc::channel();
        let (activity, awake) = std::sync::mpsc::channel();
        let (handover_tx, handover_rx) = std::sync::mpsc::channel();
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
                handover: handover_rx,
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
                handover: ToService::new(handover_tx, wake.clone()),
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
                handoff: Arc::new(AtomicBool::new(false)),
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
        let handoff = Arc::clone(&stop.handoff);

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
            let LeaderEnds { service, running } = LeaderEnds::new(&wake);
            let thread = std::thread::Builder::new()
                .name("daemon".into())
                .spawn(move || {
                    let served = service::serve_leader(
                        &host, local, listener, joins, members, service, &mut stop,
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
            address, requested, handoff, wake, thread, ends,
        )))
    }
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
        handoff: Arc<AtomicBool>,
        wake: Wake,
        thread: JoinHandle<Served>,
        ends: Option<RunningEnds>,
    ) -> Self {
        let (link, egress, awake, table, spoken, handover) = match ends {
            Some(RunningEnds {
                link,
                egress,
                awake,
                table,
                spoken,
                handover,
            }) => (
                Some(link),
                Some(egress),
                Some(awake),
                Some(table),
                Some(spoken),
                Some(handover),
            ),
            None => (None, None, None, None, None, None),
        };
        Self {
            table,
            spoken,
            link: std::sync::Mutex::new(link),
            egress: std::sync::Mutex::new(egress),
            awake: std::sync::Mutex::new(awake),
            handover,
            address,
            requested,
            handoff,
            wake,
            thread: Some(thread),
            passed: None,
        }
    }

    /// Goes on with the service the previous image passed on in an exec
    /// ([`Daemon::hand_over`]), on host `host`, the name the configuration this image serves with
    /// gives the node; `address` is the leader's process socket, `None` on a member. A leader
    /// grants the nodes that join from now on the lease `node_lease`, this image's
    /// `admin_config.node_lease`; each node that joined before keeps the lease it was granted.
    /// `network` is the sockets a leader that accepted no other node binds as this image makes
    /// it the leader of several ([`Network`]); `address` is then its process socket.
    ///
    /// # Errors
    ///
    /// Fails when the service thread cannot start.
    pub(crate) fn resume(
        host: String,
        address: Option<String>,
        mut service: ServiceHandoff,
        descriptors: Vec<OwnedFd>,
        node_lease: Duration,
        network: Option<Network>,
        adopted_launches: Vec<proto::config::EngineArgs>,
    ) -> anyhow::Result<Self> {
        if let ServiceHandoff::Leader {
            node_lease: granted,
            ..
        } = &mut service
        {
            *granted = node_lease;
        }
        let waker = Waker::new().context("creating the daemon's waker")?;
        let wake = waker.wake();
        let requested = Arc::new(AtomicBool::new(false));
        let handoff = Arc::new(AtomicBool::new(false));
        let mut stop = Stop {
            requested: Arc::clone(&requested),
            handoff: Arc::clone(&handoff),
            waker,
        };
        let leader = matches!(service, ServiceHandoff::Leader { .. });
        let LeaderEnds {
            service: ends,
            running,
        } = LeaderEnds::new(&wake);
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::resume(
                    host,
                    service,
                    descriptors,
                    ends,
                    network,
                    adopted_launches,
                    &mut stop,
                );
                (served, stop)
            })
            .context("starting the daemon's service")?;
        Ok(Self::running(
            address,
            requested,
            handoff,
            wake,
            thread,
            leader.then_some(running),
        ))
    }

    /// Stops the service between two rounds and returns everything it
    /// serves, for the next image to go on with ([`Daemon::resume`]): its
    /// processes and connections outlive this daemon, and the process
    /// socket's file stays for the next image.
    ///
    /// # Errors
    ///
    /// Fails when the service ended or failed before it passed on, and when its handoff failed
    /// with nothing passed on: the service then goes on serving every process and connection it
    /// held, in a thread of its own again, and the error says why it did not pass on.
    pub(crate) fn hand_over(&mut self) -> anyhow::Result<(ServiceHandoff, Vec<OwnedFd>)> {
        self.handoff.store(true, Ordering::Release);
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
                Ok((passed.handoff, passed.descriptors))
            }
            service::Ended::Stopped
            | service::Ended::Handover(_)
            | service::Ended::MemberExec(_)
            | service::Ended::MemberExecCommit(_)
            | service::Ended::MemberExecRollback { .. } => {
                anyhow::bail!("the daemon's service stopped before it passed on")
            }
            service::Ended::Refused(service::Refused { error, serving }) => {
                stop.handoff.store(false, Ordering::Release);
                let thread = std::thread::Builder::new()
                    .name("daemon".into())
                    .spawn(move || {
                        let served = serving(&mut stop);
                        (served, stop)
                    })
                    .context("starting the daemon's service again after its handoff failed")?;
                self.thread = Some(thread);
                Err(error.context("the daemon's service did not pass on and goes on serving"))
            }
        }
    }

    /// Goes on with the service this daemon handed over ([`Daemon::hand_over`]) when the exec it
    /// was handed over for did not replace the image: the service thread starts again from its
    /// own handoff and descriptors, as the next image would, with the updater's ends and the stop
    /// it had, so every process stays supervised (its pidfd, its lifeline, its connections) and
    /// the updater's link to the service holds.
    ///
    /// # Errors
    ///
    /// Fails when no service was handed over or its thread cannot start; the handoff's
    /// descriptors close then.
    pub(crate) fn take_back(
        &mut self,
        host: String,
        handoff: ServiceHandoff,
        descriptors: Vec<OwnedFd>,
    ) -> anyhow::Result<()> {
        let (updater, mut stop) = self
            .passed
            .take()
            .context("the daemon's service was not handed over")?;
        stop.handoff.store(false, Ordering::Release);
        // A member's service has no updater's ends: it resumes with ends nothing reads.
        let updater = updater.unwrap_or_else(|| LeaderEnds::new(&self.wake).service);
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::resume(
                    host,
                    handoff,
                    descriptors,
                    updater,
                    None,
                    Vec::new(),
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
    pub(crate) fn spoken(&self) -> Spoken {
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
    pub(crate) fn handover_check(&self, target: &str) -> anyhow::Result<HandoverTarget> {
        let handover = self
            .handover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        handover
            .send(service::HandoverOp::Check {
                target: target.to_owned(),
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped before answering"))?
    }

    /// Streams a planned leader handover payload to `target` and waits for its decisive reply
    /// (or for `target` to restart as a member without taking `revision`). Never resumes on silence.
    pub(crate) fn handover_send(
        &self,
        target: &str,
        revision: u64,
        state: Vec<u8>,
    ) -> anyhow::Result<HandoverOutcome> {
        let handover = self
            .handover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        handover
            .send(service::HandoverOp::Send {
                target: target.to_owned(),
                revision,
                state,
                reply: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv().map_err(|_| {
            anyhow::anyhow!("the daemon's service stopped while awaiting handover reply")
        })
    }

    /// Completes a taken leader handover: redirects remaining members to `new_join`, waits for
    /// `target`'s `HandoverDone` (after engines attached), reaps any processes left on this host
    /// (`OldStop`), then stops the local Storage Server (`OldEnd`).
    pub(crate) fn handover_finish(
        &self,
        target: &str,
        revision: u64,
        new_join: Option<String>,
        new_hosts: Vec<String>,
    ) -> anyhow::Result<()> {
        let handover = self
            .handover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        handover
            .send(service::HandoverOp::Finish {
                target: target.to_owned(),
                revision,
                new_join,
                new_hosts,
                done: tx,
            })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped during handover finish"))?
    }

    /// Cancels a pending handover wait in the leader's service.
    pub(crate) fn handover_cancel(&self) {
        if let Some(handover) = &self.handover {
            let _ = handover.send(service::HandoverOp::Cancel);
        }
    }

    /// Asks every connected member daemon to `fexecve` in place into `image` (verified against
    /// `digest` when non-empty) with the stated `EVOSERVE_SYSROOT` (`None` keeps the member's
    /// environment, `Some(None)` unsets it, `Some(Some(path))` sets it), returning once every
    /// member has replied or disconnected.
    pub(crate) fn member_exec(
        &self,
        image: String,
        digest: String,
        sysroot: Option<Option<String>>,
    ) -> anyhow::Result<MemberExecOutcome> {
        let handover = self
            .handover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (has_sysroot, sysroot) = match sysroot {
            None => (false, String::new()),
            Some(None) => (true, String::new()),
            Some(Some(path)) => (true, path),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        handover
            .send(service::HandoverOp::MemberExec {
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
    ) -> anyhow::Result<MemberExecOutcome> {
        let handover = self
            .handover
            .as_ref()
            .context("this daemon is not leading a deployment")?;
        let (tx, rx) = std::sync::mpsc::channel();
        handover
            .send(service::HandoverOp::MemberExecRollback { hosts, reply: tx })
            .map_err(|_| anyhow::anyhow!("the daemon's service stopped"))?;
        rx.recv().map_err(|_| {
            anyhow::anyhow!(
                "the daemon's service stopped while awaiting member exec rollback replies"
            )
        })
    }

    /// Notifies connected member daemons that the update committed so they may drop their held
    /// previous-image rollback descriptors.
    pub(crate) fn member_exec_commit(&self) {
        if let Some(handover) = &self.handover {
            let _ = handover.send(service::HandoverOp::MemberExecCommit);
        }
    }

    /// Cancels an active member-exec wait in the leader's service.
    pub(crate) fn member_exec_cancel(&self) {
        if let Some(handover) = &self.handover {
            let _ = handover.send(service::HandoverOp::MemberExecCancel);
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
            service::Ended::Handover(incoming) => Ok(MemberEnded::Handover(incoming)),
            service::Ended::MemberExec(incoming) => Ok(MemberEnded::Exec(incoming)),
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
        let handoff = Arc::new(AtomicBool::new(false));
        let mut stop = Stop {
            requested: Arc::clone(&requested),
            handoff: Arc::clone(&handoff),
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
        Ok(Self::running(None, requested, handoff, wake, thread, None))
    }

    /// Resumes serving as a member after a handover was refused, preserving `incoming`'s live
    /// supervisor, Storage Server, and leader connection.
    pub(crate) fn resume_member(incoming: IncomingHandover) -> anyhow::Result<Self> {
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
        let handoff = Arc::new(AtomicBool::new(false));
        let mut stop = Stop {
            requested: Arc::clone(&requested),
            handoff: Arc::clone(&handoff),
            waker,
        };
        let LeaderEnds { service, running } = LeaderEnds::new(&wake);
        let joins = join
            .map(|listener| service::Joins::new(listener, node_lease, JOIN_WAIT, Some(deployment)));
        let thread = std::thread::Builder::new()
            .name("daemon".into())
            .spawn(move || {
                let served = service::serve_leader(
                    &host,
                    local,
                    process_listener,
                    joins,
                    Vec::new(),
                    service,
                    &mut stop,
                );
                (served, stop)
            })
            .context("starting promoted leader daemon service")?;
        Ok(Self::running(
            Some(address),
            requested,
            handoff,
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
            gpus::Gpus::open(&options.gpus, &options.deployment).with_context(|| {
                format!(
                    "opening the GPU registration file {}",
                    options.gpus.display()
                )
            })?,
            options.image.clone(),
        )
        .context("creating the daemon's lifeline")?,
        ClaimHolder::new(
            options.runtime.clone(),
            options.deployment.clone(),
            options.host.clone(),
            remote_pages,
            address,
            options.storage.clone(),
        ),
        address,
    ))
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
        let admitted = joins.admit(&members)?;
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
        let (join, endpoint) = Daemon::bind_join(join)?;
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
fn join_leader(
    options: &DaemonOptions,
    stop: &mut Stop,
) -> anyhow::Result<Option<(Connection, u32, Option<lease::Lease>)>> {
    let address = options
        .dist_init_addr
        .as_ref()
        .context("a member needs the leader's address")?;
    let reached_at = node_address(options)?.context("a member states its address")?;
    join_endpoint(
        address,
        &options.deployment,
        options.node_rank,
        &options.host,
        reached_at,
        options.join_timeout,
        stop,
    )
}

/// Connects to a leader's join endpoint, sending this member's `Join` hello (carrying any durable
/// `handover.toml` outcome for `deployment`) and awaiting its `Welcome`.
pub(super) fn join_endpoint(
    address: &::service::Endpoint,
    deployment: &str,
    node_rank: u32,
    host: &str,
    reached_at: IpAddr,
    join_timeout: Duration,
    stop: &mut Stop,
) -> anyhow::Result<Option<(Connection, u32, Option<lease::Lease>)>> {
    let mut connection =
        Connection::connect(address).with_context(|| format!("joining the leader at {address}"))?;
    let window = engine_window();
    // Report any recorded handover outcome so a leader waiting on `handing` learns immediately if
    // this node restarted without taking the handed revision (`Leadership.tla::Resume`).
    let answer = crate::package::revision::directory(deployment)
        .ok()
        .and_then(|dir| crate::package::revision::Revisions::open(dir).ok())
        .and_then(|revs| revs.handover_answer().ok().flatten());
    let (handover_revision, handover_taken, handover_refused) = match answer {
        Some(answer) => match answer.outcome {
            crate::package::revision::HandoverOutcome::Taken => {
                (answer.revision, true, String::new())
            }
            crate::package::revision::HandoverOutcome::Refused { reason } => {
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
    let lease = (version >= proto::LEASES && welcome.lease_ms > 0)
        .then(|| lease::Lease::new(Duration::from_millis(welcome.lease_ms), asked));
    tracing::info!(leader = %address, node_rank, version, lease_ms = welcome.lease_ms, "joined the leader");
    Ok(Some((connection, version, lease)))
}

/// Queries a target node's join listener for whether it took handover `revision` of `deployment`
/// (`Leadership.tla::RestartNode` recovery when a handing node restarts).
pub(crate) fn query_handover(
    address: &::service::Endpoint,
    deployment: &str,
    revision: u64,
    timeout: Duration,
) -> anyhow::Result<proto::process::HandoverStatus> {
    let mut connection = Connection::connect(address)
        .with_context(|| format!("querying handover status at {address}"))?;
    let window = engine_window();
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
mod tests {
    use proto::process::{
        Downstream, Engine, NodesQuery, Request, Reserve, Stop, Upstream, downstream, reply,
        request, upstream,
    };

    use super::*;

    /// Sends request `id` of `kind` on `connection` and returns its reply.
    fn ask(connection: &mut Connection, id: u64, kind: request::Kind) -> proto::process::Reply {
        connection
            .deliver(&Upstream {
                kind: Some(upstream::Kind::Request(Request {
                    id,
                    kind: Some(kind),
                })),
            })
            .unwrap();
        loop {
            let message: Downstream = connection.recv_next().unwrap();
            if let Some(downstream::Kind::Reply(reply)) = message.kind {
                assert_eq!(reply.id, id);
                return reply;
            }
        }
    }

    /// A process the service starts for its connection, as the daemon's engine control starts a
    /// deployment's first launch and the relaunch of a lost engine, reaches the updater with the
    /// epoch its launch states; once it ended, the service's process table drops its row, and
    /// the updater still names it among its epoch's engines, ended: what a recovery's retention
    /// of the epoch reads.
    #[test]
    fn an_ended_engine_control_start_stays_its_launchs_epochs_ended_engine() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("process.sock");
        let daemon = Daemon::start(
            DaemonOptions {
                deployment: "model".to_owned(),
                runtime: ::service::RuntimeDirectory::within(directory.path()).unwrap(),
                gpus: directory.path().join(gpus::NODE),
                nnodes: 1,
                node_rank: 0,
                host: "localhost".to_owned(),
                address: None,
                dist_init_addr: None,
                socket,
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                // A process that ends at once, as an engine whose start failed.
                image: PathBuf::from("/bin/false"),
            },
            None,
        )
        .unwrap();
        let (link, _awake, table) = daemon.take_leader_handles().expect("the leader's handles");
        let epochs = Arc::new(crate::epoch::Epochs::new(table));
        let mut processes = processes::Processes::new(
            Arc::clone(&epochs),
            "model".to_owned(),
            link,
            crate::test_support::recorder(),
        );
        let address = daemon.address().unwrap().to_owned();
        let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
        client
            .deliver(&Hello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: proto::BUILD.to_owned(),
                peer: Some(hello::Peer::Engine(Engine {
                    deployment: "model".to_owned(),
                    engine: 0,
                    interface: 0,
                })),
            })
            .unwrap();
        let welcome: Welcome = client.recv_next().unwrap();
        assert_eq!(welcome.refusal, None);

        let mut launch = proto::config::EngineArgs::new(
            crate::config::engine_config(&crate::config::Config::default()).unwrap(),
        );
        launch.engine = 5;
        launch.epoch = 3;
        let spawned = ask(
            &mut client,
            1,
            request::Kind::Spawn(proto::process::Spawn {
                host: "localhost".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 5,
                inherit: Vec::new(),
                launch: serde_json::to_vec(&launch).unwrap(),
            }),
        );
        assert!(
            matches!(spawned.kind, Some(reply::Kind::Spawned(_))),
            "{spawned:?}"
        );

        // The updater takes the start and the exit the service saw.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut exited = false;
        while !exited {
            assert!(std::time::Instant::now() < deadline, "the exit arrives");
            exited = processes
                .events()
                .iter()
                .any(|event| matches!(event, processes::Event::Exit(_)));
            std::thread::sleep(Duration::from_millis(10));
        }
        // The service lists live processes alone: at its next rounds (here, the replies to
        // queries on the connection) the ended one's row goes.
        let mut id = 2;
        while epochs.processes().iter().any(|row| row.generation == 5) {
            assert!(id < 1000, "the row goes");
            let _ = ask(&mut client, id, request::Kind::Nodes(NodesQuery {}));
            id += 1;
            std::thread::sleep(Duration::from_millis(10));
        }

        let closed = processes.closed_engines(&[3].into());
        assert_eq!(
            (closed.engines, closed.ended, closed.epochs),
            (vec![("engine".to_owned(), 5)], vec![5], vec![3])
        );
    }

    /// The options of node `host` of a deployment of `nnodes` in `directory`, of rank
    /// `node_rank`, reached at `address` and joining at `join`, each host with its runtime
    /// directory; its processes run `/bin/true`.
    fn node_options(
        directory: &std::path::Path,
        (nnodes, node_rank, host): (u32, u32, &str),
        address: Option<IpAddr>,
        join: Option<::service::Endpoint>,
    ) -> DaemonOptions {
        let runtime = directory.join(host);
        std::fs::create_dir_all(&runtime).unwrap();
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime).unwrap(),
            gpus: directory.join(format!("{host}.gpus")),
            nnodes,
            node_rank,
            host: host.to_owned(),
            address,
            dist_init_addr: join,
            socket: directory.join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: PathBuf::from("/bin/true"),
        }
    }

    /// A client of the process socket at `address`, greeted, with the deployment's nodes its
    /// welcome states as (rank, host, address).
    fn greeted(address: &str) -> (Connection, Vec<(u32, String, String)>) {
        let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
        client
            .deliver(&Hello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: proto::BUILD.to_owned(),
                peer: Some(hello::Peer::Engine(Engine {
                    deployment: "model".to_owned(),
                    engine: 0,
                    interface: 0,
                })),
            })
            .unwrap();
        let welcome: Welcome = client.recv_next().unwrap();
        assert_eq!(welcome.refusal, None);
        let nodes = described(&welcome.nodes);
        (client, nodes)
    }

    /// `nodes` as (rank, host, address).
    fn described(nodes: &[proto::process::Node]) -> Vec<(u32, String, String)> {
        nodes
            .iter()
            .map(|node| (node.node_rank, node.host.clone(), node.address.clone()))
            .collect()
    }

    /// A leader started as the one node of its deployment (a Unix process socket, no join
    /// listener, named by its machine) begins to lead several across its daemon's exec, as an
    /// update that lists several `hosts` makes it: the next image's service, given the sockets the
    /// other nodes reach it at, goes on serving the connection the first image accepted, names
    /// its node by its entry and address, serves its process socket on that address, admits a
    /// node that joins, and places a process there, a spawn asked before the node joined waiting
    /// for its join.
    #[test]
    fn a_leader_of_one_node_leads_several_after_its_exec() {
        let directory = tempfile::tempdir().unwrap();
        let mut alone = Daemon::start(
            node_options(directory.path(), (1, 0, "machine"), None, None),
            None,
        )
        .unwrap();
        let unix = alone.address().unwrap().to_owned();
        let (mut served, nodes) = greeted(&unix);
        assert_eq!(nodes, [(0, "machine".to_owned(), String::new())]);

        let (handoff, descriptors) = alone.hand_over().unwrap();
        drop(alone);
        let (network, join) = Network::bind(
            std::net::Ipv4Addr::LOCALHOST.into(),
            &"127.0.0.1:0".parse().unwrap(),
        )
        .unwrap();
        let processes = network.processes.endpoint().to_string();
        let mut leader = Daemon::resume(
            "leader".to_owned(),
            Some(processes.clone()),
            handoff,
            descriptors,
            lease::DEFAULT_NODE_LEASE,
            Some(network),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(leader.address(), Some(processes.as_str()));
        assert!(processes.starts_with("127.0.0.1:"), "{processes}");

        // The connection the first image accepted is served on, and learns the node's new name
        // and the address the other nodes reach it at.
        let known = ask(&mut served, 1, request::Kind::Nodes(NodesQuery {}));
        let Some(reply::Kind::Nodes(known)) = known.kind else {
            panic!("{known:?}");
        };
        let leader_node = (0, "leader".to_owned(), "127.0.0.1".to_owned());
        assert_eq!(described(&known.nodes), std::slice::from_ref(&leader_node));

        // An engine that connects from now on reaches the process socket on the node's address,
        // and asks for a process on a node that has not joined yet, which waits for it.
        let (mut engine, nodes) = greeted(&processes);
        assert_eq!(nodes, std::slice::from_ref(&leader_node));
        let mut spawn = proto::process::Spawn {
            host: "member".to_owned(),
            group: "group".to_owned(),
            rank: 1,
            generation: 2,
            ..proto::process::Spawn::default()
        };
        let mut launch = proto::config::EngineArgs::new(
            crate::config::engine_config(&crate::config::Config::default()).unwrap(),
        );
        launch.engine = 2;
        launch.devices.clear();
        spawn.launch = serde_json::to_vec(&launch).unwrap();
        engine
            .deliver(&Upstream {
                kind: Some(upstream::Kind::Request(Request {
                    id: 7,
                    kind: Some(request::Kind::Spawn(spawn)),
                })),
            })
            .unwrap();

        // The node joins at the join listener, and the spawn that awaited it starts its process
        // there, whose exit comes back through the leader.
        let member = Daemon::start(
            node_options(
                directory.path(),
                (2, 1, "member"),
                Some(std::net::Ipv4Addr::new(127, 0, 0, 2).into()),
                Some(join),
            ),
            None,
        )
        .unwrap();
        let mut spawned = None;
        let mut exit = None;
        while spawned.is_none() || exit.is_none() {
            let message: Downstream = engine.recv_next().unwrap();
            match message.kind {
                Some(downstream::Kind::Reply(reply)) => {
                    assert_eq!((reply.id, reply.error.as_str()), (7, ""), "{reply:?}");
                    spawned = Some(reply);
                }
                Some(downstream::Kind::Event(proto::process::Event {
                    kind: Some(proto::process::event::Kind::Exit(ended)),
                })) => exit = Some(ended),
                _ => {}
            }
        }
        assert!(
            matches!(spawned.unwrap().kind, Some(reply::Kind::Spawned(_))),
            "the member started the process"
        );
        let exit = exit.unwrap();
        assert_eq!((exit.host.as_str(), exit.generation), ("member", 2));

        let known = ask(&mut served, 2, request::Kind::Nodes(NodesQuery {}));
        let Some(reply::Kind::Nodes(known)) = known.kind else {
            panic!("{known:?}");
        };
        assert_eq!(
            described(&known.nodes),
            [
                leader_node,
                (1, "member".to_owned(), "127.0.0.2".to_owned())
            ]
        );
        drop(member);
        leader.stop().unwrap();
    }

    /// A leader's service passed on goes on with what it served: the next image responds to a
    /// request on a connection the first service accepted, holds the socket the first one
    /// reserved, and ends it with the group's stop.
    #[test]
    fn a_resumed_service_serves_the_connections_and_reservations_of_its_handoff() {
        for network in [false, true] {
            resumed_service(network, Resumption::NextImage);
        }
    }

    /// An exec that fails after the service handed its state over gives it back: the service
    /// goes on in this image with every connection and reservation it served.
    #[test]
    fn a_service_taken_back_after_a_failed_exec_serves_its_connections_and_reservations() {
        for network in [false, true] {
            resumed_service(network, Resumption::TakenBack);
        }
    }

    /// The variable that marks the process [`a_service_whose_handoff_fails_goes_on_serving`]
    /// runs its case in.
    const OWN_PROCESS: &str = "EVOSERVE_TEST_HANDOFF_WITHOUT_DESCRIPTORS";

    /// A service whose handoff fails before it passed anything on (here: no descriptor of its
    /// processes can be made) goes on serving in this image: the handoff fails, and the service
    /// answers its connection, holds its reservation and ends it with the group's stop. The case
    /// lowers the process's descriptor limit, so it runs in a process of its own.
    #[test]
    fn a_service_whose_handoff_fails_goes_on_serving() {
        if std::env::var_os(OWN_PROCESS).is_some() {
            resumed_service(false, Resumption::Refused);
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "supervision::tests::a_service_whose_handoff_fails_goes_on_serving",
                "--test-threads=1",
            ])
            .env(OWN_PROCESS, "1")
            .status()
            .unwrap();
        assert!(
            status.success(),
            "the case failed in its own process: {status}"
        );
    }

    /// Which image goes on with a service handed over for an exec.
    enum Resumption {
        /// The next image, which the exec replaced this one with.
        NextImage,
        /// This image, whose exec did not happen.
        TakenBack,
        /// This image, whose service never passed on: its handoff failed for want of
        /// descriptors.
        Refused,
    }

    /// Runs `during` with the process's limit of open descriptors at the number open now, so no
    /// descriptor can be made meanwhile, and restores the limit after.
    fn without_descriptors<T>(during: impl FnOnce() -> T) -> T {
        let open = std::fs::read_dir("/proc/self/fd").unwrap().count();
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: reads this process's limit into `limit`.
        let read = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) };
        assert_eq!(read, 0);
        let lowered = libc::rlimit {
            // The directory read above held one descriptor more than remain open.
            rlim_cur: libc::rlim_t::try_from(open).unwrap().saturating_sub(1),
            rlim_max: limit.rlim_max,
        };
        // SAFETY: sets this process's soft limit, below its hard one.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &lowered) }, 0);
        let result = during();
        // SAFETY: restores the limit read above.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) }, 0);
        result
    }

    fn resumed_service(network: bool, resumption: Resumption) {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("process.sock");
        let join = network.then(|| Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap());
        let mut daemon = Daemon::start(
            DaemonOptions {
                deployment: "model".to_owned(),
                runtime: ::service::RuntimeDirectory::within(directory.path()).unwrap(),
                gpus: directory.path().join(gpus::NODE),
                nnodes: 1,
                node_rank: 0,
                host: "localhost".to_owned(),
                address: network.then(|| std::net::Ipv4Addr::LOCALHOST.into()),
                dist_init_addr: join.as_ref().map(|(_, endpoint)| endpoint.clone()),
                socket: socket.clone(),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: PathBuf::from(RUNNING_IMAGE),
            },
            join.map(|(listener, _)| listener),
        )
        .unwrap();
        let address = daemon.address().unwrap().to_owned();
        let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
        client
            .deliver(&Hello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: proto::BUILD.to_owned(),
                // A client of the socket: no engine number, no interface.
                peer: Some(hello::Peer::Engine(Engine {
                    deployment: "model".to_owned(),
                    engine: 0,
                    interface: 0,
                })),
            })
            .unwrap();
        let welcome: Welcome = client.recv_next().unwrap();
        assert_eq!(welcome.refusal, None);
        assert_eq!(welcome.version, proto::ENGINE_INTERFACE.newest());
        let reserved = ask(
            &mut client,
            1,
            request::Kind::Reserve(Reserve {
                host: "localhost".to_owned(),
                group: "model".to_owned(),
                engine: None,
                routable: false,
            }),
        );
        let Some(reply::Kind::Reserved(reserved)) = reserved.kind else {
            panic!("the reservation got no socket: {reserved:?}");
        };

        if let Resumption::Refused = resumption {
            let refused = without_descriptors(|| daemon.hand_over());
            assert!(refused.is_err(), "the handoff made its descriptors");
        }
        let mut next = match resumption {
            Resumption::Refused => daemon,
            Resumption::NextImage => {
                let (handoff, descriptors) = daemon.hand_over().unwrap();
                // The daemon that passed on ends nothing and leaves its socket.
                drop(daemon);
                assert_eq!(socket.exists(), !network);
                Daemon::resume(
                    "localhost".to_owned(),
                    Some(address),
                    handoff,
                    descriptors,
                    lease::DEFAULT_NODE_LEASE,
                    None,
                    Vec::new(),
                )
                .unwrap()
            }
            Resumption::TakenBack => {
                let (handoff, descriptors) = daemon.hand_over().unwrap();
                daemon
                    .take_back("localhost".to_owned(), handoff, descriptors)
                    .unwrap();
                daemon
            }
        };

        let nodes = ask(&mut client, 2, request::Kind::Nodes(NodesQuery {}));
        assert!(
            matches!(nodes.kind, Some(reply::Kind::Nodes(_))),
            "{nodes:?}"
        );
        std::net::TcpStream::connect(&reserved.address)
            .expect("the next image holds the reserved socket");
        let stopped = ask(
            &mut client,
            3,
            request::Kind::Stop(Stop {
                group: "model".to_owned(),
                generation: None,
            }),
        );
        assert!(stopped.error.is_empty(), "{}", stopped.error);
        // The group's stop closed the reservation the next image adopted: a launch that inherits
        // it is refused before anything starts.
        let refused = ask(
            &mut client,
            4,
            request::Kind::Spawn(proto::process::Spawn {
                host: "localhost".to_owned(),
                group: "model".to_owned(),
                inherit: vec![reserved.reservation],
                ..proto::process::Spawn::default()
            }),
        );
        assert!(refused.error.contains("no reservation"), "{refused:?}");
        next.stop().unwrap();
    }

    /// Creates a tiny executable script in `dir` that ignores engine args and sleeps until killed,
    /// so supervision handover tests verify live child survival and reaping without GPUs.
    fn sleeper_image(dir: &std::path::Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.join("sleeper-engine.sh");
        std::fs::write(&path, "#!/bin/sh\nexec sleep 60\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// Minimal CPU-only `EngineArgs` JSON placing one rank on `host` under `engine`.
    fn cpu_launch(host: &str, engine: u64, epoch: u64) -> Vec<u8> {
        let mut config = crate::config::engine_config(&crate::config::Config::default()).unwrap();
        config.parallel.engine_host = host.to_owned();
        config.parallel.worker_groups = vec![proto::config::WorkerGroupConfig {
            id: proto::config::WorkerGroupId("engine".to_owned()),
            role: proto::config::WorkerGroupRole::Model,
            copies: 1,
            ranks: vec![proto::config::WorkerRank {
                host: host.to_owned(),
                device: proto::config::RankDevice {
                    kind: proto::config::DeviceKind::Cpu,
                    index: None,
                },
            }],
            blocks: proto::config::WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
            queue_depth: 1,
            mem_fraction_static: None,
        }];
        let mut args = proto::config::EngineArgs::new(config);
        args.host = host.to_owned();
        args.deployment = "model".to_owned();
        args.engine = engine;
        args.epoch = epoch;
        serde_json::to_vec(&args).unwrap()
    }

    fn pid_alive(pid: u32) -> bool {
        // SAFETY: `kill(pid, 0)` only checks process existence.
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }

    fn connect_client(address: &str, deployment: &str) -> Connection {
        let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
        client
            .deliver(&Hello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: proto::BUILD.to_owned(),
                peer: Some(hello::Peer::Engine(Engine {
                    deployment: deployment.to_owned(),
                    engine: 0,
                    interface: 0,
                })),
            })
            .unwrap();
        let welcome: Welcome = client.recv_next().unwrap();
        assert_eq!(welcome.refusal, None);
        client
    }

    /// Planned leader handover (`Leadership.tla::Take`, `Handover.tla::OldStop` -> `OldEnd`):
    /// - Target member receives the handover payload without stopping its supervised process.
    /// - Target promotes its live `Local` into a leader daemon keeping the exact child PID alive.
    /// - Old leader reaps its own local child (`OldStop`) before exiting, without killing the
    ///   target's child.
    /// - The promoted new leader supervises and can later stop the adopted child cleanly.
    #[test]
    fn a_planned_handover_promotes_the_member_and_keeps_its_supervised_process_running() {
        let dir = tempfile::tempdir().unwrap();
        let image = sleeper_image(dir.path());
        let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "model".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 2,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: image.clone(),
            }
        };

        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "old", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join)).unwrap()
        });
        let member = Daemon::start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
        let mut leader = leader_thread.join().unwrap();

        let mut client = connect_client(leader.address().unwrap(), "model");
        // Spawn one child on `old` (must be reaped by OldStop) and one on `new` (must survive).
        let old_spawn = ask(
            &mut client,
            1,
            request::Kind::Spawn(proto::process::Spawn {
                host: "old".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 10,
                inherit: Vec::new(),
                launch: cpu_launch("old", 10, 1),
            }),
        );
        let Some(reply::Kind::Spawned(old_spawned)) = old_spawn.kind else {
            panic!("spawn on old failed: {old_spawn:?}");
        };
        let new_spawn = ask(
            &mut client,
            2,
            request::Kind::Spawn(proto::process::Spawn {
                host: "new".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 20,
                inherit: Vec::new(),
                launch: cpu_launch("new", 20, 2),
            }),
        );
        let Some(reply::Kind::Spawned(new_spawned)) = new_spawn.kind else {
            panic!("spawn on new failed: {new_spawn:?}");
        };
        assert!(pid_alive(old_spawned.pid));
        assert!(pid_alive(new_spawned.pid));

        let target = leader.handover_check("new").unwrap();
        assert_eq!(target.address, "127.0.0.2");

        let member_dir = dir.path().to_owned();
        let member_thread = std::thread::spawn(move || {
            let MemberEnded::Handover(mut incoming) = member.wait_member().unwrap() else {
                panic!("expected MemberEnded::Handover");
            };
            assert_eq!(incoming.revision, 5);
            assert_eq!(incoming.state, b"handover-state");
            assert_eq!(
                incoming.local.supervisor.pid_of("engine", 0, 20),
                Some(new_spawned.pid)
            );
            let proc_listener =
                Daemon::bind_process_socket(&member_dir.join("new-leader.sock"), None).unwrap();
            let proc_addr = proc_listener.endpoint().to_string();
            let promoted = Daemon::promote_from_member(
                "new".to_owned(),
                incoming.local,
                proc_listener,
                None,
                lease::DEFAULT_NODE_LEASE,
                "model".to_owned(),
            )
            .unwrap();
            incoming
                .leader
                .deliver(&proto::process::FromMember {
                    kind: Some(proto::process::from_member::Kind::HandoverReply(
                        proto::process::HandoverReply {
                            revision: 5,
                            taken: true,
                            error: String::new(),
                            requests: "unix:/tmp/new-req.sock".to_owned(),
                            process: proc_addr,
                            join: String::new(),
                        },
                    )),
                })
                .unwrap();
            incoming
                .leader
                .deliver(&proto::process::FromMember {
                    kind: Some(proto::process::from_member::Kind::HandoverDone(
                        proto::process::HandoverDone { revision: 5 },
                    )),
                })
                .unwrap();
            promoted
        });

        let outcome = leader
            .handover_send("new", 5, b"handover-state".to_vec())
            .unwrap();
        let HandoverOutcome::Taken { process, .. } = outcome else {
            panic!("expected Taken, got {outcome:?}");
        };
        leader
            .handover_finish("new", 5, None, vec!["new".to_owned()])
            .unwrap();
        leader.stop().unwrap();
        let mut promoted = member_thread.join().unwrap();

        // `OldStop`: old host's child was reaped before old leader exited.
        assert!(
            !pid_alive(old_spawned.pid),
            "old leader must reap its own local processes before exiting"
        );
        // Zero restart: new host's child kept running with the exact same PID.
        assert!(
            pid_alive(new_spawned.pid),
            "promoted new leader must keep its adopted process alive"
        );

        // Promoted leader supervises the adopted child and can stop & reap it cleanly.
        let mut new_client = connect_client(&process, "model");
        let stopped = ask(
            &mut new_client,
            1,
            request::Kind::Stop(Stop {
                group: "engine".to_owned(),
                generation: Some(20),
            }),
        );
        assert!(stopped.error.is_empty(), "{stopped:?}");
        assert!(
            !pid_alive(new_spawned.pid),
            "promoted leader stop must reap adopted process"
        );
        promoted.stop().unwrap();
    }

    /// A refused handover resumes the member with its live process untouched and lets the old
    /// leader continue serving without interruption (`Leadership.tla::Refuse` -> `Resume`).
    #[test]
    fn a_refused_handover_resumes_the_member_and_keeps_the_old_leader_serving() {
        let dir = tempfile::tempdir().unwrap();
        let image = sleeper_image(dir.path());
        let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "model".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 2,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: image.clone(),
            }
        };

        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "old", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join)).unwrap()
        });
        let member = Daemon::start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
        let mut leader = leader_thread.join().unwrap();

        let mut client = connect_client(leader.address().unwrap(), "model");
        let spawned = ask(
            &mut client,
            1,
            request::Kind::Spawn(proto::process::Spawn {
                host: "new".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 30,
                inherit: Vec::new(),
                launch: cpu_launch("new", 30, 1),
            }),
        );
        let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
            panic!("spawn failed: {spawned:?}");
        };

        let member_thread = std::thread::spawn(move || {
            let MemberEnded::Handover(mut incoming) = member.wait_member().unwrap() else {
                panic!("expected MemberEnded::Handover");
            };
            incoming
                .leader
                .deliver(&proto::process::FromMember {
                    kind: Some(proto::process::from_member::Kind::HandoverReply(
                        proto::process::HandoverReply {
                            revision: incoming.revision,
                            taken: false,
                            error: "api port in use".to_owned(),
                            requests: String::new(),
                            process: String::new(),
                            join: String::new(),
                        },
                    )),
                })
                .unwrap();
            Daemon::resume_member(*incoming).unwrap()
        });

        let outcome = leader.handover_send("new", 3, b"payload".to_vec()).unwrap();
        match outcome {
            HandoverOutcome::Refused(reason) => assert!(reason.contains("api port in use")),
            other => panic!("expected Refused, got {other:?}"),
        }
        let mut resumed_member = member_thread.join().unwrap();
        assert!(pid_alive(spawned.pid));

        // Old leader still supervises member and can cleanly stop the child.
        let stopped = ask(
            &mut client,
            2,
            request::Kind::Stop(Stop {
                group: "engine".to_owned(),
                generation: Some(30),
            }),
        );
        assert!(stopped.error.is_empty(), "{stopped:?}");
        assert!(!pid_alive(spawned.pid));
        resumed_member.stop().unwrap();
        leader.stop().unwrap();
    }

    /// `Leadership.tla::Resume` without `ResumeUnasked`: if the target disconnects before answering,
    /// the handing leader does NOT resume on silence, and resumes as soon as the target rejoins as
    /// a member without having taken the revision.
    #[test]
    fn a_handing_leader_waits_across_disconnect_until_target_rejoins() {
        let dir = tempfile::tempdir().unwrap();
        let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "model-rejoin".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 2,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: PathBuf::from("/bin/true"),
            }
        };

        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "old", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join)).unwrap()
        });
        let member = Daemon::start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
        let leader = leader_thread.join().unwrap();

        let (tx, rx) = std::sync::mpsc::channel();
        let send_thread = std::thread::spawn(move || {
            let outcome = leader.handover_send("new", 7, b"state".to_vec()).unwrap();
            let _ = tx.send(outcome);
            leader
        });

        // Target receives payload then crashes (drops connection without replying).
        let MemberEnded::Handover(incoming) = member.wait_member().unwrap() else {
            panic!("expected handover");
        };
        drop(incoming);

        // Must NOT resume on silence (`ResumeUnasked` forbidden).
        assert!(
            rx.recv_timeout(Duration::from_millis(250)).is_err(),
            "handing leader must not resume on disconnect/silence alone"
        );

        // Target restarts as member and rejoins without taking rev 7 -> leader resumes.
        let mut rejoined = Daemon::start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
        let outcome = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("leader should resume once target rejoined as member");
        assert!(
            matches!(outcome, HandoverOutcome::Refused(_)),
            "{outcome:?}"
        );

        let mut leader = send_thread.join().unwrap();
        rejoined.stop().unwrap();
        leader.stop().unwrap();
    }

    /// In a 3-node deployment (`old`, `new`, `third`), handing leadership from `old` to `new`
    /// redirects `third` to `new`'s join listener without stopping `third`'s running processes.
    #[test]
    fn a_third_node_redirects_to_the_new_leader_without_stopping_its_processes() {
        let dir = tempfile::tempdir().unwrap();
        let image = sleeper_image(dir.path());
        let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "model-three".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 3,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: image.clone(),
            }
        };

        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "old", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join)).unwrap()
        });
        let new_member = Daemon::start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
        let mut third_member = Daemon::start(mk_opts(2, "third", [127, 0, 0, 3]), None).unwrap();
        let mut leader = leader_thread.join().unwrap();

        let mut client = connect_client(leader.address().unwrap(), "model-three");
        let spawned = ask(
            &mut client,
            1,
            request::Kind::Spawn(proto::process::Spawn {
                host: "third".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 40,
                inherit: Vec::new(),
                launch: cpu_launch("third", 40, 1),
            }),
        );
        let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
            panic!("spawn on third failed: {spawned:?}");
        };
        assert!(pid_alive(spawned.pid));

        let (new_join, new_join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let new_join_str = new_join_ep.to_string();
        let new_dir = dir.path().to_owned();
        let new_thread = std::thread::spawn(move || {
            let MemberEnded::Handover(mut incoming) = new_member.wait_member().unwrap() else {
                panic!("expected handover on new");
            };
            let proc_listener = Daemon::bind_process_socket(
                &new_dir.join("new-proc.sock"),
                Some([127, 0, 0, 2].into()),
            )
            .unwrap();
            let proc_addr = proc_listener.endpoint().to_string();
            let promoted = Daemon::promote_from_member(
                "new".to_owned(),
                incoming.local,
                proc_listener,
                Some(new_join),
                lease::DEFAULT_NODE_LEASE,
                "model-three".to_owned(),
            )
            .unwrap();
            incoming
                .leader
                .deliver(&proto::process::FromMember {
                    kind: Some(proto::process::from_member::Kind::HandoverReply(
                        proto::process::HandoverReply {
                            revision: 9,
                            taken: true,
                            error: String::new(),
                            requests: "tcp://127.0.0.2:0".to_owned(),
                            process: proc_addr,
                            join: new_join_str,
                        },
                    )),
                })
                .unwrap();
            incoming
                .leader
                .deliver(&proto::process::FromMember {
                    kind: Some(proto::process::from_member::Kind::HandoverDone(
                        proto::process::HandoverDone { revision: 9 },
                    )),
                })
                .unwrap();
            promoted
        });

        let outcome = leader.handover_send("new", 9, b"three".to_vec()).unwrap();
        let HandoverOutcome::Taken { process, join, .. } = outcome else {
            panic!("expected Taken, got {outcome:?}");
        };
        leader
            .handover_finish("new", 9, join, vec!["new".to_owned(), "third".to_owned()])
            .unwrap();
        leader.stop().unwrap();
        let mut promoted = new_thread.join().unwrap();

        // Wait briefly for `third` to finish redirecting to `new`, verify its process kept the
        // exact same PID, then stop it through `new`.
        let mut new_client = connect_client(&process, "model-three");
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let nodes = ask(&mut new_client, 1, request::Kind::Nodes(NodesQuery {}));
            if let Some(reply::Kind::Nodes(known)) = nodes.kind
                && known.nodes.iter().any(|n| n.host == "third")
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "third node did not redirect to new leader"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            pid_alive(spawned.pid),
            "redirected third node must keep its supervised process alive"
        );
        let stopped = ask(
            &mut new_client,
            2,
            request::Kind::Stop(Stop {
                group: "engine".to_owned(),
                generation: Some(40),
            }),
        );
        assert!(stopped.error.is_empty(), "{stopped:?}");
        assert!(!pid_alive(spawned.pid));
        third_member.stop().unwrap();
        promoted.stop().unwrap();
    }

    #[test]
    fn member_exec_handoff_preserves_running_process_and_commits() {
        let dir = tempfile::tempdir().unwrap();
        let image = sleeper_image(dir.path());
        let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "exec-ok".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 2,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: image.clone(),
            }
        };
        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join_listener)).unwrap()
        });
        let member = Daemon::start(mk_opts(1, "member", [127, 0, 0, 2]), None).unwrap();
        let mut leader = leader_thread.join().unwrap();

        let leader_addr = leader.address().unwrap().to_owned();
        let mut client = connect_client(&leader_addr, "exec-ok");
        let spawned = ask(
            &mut client,
            1,
            request::Kind::Spawn(proto::process::Spawn {
                host: "member".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 50,
                launch: cpu_launch("member", 50, 50),
                ..Default::default()
            }),
        );
        let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
            panic!("spawn on member failed: {spawned:?}");
        };
        assert!(pid_alive(spawned.pid));

        let member_thread = std::thread::spawn(move || {
            let MemberEnded::Exec(incoming) = member.wait_member().unwrap() else {
                panic!("expected MemberEnded::Exec");
            };
            assert_eq!(incoming.request.image, "/opt/evoserve/next");
            assert_eq!(incoming.request.digest, "abc123");
            assert!(incoming.request.has_sysroot);
            assert_eq!(incoming.request.sysroot, "/opt/evoserve/sysroot");
            let id = incoming.request.id;
            // Exercise the full ServiceHandoff::Member serialize -> adopt round trip.
            let (handoff, fds) = incoming
                .state
                .hand_over()
                .map_err(|failure| failure.error)
                .unwrap();
            let mut adopted = MemberState::adopt("member".to_owned(), handoff, fds).unwrap();
            adopted.reply_member_exec(id, true, String::new()).unwrap();
            let member = Daemon::resume_member_state(adopted).unwrap();

            let MemberEnded::ExecCommit(state) = member.wait_member().unwrap() else {
                panic!("expected MemberEnded::ExecCommit");
            };
            Daemon::resume_member_state(*state).unwrap()
        });

        let outcome = leader
            .member_exec(
                "/opt/evoserve/next".to_owned(),
                "abc123".to_owned(),
                Some(Some("/opt/evoserve/sysroot".to_owned())),
            )
            .unwrap();
        assert_eq!(outcome.succeeded, vec!["member".to_owned()]);
        assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
        assert!(
            pid_alive(spawned.pid),
            "supervised engine on member must survive member exec handoff"
        );

        leader.member_exec_commit();
        let mut member = member_thread.join().unwrap();

        let stopped = ask(
            &mut client,
            2,
            request::Kind::Stop(Stop {
                group: "engine".to_owned(),
                generation: Some(50),
            }),
        );
        assert!(stopped.error.is_empty(), "{stopped:?}");
        assert!(!pid_alive(spawned.pid));
        member.stop().unwrap();
        leader.stop().unwrap();
    }

    #[test]
    fn member_exec_partial_failure_rolls_back_upgraded_member() {
        let dir = tempfile::tempdir().unwrap();
        let image = sleeper_image(dir.path());
        let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "exec-rb".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 3,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: image.clone(),
            }
        };
        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join_listener)).unwrap()
        });
        let m1 = Daemon::start(mk_opts(1, "m1", [127, 0, 0, 2]), None).unwrap();
        let m2 = Daemon::start(mk_opts(2, "m2", [127, 0, 0, 3]), None).unwrap();
        let mut leader = leader_thread.join().unwrap();

        let leader_addr = leader.address().unwrap().to_owned();
        let mut client = connect_client(&leader_addr, "exec-rb");
        let s1 = ask(
            &mut client,
            1,
            request::Kind::Spawn(proto::process::Spawn {
                host: "m1".to_owned(),
                group: "engine".to_owned(),
                rank: 0,
                generation: 60,
                launch: cpu_launch("m1", 60, 60),
                ..Default::default()
            }),
        );
        let Some(reply::Kind::Spawned(s1)) = s1.kind else {
            panic!("spawn on m1 failed: {s1:?}");
        };

        let m1_thread = std::thread::spawn(move || {
            let MemberEnded::Exec(mut incoming) = m1.wait_member().unwrap() else {
                panic!("m1 expected MemberEnded::Exec");
            };
            incoming
                .state
                .reply_member_exec(incoming.request.id, true, String::new())
                .unwrap();
            let m1 = Daemon::resume_member_state(incoming.state).unwrap();

            let MemberEnded::ExecRollback { id, mut state } = m1.wait_member().unwrap() else {
                panic!("m1 expected MemberEnded::ExecRollback");
            };
            state.reply_member_exec(id, true, String::new()).unwrap();
            Daemon::resume_member_state(*state).unwrap()
        });
        let m2_thread = std::thread::spawn(move || {
            let MemberEnded::Exec(mut incoming) = m2.wait_member().unwrap() else {
                panic!("m2 expected MemberEnded::Exec");
            };
            incoming
                .state
                .reply_member_exec(
                    incoming.request.id,
                    false,
                    "opening /missing/evoserve: ENOENT".to_owned(),
                )
                .unwrap();
            Daemon::resume_member_state(incoming.state).unwrap()
        });

        let outcome = leader
            .member_exec("/missing/evoserve".to_owned(), "deadbeef".to_owned(), None)
            .unwrap();
        assert_eq!(outcome.succeeded, vec!["m1".to_owned()]);
        assert_eq!(
            outcome.errors,
            vec![(
                "m2".to_owned(),
                "opening /missing/evoserve: ENOENT".to_owned()
            )]
        );

        let rb = leader
            .member_exec_rollback(Some(outcome.succeeded))
            .unwrap();
        assert_eq!(rb.succeeded, vec!["m1".to_owned()]);
        assert!(rb.errors.is_empty(), "{:?}", rb.errors);

        let mut m1 = m1_thread.join().unwrap();
        let mut m2 = m2_thread.join().unwrap();
        assert!(
            pid_alive(s1.pid),
            "m1 supervised process must survive partial failure and rollback"
        );
        m1.stop().unwrap();
        m2.stop().unwrap();
        leader.stop().unwrap();
    }

    #[test]
    fn member_disconnect_during_exec_fails_without_hanging() {
        let dir = tempfile::tempdir().unwrap();
        let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
            let runtime_dir = dir.path().join(host);
            std::fs::create_dir_all(&runtime_dir).unwrap();
            DaemonOptions {
                deployment: "exec-lost".to_owned(),
                runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
                gpus: dir.path().join(format!("{host}.gpus")),
                nnodes: 2,
                node_rank: rank,
                host: host.to_owned(),
                address: Some(ip.into()),
                dist_init_addr: Some(join_ep.clone()),
                socket: dir.path().join(format!("{host}.sock")),
                join_timeout: JOIN_TIMEOUT,
                join_wait: JOIN_WAIT,
                node_lease: lease::DEFAULT_NODE_LEASE,
                storage: storage::Settings::default(),
                image: PathBuf::from("/bin/true"),
            }
        };
        let leader_thread = std::thread::spawn({
            let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
            move || Daemon::start(opts, Some(join_listener)).unwrap()
        });
        let member = Daemon::start(mk_opts(1, "member", [127, 0, 0, 2]), None).unwrap();
        let mut leader = leader_thread.join().unwrap();

        let member_thread = std::thread::spawn(move || {
            let MemberEnded::Exec(incoming) = member.wait_member().unwrap() else {
                panic!("expected MemberEnded::Exec");
            };
            drop(incoming);
        });

        let outcome = leader
            .member_exec("/bin/true".to_owned(), String::new(), None)
            .unwrap();
        member_thread.join().unwrap();
        assert!(outcome.succeeded.is_empty());
        assert_eq!(outcome.errors.len(), 1);
        assert_eq!(outcome.errors[0].0, "member");
        assert!(
            outcome.errors[0].1.contains("disconnected"),
            "{}",
            outcome.errors[0].1
        );
        leader.stop().unwrap();
    }
}
