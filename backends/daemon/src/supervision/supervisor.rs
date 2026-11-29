//! The processes a daemon starts on its node and supervises.
//!
//! A node's processes are engines: a spawn (`Spawn`) carries an engine's launch, and the node runs
//! it as the `engine` command of the daemon's own image (`proto::ENGINE_COMMAND`), with the launch
//! inherited and its lifeline, so every engine a daemon starts is of the daemon's build. Each
//! becomes a child of the daemon's service thread and leads a session (and so a process group) of
//! its own: the Storage Server's shoot-down of a previous writer ends the processes it started and
//! never the daemon, and every process the engine starts stays in the engine's session, but for
//! the toolchain children it runs (compile jobs, cargo): each of those is held by a reaper that
//! leads a session of its own and ends every process of the child once the engine ends
//! (`compile::child`), so ending the engine's session never ends the reaper before the processes
//! it holds. The daemon reports each exit to the asker of its launch. A process writes its own
//! log, to the standard error it inherits from the daemon; how it
//! ended travels as its exit status, a failure it observed as its report on the process interface,
//! and the error it ended with as its exit reason: every process inherits an exit reason file of
//! its own (`service::exit_reason`), which the daemon reads when it reaps the process and carries
//! in its exit report, so a process that fails before it can report anything (an engine that
//! cannot read its launch) still says why. Every process also inherits a shared memory file of its
//! own (`service::shared_memory`), where it states the NCCL files of `/dev/shm` it maps; once the
//! daemon reaped it, it removes each of them that no process maps any longer, so an engine that
//! ended without destroying its communicators (killed, crashed, or ended at once) leaves none.
//!
//! The session is the unit a process ends as. A process ends when the daemon stops it, when the
//! connection that asked for it closes, or by itself; in every case the daemon reports its exit
//! only once nothing of its session still runs (a member that exited and waits for its own
//! parent, perhaps outside the session, to reap it no longer counts: `service::session::members`):
//! it sends the session's groups `SIGTERM`, then `SIGKILL` after [`TERMINATE_GRACE`] or as soon as
//! the engine itself exited, and reaps the engine, whose unreaped process keeps its id (and with it
//! the session's) from being reused, only once no other process of the session runs. None of this blocks: the service thread observes
//! the engine's exit through its pidfd and looks at its session again every [`ENDING_POLL`]. A
//! stop is replied to once every process it ended was reaped, naming each (`Stopped::exited`), or
//! after [`STOP_BOUND`] with the ones still alive named in its error: a process in uninterruptible
//! sleep (a GPU driver hang) stays supervised and unreported, and its exit is reported whenever it
//! comes.
//!
//! A process ends with its daemon through its lifeline: a pipe whose write
//! end the daemon holds and whose read end every process inherits, at the
//! descriptor the last option of its command line names
//! (`proto::LIFELINE_OPTION`). The engine exits once it reads the pipe's end,
//! which the kernel delivers when the last write end closed, however the
//! daemon ended. An exec hands the processes, those ending among them,
//! and the write end with them, to the daemon's next image
//! (`Supervisor::hand_over`), which supervises them from then on through
//! their pidfds (`Supervisor::adopt`): the pipe stays open across it, so no
//! process ends. Each process's exit reason and shared memory files go with it.
//!
//! An engine starts from its launch, which the spawn carries (`Spawn::launch`): the daemon of the
//! node it runs on claims the GPUs it names and passes it as a sealed memfd
//! (`crate::engine::launch`), so the leader starts an engine on any node of the deployment the
//! same way. The supervisor releases a GPU once no process it supervises runs on it and no epoch
//! of the deployment keeps storage on it (`super::gpus`): it looks again whenever a process was
//! reaped, a spawn failed, or a claim of the deployment's storage on the node retired epochs or
//! ended scopes (`Supervisor::storage_claimed`).
//!
//! A worker group's first rank serves the group's collective store. The
//! daemon of that rank's node binds the store's socket when the engine
//! reserves it (`Reserve`) and holds it until it spawns the rank, which
//! inherits it, so no other process takes the port in between.
//!
//! Every process is keyed by the engine connection that started it and by
//! its group, rank and launch generation: two engines of one deployment (the
//! serving epoch's and its successor's) name the same groups, and a
//! group's standby ranks run beside its serving ones under a later
//! generation. A `Stop` ends one group of one engine, every generation of
//! it; an engine whose connection closes takes its remaining processes with
//! it.
//!
//! Only a process's parent reaps it, and the exec keeps the daemon's pid: every process the
//! daemon supervises is its child whichever image spawned it, and the image that runs reaps it
//! through its pidfd (`waitid(P_PIDFD)`) and reads its exit status.

use proto::process::{Exit, Reserve, Reserved, Spawn};
use std::collections::{BTreeSet, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, ExitStatus};
use std::time::{Duration, Instant};

/// How long the processes of an ending session have after `SIGTERM` to end in order (an engine
/// closes its workers and destroys its NCCL communicators, releasing `/dev/shm/nccl-*` segments)
/// before the session is sent `SIGKILL`.
pub(crate) const TERMINATE_GRACE: Duration = Duration::from_secs(10);

/// How long a stop waits for the processes it ended before it is replied to without them: past
/// the grace, `SIGKILL` has gone to their sessions, so a process still there is one the kernel
/// cannot end now (uninterruptible sleep).
pub(crate) const STOP_BOUND: Duration = Duration::from_secs(30);

/// How often the service looks again at a session that is ending: an engine's exit wakes the
/// service through its pidfd, while the rest of its session is found gone by looking.
pub(crate) const ENDING_POLL: Duration = Duration::from_millis(50);

/// Whom a request of the process interface is served for (`proto::process::Owner`): the engine
/// of a number, which owns the processes it starts and claims as itself, or the deployment's head
/// (the updater and the daemon's own clients of the socket), which owns the engines it launches
/// and claims on the epoch's behalf.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(crate) enum Owner {
    Engine(u64),
    Head,
}

impl Owner {
    /// The claimant a claim served for this owner is made as.
    pub(crate) fn claimant(self) -> storage::Claimant {
        match self {
            Self::Engine(engine) => storage::Claimant::Engine(engine),
            Self::Head => storage::Claimant::Head,
        }
    }
}

impl From<Owner> for proto::process::Owner {
    fn from(owner: Owner) -> Self {
        use proto::process::owner::Owner as Wire;
        Self {
            owner: Some(match owner {
                Owner::Engine(engine) => Wire::Engine(engine),
                Owner::Head => Wire::Head(proto::process::Head {}),
            }),
        }
    }
}

impl TryFrom<Option<proto::process::Owner>> for Owner {
    type Error = String;

    fn try_from(owner: Option<proto::process::Owner>) -> Result<Self, String> {
        use proto::process::owner::Owner as Wire;
        match owner.and_then(|owner| owner.owner) {
            Some(Wire::Engine(engine)) => Ok(Self::Engine(engine)),
            Some(Wire::Head(_)) => Ok(Self::Head),
            None => Err("a forwarded request states no owner".to_owned()),
        }
    }
}

/// Who asked for a launch or any other request: a connection of the leader's process socket, by
/// the identity the leader's service gives it, or the leader's updater, which asks over no
/// connection. A reply goes back to it, and so does the exit report of a launch it asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(crate) enum Asker {
    Connection(u64),
    Updater,
}

impl Asker {
    /// The asker of a forwarded request's `connection` field.
    pub(crate) fn of_wire(connection: Option<u64>) -> Self {
        connection.map_or(Self::Updater, Self::Connection)
    }

    /// This asker as a forwarded request's `connection` field.
    pub(crate) fn wire(self) -> Option<u64> {
        match self {
            Self::Connection(connection) => Some(connection),
            Self::Updater => None,
        }
    }
}

/// A supervised process: the owner it was started for, who asked for it, its worker group, its
/// rank and the generation of the group's launch. The asker is the launch's own: every client of
/// the socket shares the deployment's head as owner, and two of them may name one group and rank,
/// as two engines do during an epoch change. Its exit report goes to that asker, and it ends with
/// that asker's connection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct Key {
    owner: Owner,
    asker: Asker,
    group: String,
    rank: u32,
    generation: u64,
}

impl Key {
    /// The evidence of the end of the process of this key on `host`, which this daemon reaped
    /// with `status`, having stated `reason` of its end, with the asker of its launch.
    fn reaped(self, host: &str, status: ExitStatus, reason: String) -> (Asker, Reaped) {
        let Self {
            asker,
            group,
            rank,
            generation,
            ..
        } = self;
        let exit = Exit {
            host: host.to_owned(),
            group,
            rank,
            generation,
            status: status.to_string(),
            reason,
        };
        (asker, Reaped { exit })
    }
}

// NAME-PENDING: Reaped
/// The evidence that a supervised process ended: its exit status, as the daemon that supervises
/// it read it from `waitid` when it reaped it, with the process's launch and the reason the
/// process stated. Only the supervisor makes one ([`Supervisor::exits`]); a member daemon's
/// report of the one it made is carried to the leader as it made it ([`Reaped::relayed`]). It
/// is the one input that ends a process for the updater: no timeout, closed connection or stop
/// that failed makes one.
///
/// Nothing outside the supervisor can make one: its field is private and it has no public
/// constructor.
///
/// ```compile_fail,E0451
/// let exit = proto::process::Exit::default();
/// let _forged = daemon::supervision::Reaped { exit };
/// ```
///
/// What is made of one is read through [`Reaped::exit`]:
///
/// ```
/// fn launch(reaped: &daemon::supervision::Reaped) -> u64 {
///     reaped.exit().generation
/// }
/// # let _ = launch;
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reaped {
    exit: Exit,
}

impl Reaped {
    /// The exit report: the process's node, group, rank and launch generation, its exit status
    /// and the reason it stated.
    pub fn exit(&self) -> &Exit {
        &self.exit
    }

    /// The exit report, for its wire.
    pub(crate) fn into_exit(self) -> Exit {
        self.exit
    }

    /// The evidence a member daemon made of a process it reaped, as its report carries it to
    /// the leader's service.
    pub(super) fn relayed(exit: Exit) -> Self {
        Self { exit }
    }

    /// Evidence a test's stand-in for the supervision states.
    #[cfg(test)]
    pub(crate) fn stated(exit: Exit) -> Self {
        Self { exit }
    }
}

/// A listening socket held for a group until a process inherits it.
struct Reservation {
    owner: Owner,
    group: String,
    listener: TcpListener,
}

/// The processes of one node.
pub(crate) struct Supervisor {
    /// This node's name in the deployment, its entry of `hosts`, which every exit names.
    host: String,
    /// The deployment's claims of the node's GPUs, which every engine's devices are claimed in
    /// before it starts, and released in once nothing of the deployment uses them.
    gpus: super::gpus::Gpus,
    /// The executable image every engine runs as its `engine` command: the running `evoserve`'s
    /// own ([`super::RUNNING_IMAGE`]) in a daemon, so the engines it starts run the build it runs.
    image: PathBuf,
    /// The pipe every process inherits the read end of.
    lifeline: Lifeline,
    /// The processes that run, none of which the daemon is ending or saw exit.
    children: HashMap<Key, Child>,
    /// The processes the daemon is ending or saw exit, until nothing of their sessions remains:
    /// each is reported then ([`Supervisor::exits`]).
    ending: Vec<Ending>,
    /// The stops not replied to yet, each until every process it ended was reaped or
    /// [`STOP_BOUND`] passed.
    stopping: Vec<Stopping>,
    /// The replies of the stops that ended, each with the asker of the stop, which
    /// [`Supervisor::stopped`] hands the service.
    stopped: Vec<(Asker, proto::process::Reply)>,
    reservations: HashMap<u64, Reservation>,
    next_reservation: u64,
}

/// A process the daemon is ending, or one it saw exit, while its session is not empty.
struct Ending {
    key: Key,
    child: Child,
    /// Whom its exit is reported to: the asker of the stop that ended it, else the asker of its
    /// launch.
    report: Asker,
    /// What its exit report states as the reason of its end: the daemon's (empty for a stop,
    /// whose end is the stop's, whatever the process stated), or `None` for the reason the
    /// process stated itself.
    reason: Option<String>,
    /// When `SIGTERM` went to its session; `None` for a process that exited by itself or was
    /// handed over ending, whose session is sent `SIGKILL` at once.
    terminated: Option<Instant>,
    /// Whether `SIGKILL` went to its session.
    killed: bool,
    /// Whether the process itself exited (its pidfd turned readable); it is reaped once the rest
    /// of its session is gone.
    exited: bool,
}

/// A stop not replied to yet: its asker and request, the processes it ended that were not reaped
/// yet, the launch generations of those that were, and when it is replied to regardless.
struct Stopping {
    asker: Asker,
    request: u64,
    keys: Vec<Key>,
    exited: Vec<u64>,
    deadline: Instant,
}

/// A daemon's lifeline: both ends of the pipe, close-on-exec in the
/// daemon; a spawn makes the read end its process's.
struct Lifeline {
    read: OwnedFd,
    write: OwnedFd,
}

impl Lifeline {
    fn new() -> std::io::Result<Self> {
        let mut ends = [0; 2];
        // SAFETY: pipe2 fills the two descriptors it creates.
        if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: pipe2 returned two new descriptors this daemon owns.
        Ok(unsafe {
            Self {
                read: OwnedFd::from_raw_fd(ends[0]),
                write: OwnedFd::from_raw_fd(ends[1]),
            }
        })
    }
}

impl Supervisor {
    /// The supervisor of the processes on host `host`, claiming the GPUs its engines run on in
    /// `gpus` and running each engine as the `engine` command of `image`.
    ///
    /// # Errors
    ///
    /// Fails when the lifeline's pipe cannot be created.
    pub(crate) fn new(
        host: String,
        gpus: super::gpus::Gpus,
        image: PathBuf,
    ) -> std::io::Result<Self> {
        Ok(Self {
            host,
            gpus,
            image,
            lifeline: Lifeline::new()?,
            children: HashMap::new(),
            ending: Vec::new(),
            stopping: Vec::new(),
            stopped: Vec::new(),
            reservations: HashMap::new(),
            next_reservation: 1,
        })
    }

    /// This node's name in the deployment, which every exit names.
    pub(crate) fn host(&self) -> &str {
        &self.host
    }

    /// The process id of a running supervised process by group, rank, and launch generation.
    pub(crate) fn pid_of(&self, group: &str, rank: u32, generation: u64) -> Option<u32> {
        self.children
            .iter()
            .find(|(key, _)| key.group == group && key.rank == rank && key.generation == generation)
            .map(|(_, child)| child.pid)
    }

    /// Rebinds every locally supervised child's asker to [`Asker::Updater`] when this member
    /// daemon promotes to leader (the old leader's connection ids no longer exist here).
    pub(crate) fn rebind_to_updater(&mut self) {
        let children: Vec<(Key, Child)> = self.children.drain().collect();
        for (mut key, child) in children {
            key.asker = Asker::Updater;
            self.children.insert(key, child);
        }
        for ending in &mut self.ending {
            ending.key.asker = Asker::Updater;
            ending.report = Asker::Updater;
        }
    }

    /// Whether any held GPU came from an older daemon image without a retention record.
    pub(crate) fn has_unaccounted_gpus(&self) -> bool {
        self.gpus.has_unaccounted()
    }

    /// Reconstructs per-process GPU sets and epoch retention records from `launches` (the adopted
    /// replicas' launches) after adopting from an older image that predates per-GPU release,
    /// cross-checked against `retained_epochs` from the local Storage Server.
    pub(crate) fn reconstruct_adopted(
        &mut self,
        launches: &[proto::config::EngineArgs],
        retained_epochs: Option<&BTreeSet<u64>>,
    ) {
        if !self.gpus.has_unaccounted() {
            return;
        }
        let mut placements = Vec::new();
        for launch in launches {
            let local_child = self
                .children
                .keys()
                .any(|key| key.generation == launch.engine)
                || self
                    .ending
                    .iter()
                    .any(|ending| ending.key.generation == launch.engine);
            if !local_child && launch.host != self.host {
                continue;
            }
            let Ok(placement) = Placement::of(launch) else {
                continue;
            };
            let gpu_set: BTreeSet<u32> = placement.gpus.iter().copied().collect();
            for (key, child) in &mut self.children {
                if key.generation == launch.engine {
                    child.gpus = gpu_set.clone();
                }
            }
            for ending in &mut self.ending {
                if ending.key.generation == launch.engine {
                    ending.child.gpus = gpu_set.clone();
                }
            }
            placements.push((
                placement.epoch,
                storage::Claimant::Head,
                placement.ranks.clone(),
            ));
            placements.push((
                placement.epoch,
                storage::Claimant::Engine(launch.engine),
                placement.ranks,
            ));
        }
        self.gpus.reconstruct(placements, retained_epochs);
        self.release_unused_gpus();
    }

    /// The launch the engine `spawn` starts reads ([`crate::engine::launch::memfd`]), once the
    /// GPUs it names are claimed for the deployment, and where it places the deployment on the
    /// node ([`Placement`]).
    fn main_process(&mut self, spawn: &Spawn) -> Result<(OwnedFd, Placement), String> {
        let launch: proto::config::EngineArgs =
            serde_json::from_slice(&spawn.launch).map_err(|error| {
                format!("reading the launch of engine {}: {error}", spawn.generation)
            })?;
        let placement = Placement::of(&launch)
            .map_err(|error| format!("placing engine {}: {error}", spawn.generation))?;
        // The engine's GPUs are the deployment's before it starts: a GPU of another deployment
        // refuses the spawn, naming that deployment.
        self.gpus.claim(&placement.gpus).map_err(|refusal| {
            format!(
                "claiming the GPUs of engine {}: {refusal}",
                spawn.generation
            )
        })?;
        let launch = crate::engine::launch::memfd(&launch).map_err(|error| {
            format!("writing the launch of engine {}: {error}", spawn.generation)
        })?;
        Ok((launch, placement))
    }

    /// Releases the GPUs the deployment no longer uses on this node
    /// ([`super::gpus::Gpus::release`]): those no process this daemon supervises runs on, the
    /// ending ones included, and no epoch keeps storage on. Called whenever either may have
    /// ended: a process reaped, a claim of the deployment's storage taken, a spawn that failed
    /// after it claimed.
    fn release_unused_gpus(&mut self) {
        let running: BTreeSet<u32> = self
            .children
            .values()
            .chain(self.ending.iter().map(|ending| &ending.child))
            .flat_map(|child| child.gpus.iter().copied())
            .collect();
        self.gpus.release(&running);
    }

    /// Records a claim of the deployment's storage at this node's Storage Server that the server
    /// took, made for `claimant`: the GPUs of the epochs and scopes whose storage it ended are
    /// released once no process of the deployment runs on them either.
    pub(crate) fn storage_claimed(
        &mut self,
        claimant: storage::Claimant,
        claim: &proto::process::Claim,
    ) {
        let scopes: Vec<super::gpus::Scope> = claim.scopes.iter().map(Into::into).collect();
        let release: Vec<super::gpus::Scope> = claim.release.iter().map(Into::into).collect();
        self.gpus.claimed(super::gpus::StorageClaim {
            claimant,
            epoch: claim.epoch,
            scopes: &scopes,
            retire: &claim.retire,
            release: &release,
        });
        self.release_unused_gpus();
    }

    /// Starts the process of `spawn`, once the GPUs its launch names are claimed, and returns it
    /// with where its launch places the deployment ([`Supervisor::spawn`]).
    ///
    /// # Errors
    ///
    /// Fails when the launch cannot be read or placed, a GPU of it is another deployment's, or
    /// the process cannot be started; the GPUs it claimed stay held until the caller releases
    /// the unused ones.
    fn start(&mut self, spawn: &Spawn) -> Result<(Child, Placement), String> {
        // The process runs as the `engine` command of this daemon's image, with the launch
        // inherited, at this daemon's log level, and with its lifeline last on its command line.
        // It inherits an exit reason file and a shared memory file of its own, which this daemon
        // keeps to read when it reaps the process.
        let (launch, placement) = self.main_process(spawn)?;
        let reason = ::service::exit_reason::create()
            .map_err(|error| format!("creating the process's exit reason file: {error}"))?;
        let shared = ::service::shared_memory::create()
            .map_err(|error| format!("creating the process's shared memory file: {error}"))?;
        let mut command = Command::new(&self.image);
        command.arg(proto::ENGINE_COMMAND);
        command.envs(proto::ENGINE_RUNTIME_ENV);
        crate::engine::launch::inherit(&mut command, launch);
        ::service::exit_reason::inherit(&mut command, &reason);
        ::service::shared_memory::inherit(&mut command, &shared);
        command.args(::service::logging::arguments());
        inherit_lifeline(&mut command, &self.lifeline.read);
        // A worker leads a session, and so a process group, of its own, with every process it
        // starts: the Storage Server shoots down a previous writer by its group, which ends the
        // children that may have inherited its device descriptors, and never the daemon; and the
        // daemon ends the worker as its session, and the toolchain children the worker runs end
        // with it through their reapers' lifelines (`compile::child`).
        lead_session(&mut command);
        for reservation in &spawn.inherit {
            if let Some(held) = self.reservations.remove(reservation) {
                inherit_listener(&mut command, held.listener);
            }
        }

        let records = Records {
            reason: Some(reason),
            shared: Some(shared),
        };
        let child = Child::spawn(&mut command, records)
            .map_err(|error| format!("spawning {}: {error}", self.image.display()))?;
        Ok((child, placement))
    }

    /// Starts the process `spawn` describes for `owner`, as `asker` asked, as a child of this
    /// thread, and returns its process id.
    ///
    /// # Errors
    ///
    /// Fails when a reservation to inherit is not this owner's, or the
    /// process cannot be started.
    pub(crate) fn spawn(
        &mut self,
        owner: Owner,
        asker: Asker,
        spawn: &Spawn,
    ) -> Result<u32, String> {
        let key = Key {
            owner,
            asker,
            group: spawn.group.clone(),
            rank: spawn.rank,
            generation: spawn.generation,
        };

        // Every reservation is checked before any is taken, so a refused
        // spawn leaves the group's reservations held.
        if let Some(reservation) = spawn.inherit.iter().find(|reservation| {
            !self
                .reservations
                .get(reservation)
                .is_some_and(|held| held.owner == owner && held.group == spawn.group)
        }) {
            // The refusal names which of the three cases this is: the reservation is gone, it
            // names another group, or it is another owner's.
            return Err(match self.reservations.get(reservation) {
                None => format!("this node holds no reservation {reservation}"),
                Some(held) if held.owner != owner => format!(
                    "reservation {reservation} is {:?}'s, not {owner:?}'s",
                    held.owner
                ),
                Some(held) => format!(
                    "reservation {reservation} is worker group {}'s, not {}'s",
                    held.group, spawn.group
                ),
            });
        }

        // A spawn that fails once it claimed GPUs leaves them to the next release: no process of
        // it runs there, and no epoch keeps storage there through it.
        let (mut child, placement) = match self.start(spawn) {
            Ok(started) => started,
            Err(error) => {
                self.release_unused_gpus();
                return Err(error);
            }
        };
        child.gpus = placement.gpus.into_iter().collect();
        self.gpus.place(placement.epoch, placement.ranks);
        let pid = child.id();
        tracing::info!(group = %spawn.group, rank = spawn.rank, generation = spawn.generation, pid, "started a process");
        if let Some(previous) = self.children.insert(key.clone(), child) {
            // A spawn repeated for one launch replaces its process, whose session is killed and
            // whose exit is reported once nothing of it remains.
            signal_session(previous.id(), libc::SIGKILL);
            self.ending.push(Ending {
                key,
                child: previous,
                report: asker,
                reason: Some("a repeated spawn of its launch replaced it".to_owned()),
                terminated: None,
                killed: true,
                exited: false,
            });
        }
        Ok(pid)
    }

    /// Binds a listening socket for `owner`'s group and holds it until a
    /// spawn of the group inherits it. `address` is this node's address
    /// other nodes reach, which a routable reservation names.
    ///
    /// # Errors
    ///
    /// Fails when no port can be bound.
    pub(crate) fn reserve(
        &mut self,
        owner: Owner,
        reserve: &Reserve,
        address: Option<IpAddr>,
    ) -> Result<Reserved, String> {
        // A loopback address reaches only this node, so a socket other nodes
        // connect to binds every interface and is named by this node's
        // routable address rather than by the wildcard.
        let (bind, advertise) = match (reserve.routable, address) {
            (true, Some(address)) => (Ipv4Addr::UNSPECIFIED, address),
            _ => (Ipv4Addr::LOCALHOST, IpAddr::V4(Ipv4Addr::LOCALHOST)),
        };
        let listener = TcpListener::bind(SocketAddr::from((bind, 0)))
            .map_err(|error| format!("reserving a port: {error}"))?;
        let port = listener
            .local_addr()
            .map_err(|error| format!("reading a reserved port: {error}"))?
            .port();
        let reservation = self.next_reservation;
        self.next_reservation += 1;
        // The process that inherits the socket finds it at this number.
        let descriptor = listener.as_raw_fd();
        tracing::debug!(
            reservation,
            ?owner,
            group = ?reserve.group,
            "a node reserved a socket"
        );
        self.reservations.insert(
            reservation,
            Reservation {
                owner,
                group: reserve.group.clone(),
                listener,
            },
        );
        Ok(Reserved {
            reservation,
            address: SocketAddr::new(advertise, port).to_string(),
            descriptor,
        })
    }

    /// Stops every process of `owner`'s `group`, of launch generation `generation` when one is
    /// named, as request `request` of `asker` asked: each process's session is sent `SIGTERM`,
    /// and `SIGKILL` once [`TERMINATE_GRACE`] passed, and the stop is replied to
    /// ([`Supervisor::stopped`]) once every one of them was reaped, or after [`STOP_BOUND`]; each
    /// exit is reported to `asker` with the next [`Supervisor::exits`]. A stop of the whole group
    /// also closes its reservations, ahead of its next launch.
    pub(crate) fn stop(
        &mut self,
        owner: Owner,
        asker: Asker,
        (group, generation): (&str, Option<u64>),
        request: u64,
    ) {
        let matches = |key: &Key| {
            key.owner == owner
                && key.group == group
                && generation.is_none_or(|generation| key.generation == generation)
        };
        let now = Instant::now();
        let mut keys: Vec<Key> = self
            .children
            .keys()
            .filter(|key| matches(key))
            .cloned()
            .collect();
        for key in &keys {
            if let Some(child) = self.children.remove(key) {
                // A stopped process's end is the stop's, whatever it states.
                self.end(key.clone(), child, asker, Some(String::new()), now);
            }
        }
        // A process that was ending already ends with this stop too: its reaping replies to it.
        let already: Vec<Key> = self
            .ending
            .iter()
            .filter(|ending| matches(&ending.key) && !keys.contains(&ending.key))
            .map(|ending| ending.key.clone())
            .collect();
        keys.extend(already);
        self.stopping.push(Stopping {
            asker,
            request,
            keys,
            exited: Vec::new(),
            deadline: now + STOP_BOUND,
        });
        // A group's reservations serve every launch of it; they end with the group.
        if generation.is_none() {
            self.reservations
                .retain(|_, held| held.owner != owner || held.group != group);
        }
        self.settle_stops(now);
    }

    /// Ends what a connection that closed leaves: every process it asked for, and, when it was
    /// `engine`'s process link, every process and reservation that engine owns. Each exit is
    /// reported, with the next [`Supervisor::exits`], to the asker of its launch: the updater
    /// reads every exit the node reports.
    pub(crate) fn release(&mut self, connection: u64, engine: Option<u64>) {
        let owner = engine.map(Owner::Engine);
        let ended: Vec<Key> = self
            .children
            .keys()
            .filter(|key| key.asker == Asker::Connection(connection) || Some(key.owner) == owner)
            .cloned()
            .collect();
        let now = Instant::now();
        for key in ended {
            if let Some(child) = self.children.remove(&key) {
                let reason = if Some(key.owner) == owner {
                    "the process link of the engine that owns it closed"
                } else {
                    "the connection that asked for its launch closed"
                };
                let asker = key.asker;
                self.end(key, child, asker, Some(reason.to_owned()), now);
            }
        }
        if let Some(owner) = owner {
            self.reservations.retain(|_, held| held.owner != owner);
        }
    }

    /// Ends every process this daemon supervises, as the daemon ends: each session is sent
    /// `SIGTERM`, then `SIGKILL` after [`TERMINATE_GRACE`], and this returns once every process
    /// was reaped, or after [`STOP_BOUND`] with the ones the kernel cannot end left behind. It
    /// reports nothing: no one reads the exits.
    pub(crate) fn terminate_all(&mut self) {
        let now = Instant::now();
        let all: Vec<Key> = self.children.keys().cloned().collect();
        for key in all {
            if let Some(child) = self.children.remove(&key) {
                let asker = key.asker;
                self.end(key, child, asker, Some(String::new()), now);
            }
        }
        self.reservations.clear();
        let deadline = now + STOP_BOUND;
        while !self.ending.is_empty() && Instant::now() < deadline {
            let _ = self.exits();
            if !self.ending.is_empty() {
                std::thread::sleep(ENDING_POLL);
            }
        }
        if !self.ending.is_empty() {
            tracing::warn!(
                processes = self.ending.len(),
                "processes did not end within the bound as their daemon ended"
            );
        }
        // A process that exited but stays unreaped, its session held by a member that does not
        // end, still leaves the NCCL files it stated to no one once this daemon is gone: they are
        // removed now, each only while no process maps it.
        for ending in &mut self.ending {
            if ending.child.has_exited().unwrap_or(false) {
                let removed = ending.child.release_shared_memory();
                if !removed.is_empty() {
                    tracing::info!(
                        group = %ending.key.group,
                        rank = ending.key.rank,
                        ?removed,
                        "removed the NCCL shared memory of a process left unreaped"
                    );
                }
            }
        }
    }

    /// Starts ending `child`, the process of `key`, at `now`: its session is sent `SIGTERM`, and
    /// its exit is reported to `report` with `reason` ([`Ending::reason`]).
    fn end(&mut self, key: Key, child: Child, report: Asker, reason: Option<String>, now: Instant) {
        signal_session(child.id(), libc::SIGTERM);
        self.ending.push(Ending {
            key,
            child,
            report,
            reason,
            terminated: Some(now),
            killed: false,
            exited: false,
        });
    }

    /// Returns, with the asker each goes to, the evidence of the end ([`Reaped`]) of every
    /// process that ended since the last call and of whose session nothing remains, which is
    /// supervised no longer; advances the sessions that are ending meanwhile and settles the
    /// stops they end. Never blocks.
    pub(crate) fn exits(&mut self) -> Vec<(Asker, Reaped)> {
        let now = Instant::now();
        // A process that exited by itself ends its session with it: whatever it started is killed.
        let exited: Vec<Key> = self
            .children
            .iter_mut()
            .filter_map(|(key, child)| child_exited(child, key).then(|| key.clone()))
            .collect();
        for key in exited {
            if let Some(child) = self.children.remove(&key) {
                signal_session(child.id(), libc::SIGKILL);
                let asker = key.asker;
                self.ending.push(Ending {
                    key,
                    child,
                    report: asker,
                    reason: None,
                    terminated: None,
                    killed: true,
                    exited: true,
                });
            }
        }

        let mut reported = Vec::new();
        let mut index = 0;
        while index < self.ending.len() {
            let ending = &mut self.ending[index];
            if !ending.exited {
                ending.exited = child_exited(&mut ending.child, &ending.key);
            }
            let grace_over = ending
                .terminated
                .is_none_or(|terminated| now.duration_since(terminated) >= TERMINATE_GRACE);
            if !ending.killed && (ending.exited || grace_over) {
                if !ending.exited {
                    tracing::warn!(
                        group = %ending.key.group,
                        rank = ending.key.rank,
                        pid = ending.child.id(),
                        "a process did not end after SIGTERM; its session is sent SIGKILL"
                    );
                }
                signal_session(ending.child.id(), libc::SIGKILL);
                ending.killed = true;
            }
            // The process stays unreaped, and its id with it, until nothing of its session
            // remains: the session's id names no other process meanwhile.
            if !ending.exited || session_lives(ending.child.id()) {
                index += 1;
                continue;
            }
            // Its end is reported with the status its reaping reads, and with nothing else: a
            // process whose reaping fails stays supervised, and is reaped again next time.
            let status = match ending.child.reap() {
                Ok(status) => status,
                Err(error) => {
                    tracing::warn!(
                        group = %ending.key.group,
                        rank = ending.key.rank,
                        pid = ending.child.id(),
                        %error,
                        "an exited process could not be reaped; it stays supervised"
                    );
                    index += 1;
                    continue;
                }
            };
            let mut ending = self.ending.swap_remove(index);
            let reason = ending
                .reason
                .take()
                .unwrap_or_else(|| ending.child.reason());
            let Key {
                owner,
                group,
                rank,
                generation,
                ..
            } = &ending.key;
            tracing::info!(?owner, %group, rank, generation, %status, %reason, "a process ended");
            // Nothing of the process's session is left: what it stated of NCCL's shared memory
            // and no process maps any longer is left by a process that never destroyed its
            // communicators, and nothing else on the host removes it.
            let removed = ending.child.release_shared_memory();
            if !removed.is_empty() {
                tracing::info!(
                    %group,
                    rank,
                    generation,
                    ?removed,
                    "removed the NCCL shared memory a process left"
                );
            }
            for stopping in &mut self.stopping {
                if let Some(at) = stopping.keys.iter().position(|key| *key == ending.key) {
                    stopping.keys.swap_remove(at);
                    stopping.exited.push(ending.key.generation);
                }
            }
            let (_, reaped) = ending.key.reaped(&self.host, status, reason);
            reported.push((ending.report, reaped));
        }
        self.settle_stops(now);
        // A reaped process no longer uses its GPUs: those no other process and no epoch keeps
        // are the deployment's no more.
        if !reported.is_empty() {
            self.release_unused_gpus();
        }
        reported
    }

    /// Replies to every stop whose processes were all reaped, or whose [`STOP_BOUND`] passed by
    /// `now`, naming in its error the ones still alive: no process is replied to as stopped
    /// before it was reaped.
    fn settle_stops(&mut self, now: Instant) {
        let mut index = 0;
        while index < self.stopping.len() {
            let stopping = &self.stopping[index];
            if !stopping.keys.is_empty() && now < stopping.deadline {
                index += 1;
                continue;
            }
            let mut stopping = self.stopping.swap_remove(index);
            stopping.exited.sort_unstable();
            stopping.exited.dedup();
            let mut alive: Vec<u64> = stopping.keys.iter().map(|key| key.generation).collect();
            alive.sort_unstable();
            alive.dedup();
            let error = if alive.is_empty() {
                String::new()
            } else {
                format!(
                    "{}: the processes of launch generations {alive:?} did not end within {}s of \
                     the stop",
                    self.host,
                    STOP_BOUND.as_secs()
                )
            };
            self.stopped.push((
                stopping.asker,
                proto::process::Reply {
                    id: stopping.request,
                    error,
                    kind: Some(proto::process::reply::Kind::Stopped(
                        proto::process::Stopped {
                            exited: stopping.exited,
                        },
                    )),
                    lost: false,
                },
            ));
        }
    }

    /// The replies of the stops that ended since the last call, each with the asker of its stop.
    pub(crate) fn stopped(&mut self) -> Vec<(Asker, proto::process::Reply)> {
        std::mem::take(&mut self.stopped)
    }

    /// How long the service may wait before it looks at the processes again: [`ENDING_POLL`]
    /// while a session is ending or a stop awaits its processes, and no bound otherwise (the exit
    /// of a running process wakes the service through its pidfd).
    pub(crate) fn next_look(&self) -> Option<Duration> {
        (!self.ending.is_empty() || !self.stopping.is_empty()).then_some(ENDING_POLL)
    }

    /// The descriptors that turn readable when a supervised process exits, one per process whose
    /// exit was not seen yet: the service waits on them beside its sockets, so an exit ends its
    /// wait.
    pub(crate) fn exit_descriptors(&self) -> impl Iterator<Item = std::os::fd::RawFd> + '_ {
        self.children.values().map(Child::exit_descriptor).chain(
            self.ending
                .iter()
                .filter(|ending| !ending.exited)
                .map(|ending| ending.child.exit_descriptor()),
        )
    }
}

/// Whether `child`, the process of `key`, exited, without reaping it. A process whose status
/// cannot be read is not taken as exited: only its exit status proves its end, so it stays
/// supervised, and its status is read again next time.
fn child_exited(child: &mut Child, key: &Key) -> bool {
    match child.has_exited() {
        Ok(exited) => exited,
        Err(error) => {
            tracing::warn!(
                group = %key.group,
                rank = key.rank,
                pid = child.id(),
                %error,
                "a process's status is unreadable; it stays supervised"
            );
            false
        }
    }
}

/// Sends `signal` to every process group of the session process `leader` leads. The caller has
/// not reaped `leader`, so its id names the session and no process that could take the id.
fn signal_session(leader: u32, signal: libc::c_int) {
    if let Ok(leader) = libc::pid_t::try_from(leader) {
        ::service::session::signal(leader, signal);
    }
}

/// Whether a process other than `leader` itself is still in the session `leader` leads.
fn session_lives(leader: u32) -> bool {
    libc::pid_t::try_from(leader)
        .is_ok_and(|leader| !::service::session::members(leader).is_empty())
}

impl Supervisor {
    /// The processes this node supervises now, those ending among them, named as `hand_over`
    /// names them and without giving any of them up: what the daemon's process table reports to
    /// the admin API.
    pub(crate) fn live(&self) -> Vec<ProcessHandoff> {
        self.children
            .iter()
            .map(|(key, child)| ProcessHandoff::of(key, child))
            .chain(
                self.ending
                    .iter()
                    .map(|ending| ProcessHandoff::of(&ending.key, &ending.child)),
            )
            .collect()
    }

    /// Hands every process, those ending among them with the stops they end, and every
    /// reservation to this daemon's next in a exec, which goes on with them
    /// ([`Supervisor::adopt`]): their keys, and a pidfd for each process followed by each
    /// reservation's socket, then the lifeline's read and write ends, then the exit reason file
    /// of each process that has one, in the processes' order, then the shared memory file of each
    /// process that has one, in the processes' order, and last the GPU registration's, in
    /// `descriptors`. The next image that predates either kind of file takes the descriptors it
    /// knows by their places from both ends and drops the ones it does not.
    /// This daemon supervises nothing afterwards.
    ///
    /// # Errors
    ///
    /// Fails when a process's pidfd cannot be opened; the supervisor keeps
    /// every process then.
    pub(crate) fn hand_over(&mut self) -> std::io::Result<(ProcessesHandoff, Vec<OwnedFd>)> {
        let count = self.children.len() + self.ending.len();
        let mut processes = Vec::with_capacity(count);
        let mut descriptors = Vec::with_capacity(count + self.reservations.len());
        let mut reasons = Vec::new();
        let mut shareds = Vec::new();
        let running = self.children.iter().map(|(key, child)| (key, child, None));
        let ending = self.ending.iter().map(|ending| {
            let handoff = EndingHandoff {
                report: ending.report,
                reason: ending.reason.clone(),
                killed: ending.killed,
            };
            (&ending.key, &ending.child, Some(handoff))
        });
        for (key, child, ending) in running.chain(ending) {
            let (pidfd, reason, shared) = child.hand_over_descriptors()?;
            descriptors.push(pidfd);
            let mut process = ProcessHandoff::of(key, child);
            process.ending = ending;
            if let Some(reason) = reason {
                reasons.push(reason);
                process.reason = true;
            }
            if let Some(shared) = shared {
                shareds.push(shared);
                process.shared_memory = true;
            }
            processes.push(process);
        }
        let mut reservations = Vec::with_capacity(self.reservations.len());
        for (&id, reservation) in &self.reservations {
            reservations.push(ReservationHandoff {
                id,
                owner: reservation.owner,
                group: reservation.group.clone(),
            });
            descriptors.push(OwnedFd::from(reservation.listener.try_clone()?));
        }
        descriptors.push(self.lifeline.read.try_clone()?);
        descriptors.push(self.lifeline.write.try_clone()?);
        descriptors.extend(reasons);
        descriptors.extend(shareds);
        let (gpus, registration) = self.gpus.hand_over()?;
        descriptors.push(registration);
        self.reservations.clear();
        let stopping = self
            .stopping
            .drain(..)
            .map(|stopping| StoppingHandoff {
                asker: stopping.asker,
                request: stopping.request,
                keys: stopping.keys,
                exited: stopping.exited,
            })
            .collect();
        // The next image supervises and reaps them now, through their pidfds: the exec keeps
        // this process their parent. Replies of stops that ended go with the service's handoff.
        self.children.clear();
        self.ending.clear();
        Ok((
            ProcessesHandoff {
                gpus,
                processes,
                reservations,
                next_reservation: self.next_reservation,
                stopping,
            },
            descriptors,
        ))
    }

    /// Goes on with the processes, stops and reservations the previous image passed on
    /// ([`Supervisor::hand_over`]), with their descriptors in its order. A process that was
    /// ending goes on ending: its session's grace starts again, or it is sent `SIGKILL` again.
    ///
    /// # Errors
    ///
    /// Fails when a descriptor is missing.
    pub(crate) fn adopt(
        host: String,
        handoff: ProcessesHandoff,
        descriptors: Vec<OwnedFd>,
    ) -> std::io::Result<Self> {
        let mut descriptors = descriptors.into_iter();
        let registration = descriptors.next_back().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "the handoff lacks the GPU registration's descriptor",
            )
        })?;
        let mut next = || {
            descriptors.next().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "a process or reservation of the handoff lacks its descriptor",
                )
            })
        };
        // The engines the next image starts run its own image, of the build it runs.
        let mut supervisor = Self::new(
            host,
            super::gpus::Gpus::adopt(handoff.gpus, registration),
            PathBuf::from(super::RUNNING_IMAGE),
        )?;
        let mut adopted = Vec::with_capacity(handoff.processes.len());
        for process in handoff.processes {
            let pidfd = next()?;
            adopted.push((process, pidfd));
        }
        for reservation in handoff.reservations {
            supervisor.reservations.insert(
                reservation.id,
                Reservation {
                    owner: reservation.owner,
                    group: reservation.group,
                    listener: TcpListener::from(next()?),
                },
            );
        }
        supervisor.lifeline = Lifeline {
            read: next()?,
            write: next()?,
        };
        let now = Instant::now();
        // The exit reason files come first, in the processes' order, and the shared memory files
        // after them.
        let mut reasons = Vec::with_capacity(adopted.len());
        for (process, _) in &adopted {
            reasons.push(if process.reason { Some(next()?) } else { None });
        }
        for ((process, pidfd), reason) in adopted.into_iter().zip(reasons) {
            let shared = if process.shared_memory {
                Some(next()?)
            } else {
                None
            };
            let mut child = Child::adopt(process.pid, pidfd, Records { reason, shared });
            child.gpus = process
                .gpus
                .unwrap_or_else(|| supervisor.gpus.held().clone());
            tracing::info!(group = %process.group, rank = process.rank, generation = process.generation, pid = process.pid, ending = process.ending.is_some(), "adopted a process");
            let key = Key {
                owner: process.owner,
                asker: process.asker,
                group: process.group,
                rank: process.rank,
                generation: process.generation,
            };
            match process.ending {
                None => {
                    supervisor.children.insert(key, child);
                }
                Some(ending) => {
                    let signal = if ending.killed {
                        libc::SIGKILL
                    } else {
                        libc::SIGTERM
                    };
                    signal_session(child.id(), signal);
                    supervisor.ending.push(Ending {
                        key,
                        child,
                        report: ending.report,
                        reason: ending.reason,
                        terminated: Some(now),
                        killed: ending.killed,
                        exited: false,
                    });
                }
            }
        }
        supervisor.stopping = handoff
            .stopping
            .into_iter()
            .map(|stopping| Stopping {
                asker: stopping.asker,
                request: stopping.request,
                keys: stopping.keys,
                exited: stopping.exited,
                deadline: now + STOP_BOUND,
            })
            .collect();
        // The lifeline is the processes': a supervised process ends when every write
        // end of the pipe closes, so the next image that did not take these would let the
        // engine die the moment the previous image exits.
        tracing::info!(
            processes = supervisor.children.len() + supervisor.ending.len(),
            "a supervisor adopted the processes the previous daemon supervised, with their \
             lifeline"
        );
        supervisor.next_reservation = handoff.next_reservation;
        Ok(supervisor)
    }
}

impl Drop for Supervisor {
    /// A daemon's processes never outlive it, unless it passed them on. Its GPU claims drop
    /// with its fields after this returns, so they are released only once every process it
    /// supervised ended, or the bound of [`Supervisor::terminate_all`] passed.
    fn drop(&mut self) {
        self.terminate_all();
    }
}

/// The processes a daemon hands the next image (`Supervisor::hand_over`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ProcessesHandoff {
    /// The deployment's GPU claims, whose registration descriptor is the handoff's last.
    pub(crate) gpus: super::gpus::Handoff,
    pub(crate) processes: Vec<ProcessHandoff>,
    pub(crate) reservations: Vec<ReservationHandoff>,
    pub(crate) next_reservation: u64,
    /// The stops not replied to yet, which the next image replies to once their processes are
    /// reaped.
    #[serde(default)]
    pub(crate) stopping: Vec<StoppingHandoff>,
}

/// One process of the handoff: its key and process id.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ProcessHandoff {
    pub(crate) owner: Owner,
    /// Who asked for its launch, which its exit report goes to.
    pub(crate) asker: Asker,
    pub(crate) group: String,
    pub(crate) rank: u32,
    pub(crate) generation: u64,
    pub(crate) pid: u32,
    /// Whether its exit reason file is among the handoff's descriptors: absent from a
    /// previous that predates the files, whose processes state no reason.
    #[serde(default)]
    pub(crate) reason: bool,
    /// Whether its shared memory file is among the handoff's descriptors: absent from a
    /// previous that predates the files, whose processes state no shared memory.
    #[serde(default)]
    pub(crate) shared_memory: bool,
    /// How the daemon was ending it, when it was.
    #[serde(default)]
    pub(crate) ending: Option<EndingHandoff>,
    /// The GPUs it runs on, by node ordinal: absent from a previous image that predates
    /// releases, whose processes the next image takes as running on every GPU it holds.
    #[serde(default)]
    pub(crate) gpus: Option<BTreeSet<u32>>,
}

impl ProcessHandoff {
    fn of(key: &Key, child: &Child) -> Self {
        Self {
            owner: key.owner,
            asker: key.asker,
            group: key.group.clone(),
            rank: key.rank,
            generation: key.generation,
            pid: child.id(),
            reason: false,
            shared_memory: false,
            ending: None,
            gpus: Some(child.gpus.clone()),
        }
    }
}

/// How a daemon was ending a process it hands over ([`Ending`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct EndingHandoff {
    report: Asker,
    reason: Option<String>,
    killed: bool,
}

/// A stop not replied to yet, which a daemon hands over ([`Stopping`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct StoppingHandoff {
    asker: Asker,
    request: u64,
    keys: Vec<Key>,
    exited: Vec<u64>,
}

/// One reservation of the handoff.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ReservationHandoff {
    pub(crate) id: u64,
    pub(crate) owner: Owner,
    pub(crate) group: String,
}

/// Makes the process `command` starts lead a session, and so a process group, of its own.
fn lead_session(command: &mut Command) {
    // SAFETY: the closure runs in the forked child between fork and exec and only calls
    // `setsid`, which is async-signal-safe.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// Makes the process `command` starts inherit the lifeline's read end at its
/// descriptor number, which the option appended to its command line names
/// (`proto::LIFELINE_OPTION`).
fn inherit_lifeline(command: &mut Command, read: &OwnedFd) {
    let descriptor = read.as_raw_fd();
    command
        .arg(proto::LIFELINE_OPTION)
        .arg(descriptor.to_string());
    // SAFETY: the closure runs in the forked child between fork and exec and
    // only calls `fcntl`, which is async-signal-safe; the daemon holds the
    // descriptor open for as long as it supervises.
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(descriptor, libc::F_SETFD, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// Makes the process `command` starts inherit `listener` at its descriptor
/// number.
///
/// The command owns `listener` from here on and closes it when the command is
/// dropped, so the socket stays open until the spawn has duplicated it and the
/// daemon holds no listening copy afterwards. Close-on-exec is cleared only
/// in the forked child: the descriptor keeps the flag in the daemon, so no
/// other process it starts meanwhile inherits the socket. A failure to clear
/// the flag fails the spawn.
fn inherit_listener(command: &mut Command, listener: TcpListener) {
    // SAFETY: the closure runs in the forked child between fork and exec, and
    // only calls `fcntl`, which is async-signal-safe. `listener` is moved into
    // the closure, so the descriptor is open in the parent at fork time.
    unsafe {
        command.pre_exec(move || {
            // FD_CLOEXEC is the only descriptor flag, so clearing every flag
            // leaves the socket open across exec at the same number.
            if libc::fcntl(listener.as_raw_fd(), libc::F_SETFD, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// A process this daemon supervises, a child of this process: one this image spawned, or one an
/// image this process ran before its exec spawned, which the exec keeps a child of the same
/// process (`Supervisor::adopt`). Either is waited for, and reaped, through its pidfd, so the
/// image that reaps it never depends on the image that spawned it.
///
/// What a process holds of the host is its own to release: a rank that ends
/// in order destroys its NCCL communicators and its CUDA contexts, which
/// removes the shared memory the libraries keep for them. The one thing the
/// daemon releases on a process's behalf is the NCCL shared memory it stated
/// and left ([`Child::release_shared_memory`]), which nothing else on the
/// host would.
pub(crate) struct Child {
    pid: u32,
    /// Names the process whatever process later takes its id; turns readable once it exited,
    /// which is what the service's wait observes.
    pidfd: OwnedFd,
    /// How the process ended, once it was reaped; its id may name another process from then on,
    /// so it is never waited on again.
    exited: Option<ExitStatus>,
    /// The exit reason file the process inherited (`service::exit_reason`).
    reason: Option<OwnedFd>,
    /// The shared memory file the process inherited (`service::shared_memory`).
    shared: Option<OwnedFd>,
    /// The GPUs the process runs on, by node ordinal: each stays claimed for the deployment
    /// until the process was reaped ([`Supervisor::release_unused_gpus`]).
    gpus: BTreeSet<u32>,
}

/// Where a launch places the deployment on its node: the GPUs its process runs on, and the ranks
/// of its epoch it holds, each with the GPU it runs on, whose storage the node's Storage Server
/// retains under the rank's scope.
struct Placement {
    epoch: u64,
    /// By node ordinal, in the launch's order.
    gpus: Vec<u32>,
    ranks: Vec<(super::gpus::Scope, u32)>,
}

impl Placement {
    /// Where `launch` places the deployment: its devices, and each rank its engine configuration
    /// places on the launch's host on one of them, by the scope the engine claims it under
    /// ([`crate::engine::control::host_ranks`]).
    ///
    /// # Errors
    ///
    /// Fails when a device names no GPU of the node ([`super::gpus::physical`]).
    fn of(launch: &proto::config::EngineArgs) -> Result<Self, String> {
        let gpus = launch
            .devices
            .iter()
            .map(|&ordinal| super::gpus::physical(ordinal))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ranks = Vec::new();
        for (scope, ordinal) in
            crate::engine::control::host_ranks(&launch.engine_config, &launch.host)
        {
            // A rank on a device the launch does not serve keeps no storage on this node through
            // this launch.
            let Some(ordinal) = ordinal.filter(|ordinal| launch.devices.contains(ordinal)) else {
                continue;
            };
            ranks.push(((&scope).into(), super::gpus::physical(ordinal)?));
        }
        Ok(Self {
            epoch: launch.epoch,
            gpus,
            ranks,
        })
    }
}

/// The files a supervised process inherits to state things to its daemon, which the daemon reads
/// once it reaped the process; `None` for a file a process adopted from an image that predates it
/// lacks.
pub(crate) struct Records {
    /// Its exit reason file (`service::exit_reason`).
    pub(crate) reason: Option<OwnedFd>,
    /// Its shared memory file (`service::shared_memory`).
    pub(crate) shared: Option<OwnedFd>,
}

impl Child {
    /// Spawns the process `command` describes, which inherits the files of `records`
    /// ([`::service::exit_reason::inherit`], [`::service::shared_memory::inherit`]).
    pub(crate) fn spawn(command: &mut Command, records: Records) -> std::io::Result<Self> {
        let mut child = command.spawn()?;
        // An unreaped child's id names it alone, so the pidfd is the child's.
        let pidfd = match pidfd_open(child.id()) {
            Ok(pidfd) => pidfd,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        };
        // Dropping the handle neither waits for nor signals the process: the pidfd waits for it.
        Ok(Self {
            pid: child.id(),
            pidfd,
            exited: None,
            reason: records.reason,
            shared: records.shared,
            gpus: BTreeSet::new(),
        })
    }

    /// Clones this child's pidfd and its optional exit reason and shared memory descriptors for
    /// handoff across an exec.
    fn hand_over_descriptors(
        &self,
    ) -> std::io::Result<(OwnedFd, Option<OwnedFd>, Option<OwnedFd>)> {
        let pidfd = self.pidfd()?;
        let reason = self.reason.as_ref().map(OwnedFd::try_clone).transpose()?;
        let shared = self.shared.as_ref().map(OwnedFd::try_clone).transpose()?;
        Ok((pidfd, reason, shared))
    }

    /// Removes the NCCL shared memory the process stated that no process maps any longer
    /// ([`::service::shared_memory::release`]); returns what it removed. Call it once the process
    /// was reaped and nothing of its session is left.
    fn release_shared_memory(&self) -> Vec<PathBuf> {
        self.shared
            .as_ref()
            .map(::service::shared_memory::release)
            .unwrap_or_default()
    }

    /// What the process stated of its end in its exit reason file; empty when it stated nothing
    /// or has no file.
    fn reason(&self) -> String {
        self.reason
            .as_ref()
            .map(::service::exit_reason::read)
            .unwrap_or_default()
    }

    /// The descriptor that turns readable once the process exited.
    fn exit_descriptor(&self) -> std::os::fd::RawFd {
        self.pidfd.as_raw_fd()
    }

    /// Supervises process `pid`, a child of this process that its image before the exec spawned,
    /// through its pidfd, with the files it inherited that the handoff holds.
    fn adopt(pid: u32, pidfd: OwnedFd, records: Records) -> Self {
        Self {
            pid,
            pidfd,
            exited: None,
            reason: records.reason,
            shared: records.shared,
            gpus: BTreeSet::new(),
        }
    }

    /// The rank's process id.
    pub(crate) fn id(&self) -> u32 {
        self.pid
    }

    /// A pidfd of the process, for the process's next image to adopt it with.
    fn pidfd(&self) -> std::io::Result<OwnedFd> {
        self.pidfd.try_clone()
    }

    /// Whether the process exited, without reaping it: its unreaped process keeps its id, and
    /// with it its session's, from naming another process.
    fn has_exited(&mut self) -> std::io::Result<bool> {
        if self.exited.is_some() {
            return Ok(true);
        }
        Ok(child_wait(&self.pidfd, self.pid, libc::WNOWAIT)?.is_some())
    }

    /// Reaps the process, which exited ([`Child::has_exited`]), and returns how it ended.
    fn reap(&mut self) -> std::io::Result<ExitStatus> {
        if let Some(exited) = self.exited {
            return Ok(exited);
        }
        let exited = child_wait(&self.pidfd, self.pid, 0)?.ok_or_else(|| {
            std::io::Error::other("the process had not exited when it was reaped")
        })?;
        self.exited = Some(exited);
        Ok(exited)
    }
}

/// Returns the status of the child of this process that `pidfd` names, process `pid`, once it
/// exited, reaping it unless `options` holds `WNOWAIT`; `None` while it runs. Never blocks.
///
/// The wait names the child by its pidfd (`waitid(P_PIDFD)`); a kernel that does not know that
/// form (before Linux 5.4, which refuses it with `EINVAL`) is asked by the child's id
/// (`waitid(P_PID)`), which names it alone as well, since only its parent reaps it and this
/// process has not.
fn child_wait(
    pidfd: &OwnedFd,
    pid: u32,
    options: libc::c_int,
) -> std::io::Result<Option<ExitStatus>> {
    match wait_by(libc::P_PIDFD, pidfd.as_raw_fd() as libc::id_t, options) {
        Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {
            wait_by(libc::P_PID, pid as libc::id_t, options)
        }
        waited => waited,
    }
}

/// `waitid(idtype, id)` for an exited child, reaping it unless `options` holds `WNOWAIT`:
/// its status, or `None` while it runs. Never blocks.
fn wait_by(
    idtype: libc::idtype_t,
    id: libc::id_t,
    options: libc::c_int,
) -> std::io::Result<Option<ExitStatus>> {
    use std::os::unix::process::ExitStatusExt as _;

    let options = libc::WEXITED | libc::WNOHANG | options;
    loop {
        // SAFETY: a zeroed siginfo is valid; `waitid` fills it when a child changed state.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: the call takes an id of the kind `idtype` names and the siginfo above.
        let waited = unsafe { libc::waitid(idtype, id, &mut info, options) };
        if waited == -1 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        // SAFETY: `waitid` filled the child fields of the siginfo, or left them zero when no
        // child exited under WNOHANG.
        let (pid, status) = unsafe { (info.si_pid(), info.si_status()) };
        if pid == 0 {
            return Ok(None);
        }
        // The raw wait status the kernel encodes: the exit code in the second byte, or the
        // terminating signal in the low seven bits with the core flag beside them.
        let raw = match info.si_code {
            libc::CLD_EXITED => (status & 0xff) << 8,
            libc::CLD_DUMPED => (status & 0x7f) | 0x80,
            _ => status & 0x7f,
        };
        return Ok(Some(ExitStatus::from_raw(raw)));
    }
}

/// A pidfd of process `pid`, which names that process whatever process later
/// takes its id.
pub(crate) fn pidfd_open(pid: u32) -> std::io::Result<OwnedFd> {
    // SAFETY: the call takes integers only.
    let descriptor = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0) };
    if descriptor == -1 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the call returned a new descriptor this daemon owns.
    Ok(unsafe { OwnedFd::from_raw_fd(descriptor as libc::c_int) })
}

#[cfg(test)]
mod tests {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    use super::*;

    /// Whether process `pid` is gone as this process's child: reaped, or never its child.
    fn reaped(pid: u32) -> bool {
        // The parent's id is the field after the state, which follows the parenthesized name.
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return true;
        };
        let parent = stat
            .rsplit_once(") ")
            .and_then(|(_, fields)| fields.split(' ').nth(1))
            .and_then(|parent| parent.parse::<u32>().ok());
        parent != Some(std::process::id())
    }

    /// A process its image before the exec spawned is reaped by the image that supervises it
    /// after the exec, which reads its exit status: the exec keeps this process its parent, and
    /// one left unreaped would stay a zombie of the daemon for as long as it lives.
    #[test]
    fn a_process_spawned_before_the_exec_is_reaped_with_its_status() {
        // A child that exits with status 3 once its standard input, whose write end the test
        // holds, ends.
        let (input, holder) = std::io::pipe().unwrap();
        let spawned = Command::new("sh")
            .args(["-c", "cat >/dev/null; exit 3"])
            .stdin(Stdio::from(input))
            .spawn()
            .unwrap();
        let pid = spawned.id();
        // The handoff carries the process as its pid and a pidfd; the spawning handle is gone.
        let records = Records {
            reason: None,
            shared: None,
        };
        let mut child = Child::adopt(pid, pidfd_open(pid).unwrap(), records);
        drop(spawned);
        assert!(!child.has_exited().unwrap());

        drop(holder);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !child.has_exited().unwrap() {
            assert!(Instant::now() < deadline, "the process did not exit");
            std::thread::sleep(Duration::from_millis(10));
        }
        let status = child.reap().unwrap();
        assert_eq!(status.code(), Some(3));
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reaped(pid) {
            assert!(
                Instant::now() < deadline,
                "the process stayed a zombie of the daemon after it exited"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// A supervisor of host `n0` over a GPU registration file in `dir`.
    fn supervisor(dir: &std::path::Path) -> Supervisor {
        let gpus = crate::supervision::gpus::Gpus::open(&dir.join("gpus"), "deployment").unwrap();
        Supervisor::new("n0".to_owned(), gpus, PathBuf::from("/bin/true")).unwrap()
    }

    /// Supervises the process `command` starts, in a session of its own as an engine is, as the
    /// engine of launch `generation` the daemon's engine control asked for over connection
    /// `connection`; returns its process id.
    fn supervise(
        supervisor: &mut Supervisor,
        command: &mut Command,
        connection: u64,
        generation: u64,
    ) -> u32 {
        lead_session(command);
        let shared = ::service::shared_memory::create().unwrap();
        ::service::shared_memory::inherit(command, &shared);
        let records = Records {
            reason: Some(::service::exit_reason::create().unwrap()),
            shared: Some(shared),
        };
        let child = Child::spawn(command, records).unwrap();
        let pid = child.id();
        supervisor.children.insert(
            Key {
                owner: Owner::Head,
                asker: Asker::Connection(connection),
                group: "engine".to_owned(),
                rank: 0,
                generation,
            },
            child,
        );
        pid
    }

    /// The exits `supervisor` reports within `within`, polled as the service polls it.
    fn exits_within(supervisor: &mut Supervisor, within: Duration) -> Vec<(Asker, Exit)> {
        let deadline = Instant::now() + within;
        loop {
            let exits: Vec<(Asker, Exit)> = supervisor
                .exits()
                .into_iter()
                .map(|(asker, reaped)| (asker, reaped.into_exit()))
                .collect();
            if !exits.is_empty() || Instant::now() >= deadline {
                return exits;
            }
            std::thread::sleep(ENDING_POLL);
        }
    }

    /// Waits until process `pid` exited (its pidfd turns readable), without reaping it.
    fn await_exit(pid: u32) {
        let pidfd = pidfd_open(pid).unwrap();
        let mut ready = [libc::pollfd {
            fd: pidfd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        // SAFETY: polls one live descriptor for at most 30 s.
        let polled = unsafe { libc::poll(ready.as_mut_ptr(), 1, 30_000) };
        assert_eq!(polled, 1, "the process did not exit");
    }

    /// Whether process `pid` still runs (exists and is no zombie).
    fn runs(pid: libc::pid_t) -> bool {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| {
                stat.rsplit_once(") ")
                    .and_then(|(_, fields)| fields.chars().next())
            })
            .is_some_and(|state| state != 'Z')
    }

    /// The process id `marker` holds once a process wrote it there.
    fn written_pid(marker: &std::path::Path) -> libc::pid_t {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Ok(text) = std::fs::read_to_string(marker)
                && let Ok(pid) = text.trim().parse()
            {
                return pid;
            }
            assert!(Instant::now() < deadline, "no process id was written");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// The claim of epoch `epoch` that names `scopes` of worker group `engine` and retires
    /// `retire`, as a node's daemon receives it.
    fn storage_claim(epoch: u64, scopes: &[u32], retire: &[u64]) -> proto::process::Claim {
        proto::process::Claim {
            epoch,
            scopes: scopes
                .iter()
                .map(|&rank| proto::process::Scope {
                    group: "engine".to_owned(),
                    rank,
                })
                .collect(),
            retire: retire.to_vec(),
            ..proto::process::Claim::default()
        }
    }

    /// A GPU of the deployment is released once the last process on it was reaped and no epoch
    /// keeps storage on it, whichever ends last: an epoch retired while its process runs keeps
    /// the process's GPU until it was reaped, and a process reaped while its epoch's storage is
    /// retained keeps its GPU until a claim retires the epoch. Another deployment then claims it.
    #[test]
    fn a_gpu_is_released_once_its_processes_were_reaped_and_its_epoch_retired() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let mut other =
            crate::supervision::gpus::Gpus::open(&dir.path().join("gpus"), "other").unwrap();
        // Epoch 1's engine runs on GPU 0, epoch 2's on GPU 1, each rank 0 of its epoch.
        for (epoch, gpu) in [(1, 0), (2, 1)] {
            supervisor.gpus.claim(&[gpu]).unwrap();
            let scope = crate::supervision::gpus::Scope {
                group: "engine".to_owned(),
                rank: 0,
            };
            supervisor.gpus.place(epoch, [(scope, gpu)]);
            supervisor.storage_claimed(
                storage::Claimant::Engine(epoch),
                &storage_claim(epoch, &[0], &[]),
            );
            supervise(&mut supervisor, Command::new("sleep").arg("60"), 7, epoch);
            let key = supervisor
                .children
                .keys()
                .find(|key| key.generation == epoch)
                .cloned()
                .unwrap();
            supervisor.children.get_mut(&key).unwrap().gpus = BTreeSet::from([gpu]);
        }

        // Epoch 1 is retired while its process runs: its GPU stays the deployment's until the
        // process was reaped.
        supervisor.storage_claimed(storage::Claimant::Head, &storage_claim(2, &[0], &[1]));
        assert!(matches!(
            other.claim(&[0]),
            Err(crate::supervision::gpus::Refusal::Held(_))
        ));
        supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(1)), 11);
        assert_eq!(
            exits_within(&mut supervisor, Duration::from_secs(30)).len(),
            1
        );
        other.claim(&[0]).unwrap();

        // Epoch 2's process ends while its storage is retained: its GPU stays the deployment's
        // until a claim retires the epoch.
        supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(2)), 12);
        assert_eq!(
            exits_within(&mut supervisor, Duration::from_secs(30)).len(),
            1
        );
        assert!(matches!(
            other.claim(&[1]),
            Err(crate::supervision::gpus::Refusal::Held(_))
        ));
        supervisor.storage_claimed(storage::Claimant::Head, &storage_claim(3, &[], &[2]));
        other.claim(&[1]).unwrap();
        assert!(supervisor.gpus.held().is_empty());
    }

    /// A process ended because the connection that asked for its launch closed is reported, to
    /// that asker, with how it ended: the updater reads every exit the node reports.
    #[test]
    fn a_process_its_connection_left_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let pid = supervise(&mut supervisor, Command::new("sleep").arg("60"), 7, 5);

        supervisor.release(7, None);
        let exits = exits_within(&mut supervisor, Duration::from_secs(30));
        assert_eq!(exits.len(), 1, "{exits:?}");
        let (asker, exit) = &exits[0];
        assert_eq!(*asker, Asker::Connection(7));
        assert_eq!(exit.generation, 5);
        assert_eq!(exit.status, "signal: 15 (SIGTERM)");
        assert!(reaped(pid), "the reported process was reaped");
    }

    /// A process that exits by itself in the round its connection closes is reported with its own
    /// status: the close does not reap it out of the report.
    #[test]
    fn an_exit_in_the_round_its_connection_closes_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let pid = supervise(
            &mut supervisor,
            Command::new("sh").args(["-c", "exit 3"]),
            7,
            5,
        );
        await_exit(pid);

        supervisor.release(7, None);
        let exits = exits_within(&mut supervisor, Duration::from_secs(30));
        assert_eq!(exits.len(), 1, "{exits:?}");
        assert_eq!(exits[0].1.status, "exit status: 3");
    }

    /// A stop never blocks its caller, the service thread: it returns at once, and its reply
    /// waits until the process it ended was reaped, past the grace a process that ignores
    /// `SIGTERM` is given, with the process named as exited.
    #[test]
    fn a_stop_returns_at_once_and_is_replied_to_once_its_process_ended() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let marker = dir.path().join("trapped");
        let command = format!(
            "trap '' TERM; echo $$ > {}; exec sleep 60",
            marker.display()
        );
        supervise(
            &mut supervisor,
            Command::new("sh").args(["-c", &command]),
            7,
            5,
        );
        // The shell ignores SIGTERM once it wrote its id.
        written_pid(&marker);

        let began = Instant::now();
        supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(5)), 11);
        assert!(began.elapsed() < Duration::from_secs(1), "the stop blocked");
        assert!(supervisor.exits().is_empty());
        assert!(
            supervisor.stopped().is_empty(),
            "no reply while the process runs"
        );
        assert_eq!(supervisor.next_look(), Some(ENDING_POLL));

        let exits = exits_within(&mut supervisor, TERMINATE_GRACE + Duration::from_secs(20));
        assert!(
            began.elapsed() >= TERMINATE_GRACE,
            "SIGKILL waited for the grace"
        );
        assert_eq!(exits.len(), 1, "{exits:?}");
        assert_eq!(
            exits[0].0,
            Asker::Updater,
            "the exit goes to the stop's asker"
        );
        let replies = supervisor.stopped();
        assert_eq!(replies.len(), 1);
        let (asker, reply) = &replies[0];
        assert_eq!(
            (*asker, reply.id, reply.error.as_str()),
            (Asker::Updater, 11, "")
        );
        assert_eq!(
            reply.kind,
            Some(proto::process::reply::Kind::Stopped(
                proto::process::Stopped { exited: vec![5] }
            ))
        );
    }

    /// A process killed before it destroyed its communicators leaves the NCCL files it stated,
    /// and the daemon removes them once it reaped the process and reported its exit: nothing
    /// else on the host would. The stand-in states one file it created as an engine states the
    /// proxy pools it maps.
    #[test]
    fn a_killed_process_leaves_none_of_the_nccl_files_it_stated() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let marker = dir.path().join("stated");
        let segment = PathBuf::from(format!(
            "/dev/shm/nccl-evoserve-supervisor-{}",
            std::process::id()
        ));
        let command = format!(
            "printf 'x' > {segment}; echo {segment} > /proc/self/fd/${variable}; \
             echo $$ > {marker}; exec sleep 60",
            segment = segment.display(),
            variable = ::service::shared_memory::VARIABLE,
            marker = marker.display(),
        );
        supervise(
            &mut supervisor,
            Command::new("sh").args(["-c", &command]),
            7,
            5,
        );
        let pid = written_pid(&marker);
        assert!(segment.exists());

        // SAFETY: kills the stand-in this test started, by the id it wrote.
        unsafe { libc::kill(pid, libc::SIGKILL) };
        let exits = exits_within(&mut supervisor, Duration::from_secs(30));
        let left = segment.exists();
        let _ = std::fs::remove_file(&segment);
        assert_eq!(exits.len(), 1, "{exits:?}");
        assert_eq!(exits[0].1.status, "signal: 9 (SIGKILL)");
        assert!(
            !left,
            "the daemon left the killed process's {}",
            segment.display()
        );
    }

    /// A process whose session holds a member that exited and that its own parent, outside the
    /// session, never reaps (a profiler's launcher that adopted the session's orphans) is reaped
    /// and reported once it ended, and the NCCL files it stated are removed: the zombie, which
    /// runs nothing, does not keep the session from ending.
    #[test]
    fn a_session_held_only_by_a_zombie_of_another_parent_ends_with_its_process() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let outsider = dir.path().join("outsider");
        let segment = PathBuf::from(format!(
            "/dev/shm/nccl-evoserve-zombie-{}",
            std::process::id()
        ));
        // The process states a file, and starts a shell that forks a member which exits half a
        // second later, and meanwhile leaves the session (`setsid`, the shell leading no group)
        // as a program that never waits: the member, which the shell could not reap before it
        // ended, stays a zombie of the session whose parent lives outside it.
        let command = format!(
            "printf 'x' > {segment}; echo {segment} > /proc/self/fd/${variable}; \
             sh -c 'sleep 0.5 & echo $$ > {outsider}; exec setsid sleep 60' & exec sleep 60",
            segment = segment.display(),
            variable = ::service::shared_memory::VARIABLE,
            outsider = outsider.display(),
        );
        let engine = supervise(
            &mut supervisor,
            Command::new("sh").args(["-c", &command]),
            7,
            5,
        );
        let parent = written_pid(&outsider);

        // The zombie: a member of the process's session, exited, whose parent is the outsider.
        let deadline = Instant::now() + Duration::from_secs(30);
        let zombie = loop {
            let found = std::fs::read_dir("/proc").unwrap().find_map(|entry| {
                let stat = std::fs::read_to_string(entry.ok()?.path().join("stat")).ok()?;
                let fields: Vec<&str> = stat.rsplit_once(") ")?.1.split(' ').collect();
                let held = fields.first() == Some(&"Z")
                    && fields.get(1) == Some(&parent.to_string().as_str())
                    && fields.get(3) == Some(&engine.to_string().as_str());
                held.then_some(())
            });
            if found.is_some() {
                break true;
            }
            if Instant::now() >= deadline {
                break false;
            }
            std::thread::sleep(Duration::from_millis(10));
        };

        supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(5)), 1);
        let exits = exits_within(&mut supervisor, Duration::from_secs(30));
        let left = segment.exists();
        // SAFETY: ends the outsider this test's process started, by the id it wrote; its zombie
        // child is reaped by whoever adopts it.
        unsafe { libc::kill(parent, libc::SIGKILL) };
        let _ = std::fs::remove_file(&segment);
        assert!(
            zombie,
            "no zombie of another parent held the process's session"
        );
        assert_eq!(exits.len(), 1, "the process was not reported: {exits:?}");
        assert!(!left, "the daemon left the process's {}", segment.display());
    }

    /// A stop of a launch this node does not supervise is replied to at once, naming no process
    /// as exited.
    #[test]
    fn a_stop_of_no_process_here_names_none_exited() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(9)), 3);
        let replies = supervisor.stopped();
        assert_eq!(replies.len(), 1);
        assert_eq!(
            replies[0].1.kind,
            Some(proto::process::reply::Kind::Stopped(
                proto::process::Stopped { exited: Vec::new() }
            ))
        );
    }

    /// A stop ends the engine's whole session: a process the engine started in a process group
    /// of its own ends with it, and the engine is reported only once it did.
    #[test]
    fn a_stop_ends_every_process_of_the_engines_session() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = supervisor(dir.path());
        let marker = dir.path().join("job");
        // With job control on, the shell puts its background job in a process group of its own.
        let command = format!("set -m; sleep 120 & echo $! > {}; wait", marker.display());
        supervise(
            &mut supervisor,
            Command::new("sh").args(["-c", &command]),
            7,
            5,
        );
        let job = written_pid(&marker);

        supervisor.stop(Owner::Head, Asker::Updater, ("engine", Some(5)), 1);
        let exits = exits_within(&mut supervisor, Duration::from_secs(30));
        assert_eq!(exits.len(), 1, "{exits:?}");
        let ran = runs(job);
        // SAFETY: ends what the test left by its process id, if anything.
        unsafe { libc::kill(job, libc::SIGKILL) };
        assert!(
            !ran,
            "the engine's job outlived the stop that reported the engine ended"
        );
    }
}
