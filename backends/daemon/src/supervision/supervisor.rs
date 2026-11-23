//! The processes a daemon starts on its node and supervises.
//!
//! A node's processes are engines: a spawn (`Spawn`) carries an engine's launch, and the node runs
//! it as the `engine` command of the daemon's own image (`proto::ENGINE_COMMAND`), with the launch
//! inherited and its lifeline, so every engine a daemon starts is of the daemon's build. Each
//! becomes a child of the daemon's service thread and leads a process group of its own, so the
//! Storage Server's shoot-down of a previous writer ends the processes it started and never the
//! daemon. The daemon reaps each child and reports its exit
//! to the asker of its launch. A process writes its own log, to the standard error it inherits
//! from the daemon; how it ended travels as its exit status, a failure it observed as its report
//! on the process interface, and the error it ended with as its exit reason: every process
//! inherits an exit reason file of its own (`service::exit_reason`), which the daemon reads when
//! it reaps the process and carries in its exit report, so a process that fails before it can
//! report anything (an engine that cannot read its launch) still says why.
//!
//! A process ends with its daemon through its lifeline: a pipe whose write
//! end the daemon holds and whose read end every process inherits, at the
//! descriptor the last option of its command line names
//! (`proto::LIFELINE_OPTION`). The engine exits once it reads the pipe's end,
//! which the kernel delivers when the last write end closed, however the
//! daemon ended. An exec hands the processes,
//! and the write end with them, to the daemon's next image
//! (`Supervisor::hand_over`), which supervises them from then on through
//! their pidfds (`Supervisor::adopt`): the pipe stays open across it, so no
//! process ends. Each process's exit reason file goes with it.
//!
//! An engine starts from its launch, which the spawn carries (`Spawn::launch`): the daemon of the
//! node it runs on claims the GPUs it names and passes it as a sealed memfd
//! (`crate::engine::launch`), so the leader starts an engine on any node of the deployment the
//! same way.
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
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, ExitStatus};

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
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    owner: Owner,
    asker: Asker,
    group: String,
    rank: u32,
    generation: u64,
}

impl Key {
    /// The exit of the process of this key on `host`, which ended as `status` states, having
    /// stated `reason` of its end, with the asker of its launch.
    fn exit(self, host: &str, status: String, reason: String) -> (Asker, Exit) {
        let Self {
            asker,
            group,
            rank,
            generation,
            ..
        } = self;
        (
            asker,
            Exit {
                host: host.to_owned(),
                group,
                rank,
                generation,
                status,
                reason,
            },
        )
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
    /// This node's host identity, which every exit names.
    host: String,
    /// The deployment's claims of the node's GPUs, which every engine's devices are claimed in
    /// before it starts.
    gpus: super::gpus::Gpus,
    /// The executable image every engine runs as its `engine` command: the running `uniserve`'s
    /// own ([`super::RUNNING_IMAGE`]) in a daemon, so the engines it starts run the build it runs.
    image: PathBuf,
    /// The pipe every process inherits the read end of.
    lifeline: Lifeline,
    children: HashMap<Key, Child>,
    reservations: HashMap<u64, Reservation>,
    next_reservation: u64,
    /// The exits of the processes a stop ended, each with the asker of the stop, which
    /// [`Supervisor::exits`] reports with the next exits it reaps: to the updater, which keeps a
    /// previous epoch's weights on that exit, and to the leader that stopped a process of
    /// another node. The asker of the process's launch is not told: it reads an exit as its
    /// engine's unexpected end, and the stop's reply already ended what it asked for.
    stopped: Vec<(Asker, Exit)>,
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
            reservations: HashMap::new(),
            next_reservation: 1,
            stopped: Vec::new(),
        })
    }

    /// The launch the engine `spawn` starts reads ([`crate::engine::launch::memfd`]), once the
    /// GPUs it names are claimed for the deployment.
    fn main_process(&mut self, spawn: &Spawn) -> Result<OwnedFd, String> {
        let launch: proto::config::EngineArgs =
            serde_json::from_slice(&spawn.launch).map_err(|error| {
                format!("reading the launch of engine {}: {error}", spawn.generation)
            })?;
        // The engine's GPUs are the deployment's before it starts: a GPU of another deployment
        // refuses the spawn, naming that deployment.
        let gpus = launch
            .devices
            .iter()
            .map(|&ordinal| super::gpus::physical(ordinal))
            .collect::<Result<Vec<_>, _>>()?;
        self.gpus.claim(&gpus).map_err(|refusal| {
            format!(
                "claiming the GPUs of engine {}: {refusal}",
                spawn.generation
            )
        })?;
        crate::engine::launch::memfd(&launch)
            .map_err(|error| format!("writing the launch of engine {}: {error}", spawn.generation))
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

        // The process runs as the `engine` command of this daemon's image, with the launch
        // inherited, at this daemon's log level, and with its lifeline last on its command line.
        // It inherits an exit reason file of its own, which this daemon keeps to read when it
        // reaps the process.
        let launch = self.main_process(spawn)?;
        let reason = ::service::exit_reason::create()
            .map_err(|error| format!("creating the process's exit reason file: {error}"))?;
        let mut command = Command::new(&self.image);
        command.arg(proto::ENGINE_COMMAND);
        command.envs(proto::ENGINE_RUNTIME_ENV);
        crate::engine::launch::inherit(&mut command, launch);
        ::service::exit_reason::inherit(&mut command, &reason);
        command.args(::service::logging::arguments());
        inherit_lifeline(&mut command, &self.lifeline.read);
        // A worker leads a process group of its own, with every process it
        // starts: the Storage Server shoots down a previous writer by its
        // group, which ends the children that may have inherited its device
        // descriptors, and never the daemon.
        command.process_group(0);
        for reservation in &spawn.inherit {
            if let Some(held) = self.reservations.remove(reservation) {
                inherit_listener(&mut command, held.listener);
            }
        }

        let child = Child::spawn(&mut command, reason)
            .map_err(|error| format!("spawning {}: {error}", self.image.display()))?;
        let pid = child.id();
        tracing::info!(group = %spawn.group, rank = spawn.rank, generation = spawn.generation, pid, "started a process");
        if let Some(mut previous) = self.children.insert(key, child) {
            // A spawn repeated for one launch replaces its process.
            let _ = previous.kill();
            let _ = previous.wait();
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
    /// named, and reports each exit to `asker`, the asker of the stop, with the next
    /// [`Supervisor::exits`]; a stop of the whole group also closes its reservations, ahead of
    /// its next launch.
    pub(crate) fn stop(
        &mut self,
        owner: Owner,
        asker: Asker,
        group: &str,
        generation: Option<u64>,
    ) {
        let stopped: Vec<Key> = self
            .children
            .keys()
            .filter(|key| {
                key.owner == owner
                    && key.group == group
                    && generation.is_none_or(|generation| key.generation == generation)
            })
            .cloned()
            .collect();
        let ended = self.terminate(stopped);
        let host = self.host.clone();
        // A stopped process's end is the stop's, whatever it stated before.
        self.stopped
            .extend(ended.into_iter().map(|(key, status, _)| {
                let (_, exit) = key.exit(&host, status, String::new());
                (asker, exit)
            }));
        // A group's reservations serve every launch of it; they end with the
        // group.
        if generation.is_none() {
            self.reservations
                .retain(|_, held| held.owner != owner || held.group != group);
        }
    }

    /// Ends what a connection that closed leaves: every process it asked for, and, when it was
    /// `engine`'s process link, every process and reservation that engine owns.
    ///
    /// Every reaped process's exit is still enqueued into `self.stopped` (addressed to its
    /// original `asker`) so that a leader's `Updater` — which listens as `Asker::Local` even when
    /// an engine's own `Asker::Connection` drops during crash recovery — never loses the `Exit`
    /// notification and never wedges waiting on an already-reaped engine.
    pub(crate) fn release(&mut self, connection: u64, engine: Option<u64>) {
        let owner = engine.map(Owner::Engine);
        let ended: Vec<Key> = self
            .children
            .keys()
            .filter(|key| key.asker == Asker::Connection(connection) || Some(key.owner) == owner)
            .cloned()
            .collect();
        let reaped = self.terminate(ended);
        let host = self.host.clone();
        for (key, status, reason) in reaped {
            tracing::warn!(
                owner = ?key.owner,
                group = %key.group,
                rank = key.rank,
                generation = key.generation,
                %status,
                %reason,
                "a process exited while releasing a closed connection"
            );
            self.stopped.push(key.exit(&host, status, reason));
        }
        if let Some(owner) = owner {
            self.reservations.retain(|_, held| held.owner != owner);
        }
    }

    /// Ends every process this daemon supervises.
    pub(crate) fn terminate_all(&mut self) {
        let all: Vec<Key> = self.children.keys().cloned().collect();
        // The daemon ends with them: no one reads their exits.
        let _ = self.terminate(all);
        self.reservations.clear();
    }

    /// Returns, with the asker of its launch, every child that exited since the last call, which
    /// is supervised no longer. A child whose status cannot be read is reported as exited.
    pub(crate) fn exits(&mut self) -> Vec<(Asker, Exit)> {
        let mut exited = Vec::new();
        for (key, child) in &mut self.children {
            let (status, success) = match child.try_wait() {
                Ok(Some(status)) => (status.to_string(), status.success()),
                Ok(None) => continue,
                Err(error) => (format!("exit status unreadable: {error}"), false),
            };
            // The process has exited, so its exit reason is final.
            exited.push((key.clone(), status, success, child.reason()));
        }
        let mut reported = std::mem::take(&mut self.stopped);
        for (key, status, success, reason) in exited {
            self.children.remove(&key);
            // The report names the owner the process was spawned for, its rank, how it ended and
            // the error it stated as it ended; the rest of its account is in its own log.
            let Key {
                owner,
                group,
                rank,
                generation,
                ..
            } = &key;
            if success {
                tracing::info!(?owner, %group, rank, generation, "a process exited");
            } else {
                tracing::warn!(?owner, %group, rank, generation, %status, %reason, "a process exited");
            }
            reported.push(key.exit(&self.host, status, reason));
        }
        reported
    }

    /// The descriptors that turn readable when a supervised process exits, one per process: the
    /// service waits on them beside its sockets, so an exit ends its wait.
    pub(crate) fn exit_descriptors(&self) -> impl Iterator<Item = std::os::fd::RawFd> + '_ {
        self.children.values().map(Child::exit_descriptor)
    }

    /// Stops the processes of `keys` gracefully with `SIGTERM` first so each engine can close its
    /// workers and destroy NCCL communicators (releasing `/dev/shm/nccl-*` segments), escalating to
    /// `SIGKILL` only for processes still alive after the grace window, then reaps each one.
    fn terminate(&mut self, keys: Vec<Key>) -> Vec<(Key, String, String)> {
        const TERMINATE_GRACE: std::time::Duration = std::time::Duration::from_secs(10);
        const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

        let mut ending = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(mut child) = self.children.remove(&key) {
                if let Err(error) = child.signal(libc::SIGTERM) {
                    tracing::warn!(group = %key.group, rank = key.rank, %error, "a process could not be signaled");
                }
                ending.push((key, child));
            }
        }
        if ending.is_empty() {
            return Vec::new();
        }

        let deadline = std::time::Instant::now() + TERMINATE_GRACE;
        loop {
            let mut alive = false;
            for (_, child) in &mut ending {
                if matches!(child.try_wait(), Ok(None)) {
                    alive = true;
                }
            }
            if !alive || std::time::Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(POLL_INTERVAL);
        }

        for (key, child) in &mut ending {
            if matches!(child.try_wait(), Ok(None)) {
                tracing::warn!(
                    group = %key.group,
                    rank = key.rank,
                    pid = child.id(),
                    "a process did not exit after SIGTERM; escalating to SIGKILL"
                );
                if let Err(error) = child.kill() {
                    tracing::warn!(group = %key.group, rank = key.rank, %error, "a process could not be stopped");
                }
            }
        }

        ending
            .into_iter()
            .map(|(key, mut child)| {
                let status = match child.wait() {
                    Ok(status) => status.to_string(),
                    Err(error) => format!("exit status unreadable: {error}"),
                };
                let reason = child.reason();
                (key, status, reason)
            })
            .collect()
    }
}

impl Supervisor {
    /// The processes this node supervises now, named as `hand_over` names
    /// them and without giving any of them up: what the daemon's process
    /// table reports to the admin API.
    pub(crate) fn live(&self) -> Vec<ProcessHandoff> {
        self.children
            .iter()
            .map(|(key, child)| ProcessHandoff::of(key, child.id()))
            .collect()
    }

    /// Hands every process and reservation to this daemon's next in a
    /// exec, which goes on with them ([`Supervisor::adopt`]): their
    /// keys, and a pidfd for each process followed by each reservation's
    /// socket, then the lifeline's read and write ends, then the exit reason file of each process
    /// that has one, in the processes' order, and last the GPU registration's, in `descriptors`.
    /// The next image that predates the exit reason files takes the descriptors it knows by their
    /// places from both ends and drops these.
    /// This daemon supervises nothing afterwards.
    ///
    /// # Errors
    ///
    /// Fails when a process's pidfd cannot be opened; the supervisor keeps
    /// every process then.
    pub(crate) fn hand_over(&mut self) -> std::io::Result<(ProcessesHandoff, Vec<OwnedFd>)> {
        let mut processes = Vec::with_capacity(self.children.len());
        let mut descriptors = Vec::with_capacity(self.children.len() + self.reservations.len());
        let mut reasons = Vec::new();
        for (key, child) in &self.children {
            let (pidfd, reason) = child.hand_over_descriptors()?;
            descriptors.push(pidfd);
            let mut process = ProcessHandoff::of(key, child.id());
            if let Some(reason) = reason {
                reasons.push(reason);
                process.reason = true;
            }
            processes.push(process);
        }
        let mut reservations = Vec::with_capacity(self.reservations.len());
        for (id, reservation) in self.reservations.drain() {
            reservations.push(ReservationHandoff {
                id,
                owner: reservation.owner,
                group: reservation.group,
            });
            descriptors.push(OwnedFd::from(reservation.listener));
        }
        descriptors.push(self.lifeline.read.try_clone()?);
        descriptors.push(self.lifeline.write.try_clone()?);
        descriptors.extend(reasons);
        let (gpus, registration) = self.gpus.hand_over()?;
        descriptors.push(registration);
        // The next image supervises and reaps them now, through their pidfds: the exec keeps
        // this process their parent.
        self.children.clear();
        Ok((
            ProcessesHandoff {
                gpus,
                processes,
                reservations,
                next_reservation: self.next_reservation,
            },
            descriptors,
        ))
    }

    /// Goes on with the processes and reservations the previous image passed on
    /// ([`Supervisor::hand_over`]), with their descriptors in its order.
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
        for (process, pidfd) in adopted {
            let reason = if process.reason { Some(next()?) } else { None };
            let child = Child::adopt(process.pid, pidfd, reason);
            tracing::info!(group = %process.group, rank = process.rank, generation = process.generation, pid = process.pid, "adopted a process");
            supervisor.children.insert(
                Key {
                    owner: process.owner,
                    asker: process.asker,
                    group: process.group,
                    rank: process.rank,
                    generation: process.generation,
                },
                child,
            );
        }
        // The lifeline is the processes': a supervised process ends when every write
        // end of the pipe closes, so the next image that did not take these would let the
        // engine die the moment the previous image exits.
        tracing::info!(
            processes = supervisor.children.len(),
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
    /// supervised ended.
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
}

impl ProcessHandoff {
    fn of(key: &Key, pid: u32) -> Self {
        Self {
            owner: key.owner,
            asker: key.asker,
            group: key.group.clone(),
            rank: key.rank,
            generation: key.generation,
            pid,
            reason: false,
        }
    }
}

/// One reservation of the handoff.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ReservationHandoff {
    pub(crate) id: u64,
    pub(crate) owner: Owner,
    pub(crate) group: String,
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
/// removes the shared memory the libraries keep for them. The daemon reaps
/// and reports; it releases nothing on a rank's behalf.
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
}

impl Child {
    /// Spawns the process `command` describes, which inherits the exit reason file `reason`
    /// ([`::service::exit_reason::inherit`]).
    pub(crate) fn spawn(command: &mut Command, reason: OwnedFd) -> std::io::Result<Self> {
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
            reason: Some(reason),
        })
    }

    /// Clones this child's pidfd and optional exit-reason descriptor for handoff across an exec.
    fn hand_over_descriptors(&self) -> std::io::Result<(OwnedFd, Option<OwnedFd>)> {
        let pidfd = self.pidfd()?;
        let reason = self.reason.as_ref().map(OwnedFd::try_clone).transpose()?;
        Ok((pidfd, reason))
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
    /// through its pidfd, with the exit reason file it inherited when the handoff holds it.
    fn adopt(pid: u32, pidfd: OwnedFd, reason: Option<OwnedFd>) -> Self {
        Self {
            pid,
            pidfd,
            exited: None,
            reason,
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

    /// Sends signal `signal` to the rank through its pidfd, unless it already ended.
    pub(crate) fn signal(&mut self, signal: libc::c_int) -> std::io::Result<()> {
        if self.exited.is_some() {
            return Ok(());
        }
        // SAFETY: the call takes a live pidfd and no pointers but a null `siginfo`.
        let sent = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                self.pidfd.as_raw_fd(),
                signal,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
        if sent == -1 {
            let error = std::io::Error::last_os_error();
            // A process that already exited cannot be signaled.
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error);
            }
        }
        Ok(())
    }

    /// Sends the rank SIGKILL, unless it already ended.
    pub(crate) fn kill(&mut self) -> std::io::Result<()> {
        self.signal(libc::SIGKILL)
    }

    /// Returns how the rank ended if it has, reaping it, and `None` while it runs.
    pub(crate) fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        if self.exited.is_none() {
            self.exited = pidfd_wait(&self.pidfd, false)?;
        }
        Ok(self.exited)
    }

    /// Waits for the rank to exit, reaps it, and returns how it ended.
    pub(crate) fn wait(&mut self) -> std::io::Result<ExitStatus> {
        if let Some(exited) = self.exited {
            return Ok(exited);
        }
        let exited = pidfd_wait(&self.pidfd, true)?.ok_or_else(|| {
            std::io::Error::other("a blocking wait for a process returned before it exited")
        })?;
        self.exited = Some(exited);
        Ok(exited)
    }
}

/// Reaps the child of this process that `pidfd` names once it exited (`waitid(P_PIDFD)`), and
/// returns its status; `None` while it runs. Blocks until it exits when `block`.
fn pidfd_wait(pidfd: &OwnedFd, block: bool) -> std::io::Result<Option<ExitStatus>> {
    use std::os::unix::process::ExitStatusExt as _;

    let options = libc::WEXITED | if block { 0 } else { libc::WNOHANG };
    loop {
        // SAFETY: a zeroed siginfo is valid; `waitid` fills it when a child changed state.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: the call takes a live pidfd and the siginfo above.
        let waited = unsafe {
            libc::waitid(
                libc::P_PIDFD,
                pidfd.as_raw_fd() as libc::id_t,
                &mut info,
                options,
            )
        };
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
        let mut child = Child::adopt(pid, pidfd_open(pid).unwrap(), None);
        drop(spawned);
        assert_eq!(child.try_wait().unwrap(), None);

        drop(holder);
        let status = child.wait().unwrap();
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

    #[test]
    fn releasing_a_connection_reports_exits_for_its_processes() {
        let dir = tempfile::tempdir().unwrap();
        let mut supervisor = Supervisor::new(
            "host".to_owned(),
            crate::supervision::gpus::Gpus::open(&dir.path().join("gpus.json"), "test").unwrap(),
            PathBuf::from("/bin/true"),
        )
        .unwrap();
        let spawned = Command::new("sh").args(["-c", "sleep 30"]).spawn().unwrap();
        let pid = spawned.id();
        let child = Child::adopt(pid, pidfd_open(pid).unwrap(), None);
        drop(spawned);

        let key = Key {
            asker: Asker::Connection(7),
            owner: Owner::Head,
            group: "engine".to_owned(),
            rank: 0,
            generation: 1,
        };
        supervisor.children.insert(key, child);

        supervisor.release(7, None);
        let exits = supervisor.exits();
        assert_eq!(exits.len(), 1);
        assert_eq!(exits[0].0, Asker::Connection(7));
        assert_eq!(exits[0].1.group, "engine");
        assert_eq!(exits[0].1.generation, 1);
    }
}
