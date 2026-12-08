//! The processes a daemon starts on its node and supervises.
//!
//! A node's processes are engines: a spawn (`Spawn`) carries an engine's launch, and the node runs
//! it as the `engine` command of the daemon's own image (`proto::ENGINE_COMMAND`), with the launch
//! inherited and its lifeline, so every engine a daemon starts is of the daemon's build. The
//! daemon's supervisor shell starts each on the service thread's request (`service::shell`), so
//! each is a child of the shell, and leads a session (and so a process group) of its own: the Storage Server's shoot-down of a previous writer ends the processes it started and
//! never the daemon, and every process the engine starts stays in the engine's session, but for
//! the toolchain children it runs (compile jobs, cargo): each of those is held by a reaper that
//! leads a session of its own and ends every process of the child once the engine ends
//! (`builder::child`), so ending the engine's session never ends the reaper before the processes
//! it holds. The daemon reports each exit to the asker of its launch. A process writes its own
//! log, to the standard error it inherits from the daemon; how it
//! ended travels as its exit status, a failure it observed as its report on the process interface,
//! and the error it ended with as its exit reason: every process inherits an exit reason file of
//! its own (`service::exit_reason`), which the daemon reads when it reaps the process and carries
//! in its exit report, so a process that fails before it can report anything (an engine that
//! cannot read its launch) still says why. Every process also inherits a shared memory file of its
//! own (`service::shm`), where it states the NCCL files of `/dev/shm` it maps; once the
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
//! A process ends with its daemon through its lifeline: a pipe whose write end the supervisor
//! shell holds and whose read end every process inherits, at the descriptor the last option of
//! its command line names (`proto::LIFELINE_OPTION`). The engine exits once it reads the pipe's
//! end, which the kernel delivers when the shell ended, however it ended; the shell ends once the
//! serving process did. An exec of the serving process hands the processes, those ending among
//! them, to its next image (`Supervisor::hand_over`), which supervises them from then on through
//! their pidfds (`Supervisor::adopt`); the shell, and with it the lifeline, stays as it was, so no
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
//! Only a process's parent reaps it, and the parent of every process the daemon supervises is the
//! shell, whichever image of the serving process asked for it: the image that runs sees it exit
//! through its pidfd, which turns readable for any holder, and has the shell reap it and return its
//! exit status (`service::shell::Shell::reap`).

mod host;

use proto::process::{
    self, Exit, FromHost, Reserve, Reserved, Spawn, Spawned, ToHost, from_host, reply, to_host,
};
use std::collections::{BTreeSet, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitStatus;

use ::service::shell::{self, Command};
use std::time::{Duration, Instant};

pub(crate) use self::host::SpawnOutcome;
use self::host::{
    DeferredSpawn, EndingSlot, HOST_HELLO_GRACE, HostPhase, HostPhaseSnapshot, HostProcess,
    HostSnapshot, HostedSlot, SPAWN_EPOCH_TIMEOUT, SpawningSlot, inherit_host_control,
};
pub(crate) use crate::config::TERMINATE_GRACE;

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
        self.reaped_status(host, status.to_string(), reason)
    }

    /// The evidence of the end of a logical `EpochSlot` inside a resident host process that
    /// reported `EpochExited { code, reason }`.
    fn reaped_code(self, host: &str, code: i32, reason: String) -> (Asker, Reaped) {
        self.reaped_status(host, format!("exit status: {code}"), reason)
    }

    fn reaped_status(self, host: &str, status: String, reason: String) -> (Asker, Reaped) {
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
            status,
            reason,
        };
        (asker, Reaped { exit })
    }
}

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

/// The previous daemon's executable image and sysroot kept across an in-place exec so restarting
/// or spawning an adopted epoch whose `engine_config.executable` names that build executes the
/// matching binary instead of this daemon's own image.
#[derive(Debug)]
pub(crate) struct PreviousImage {
    /// The `builder::sysroot::engine_build()` identity of `image`, stated by the handoff or
    /// inferred from adopted launches; `None` only when a pre-fix member daemon handed over its
    /// image without recording a build tag.
    pub(crate) build: Option<String>,
    pub(crate) image: OwnedFd,
    pub(crate) sysroot: Option<builder::sysroot::Named>,
}

impl PreviousImage {
    /// Wraps `image` for this daemon's own build (`builder::sysroot::engine_build()`).
    pub(crate) fn current(image: OwnedFd) -> Self {
        Self {
            build: Some(builder::sysroot::engine_build()),
            image,
            sysroot: None,
        }
    }

    /// Duplicates the executable descriptor and clones the metadata.
    pub(crate) fn try_clone(&self) -> std::io::Result<Self> {
        Ok(Self {
            build: self.build.clone(),
            image: self.image.try_clone()?,
            sysroot: self.sysroot.clone(),
        })
    }
}

/// The processes of one node.
pub(crate) struct Supervisor {
    /// This node's name in the deployment, its entry of `hosts`, which every exit names.
    host: String,
    /// The deployment's claims of the node's GPUs, which every engine's devices are claimed in
    /// before it starts, and released in once nothing of the deployment uses them.
    gpus: super::gpus::Gpus,
    /// The executable image engines of this build run as their `engine` command: the running
    /// `hlse`'s own ([`super::RUNNING_IMAGE`]) in a daemon.
    image: PathBuf,
    /// The engine build identity of [`Self::image`] (`builder::sysroot::engine_build()`).
    build: String,
    /// The previous daemon's executable image and sysroot held while an uncommitted cross-build
    /// exec may still need to restart an adopted old-epoch engine; cleared once the update commits.
    previous: Option<PreviousImage>,
    /// Instance-scoped engine-interface version window spoken by this daemon.
    window: super::VersionWindow,
    /// All supervised OS processes on this node (resident multi-slot hosts, standalone legacy or
    /// previous-build processes, and draining processes awaiting session empty + reap).
    hosts: HashMap<u64, HostProcess>,
    next_host: u64,
    next_host_request: u64,
    /// Same-build spawns queued while a newly `fork+exec`ed host is in `HostPhase::Starting`
    /// awaiting its `HostHello`.
    deferred_spawns: Vec<DeferredSpawn>,
    /// Asynchronous replies to deferred or `SpawnEpoch`-multiplexed spawns, drained by the
    /// service loop via [`Supervisor::spawned`].
    spawned_replies: Vec<(Asker, proto::process::Reply)>,
    /// The stops not replied to yet, each until every slot/process it ended was reaped or
    /// [`STOP_BOUND`] passed.
    stopping: Vec<Stopping>,
    /// The replies of the stops that ended, each with the asker of the stop, which
    /// [`Supervisor::stopped`] hands the service.
    stopped: Vec<(Asker, proto::process::Reply)>,
    reservations: HashMap<u64, Reservation>,
    next_reservation: u64,
}

/// A stop not replied to yet: its asker and request, the slots/processes it ended that have not
/// ended yet, the launch generations of those that have, and when it is replied to regardless.
struct Stopping {
    asker: Asker,
    request: u64,
    keys: Vec<Key>,
    exited: Vec<u64>,
    deadline: Instant,
}

impl Supervisor {
    /// The supervisor of the processes on host `host`, claiming the GPUs its engines run on in
    /// `gpus` and running each engine as the `engine` command of `image`.
    ///
    /// The supervisor starts every process through this process's supervisor shell
    /// (`service::shell`), whose child the process is.
    pub(crate) fn new(host: String, gpus: super::gpus::Gpus, image: PathBuf) -> Self {
        Self {
            host,
            gpus,
            image,
            build: builder::sysroot::engine_build(),
            previous: None,
            window: super::VersionWindow::new(),
            hosts: HashMap::new(),
            next_host: 1,
            next_host_request: 1,
            deferred_spawns: Vec::new(),
            spawned_replies: Vec::new(),
            stopping: Vec::new(),
            stopped: Vec::new(),
            reservations: HashMap::new(),
            next_reservation: 1,
        }
    }

    /// Binds this supervisor to the owning daemon's instance-scoped [`VersionWindow`].
    #[must_use]
    pub(crate) fn with_window(mut self, window: super::VersionWindow) -> Self {
        self.window = window;
        self
    }

    /// Returns the engine-interface version window currently spoken by this daemon instance.
    pub(crate) fn window(&self) -> ::service::Versions {
        self.window.current()
    }

    /// Drops the retained previous-daemon executable image once a cross-build update commits and
    /// no adopted old-build epoch remains to be restarted.
    pub(crate) fn clear_previous(&mut self) {
        self.previous = None;
    }

    /// This node's name in the deployment, which every exit names.
    /// The executable image every engine of this node runs as its `engine` command, which runs
    /// the descriptions of epoch updates' targets too (`super::describe`).
    pub(crate) fn image(&self) -> &std::path::Path {
        &self.image
    }

    pub(crate) fn host(&self) -> &str {
        &self.host
    }

    /// Whether every host control channel and spawn queue is quiescent enough for a daemon `exec`
    /// checkpoint right now.
    pub(crate) fn can_checkpoint(&self) -> bool {
        self.deferred_spawns.is_empty() && self.hosts.values().all(HostProcess::can_checkpoint)
    }

    /// The process id of a running supervised slot/process by group, rank, and launch generation.
    pub(crate) fn pid_of(&self, group: &str, rank: u32, generation: u64) -> Option<u32> {
        self.hosts.values().find_map(|host| {
            host.slots
                .keys()
                .any(|key| key.group == group && key.rank == rank && key.generation == generation)
                .then_some(host.child.id())
        })
    }

    /// Rebinds every locally supervised slot's asker to [`Asker::Updater`] when this member
    /// daemon promotes to leader (the old leader's connection ids no longer exist here).
    pub(crate) fn rebind_to_updater(&mut self) {
        for host in self.hosts.values_mut() {
            let slots: Vec<(Key, HostedSlot)> = host.slots.drain().collect();
            for (mut key, slot) in slots {
                key.asker = Asker::Updater;
                host.slots.insert(key, slot);
            }
            for ending in &mut host.ending_slots {
                ending.key.asker = Asker::Updater;
                ending.report = Asker::Updater;
            }
            for spawning in host.spawning_slots.values_mut() {
                spawning.key.asker = Asker::Updater;
                spawning.asker = Asker::Updater;
            }
        }
        for deferred in &mut self.deferred_spawns {
            deferred.asker = Asker::Updater;
        }
    }

    /// Whether any held GPU came from an older daemon image without a retention record.
    pub(crate) fn has_unaccounted_gpus(&self) -> bool {
        self.gpus.has_unaccounted()
    }

    /// Reconstructs per-slot GPU sets and epoch retention records from `launches` (the adopted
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
            let local_slot = self.hosts.values().any(|host| {
                host.slots.keys().any(|key| key.generation == launch.engine)
                    || host
                        .ending_slots
                        .iter()
                        .any(|ending| ending.key.generation == launch.engine)
            });
            if !local_slot && launch.host != self.host {
                continue;
            }
            let Ok(placement) = Placement::of(launch) else {
                continue;
            };
            let gpu_set: BTreeSet<u32> = placement.gpus.iter().copied().collect();
            for host in self.hosts.values_mut() {
                for (key, slot) in &mut host.slots {
                    if key.generation == launch.engine {
                        slot.gpus = gpu_set.clone();
                    }
                }
                for ending in &mut host.ending_slots {
                    if ending.key.generation == launch.engine {
                        ending.gpus = gpu_set.clone();
                    }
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

    /// Decides whether an engine launch requesting `requested_build` runs from this daemon's own
    /// image (`Ok(false)`) or from [`Self::previous`] (`Ok(true)`). Refuses launches whose
    /// non-empty build matches neither, so an old epoch's builtins are never started under a
    /// mismatched binary.
    fn select_previous(&self, generation: u64, requested_build: &str) -> Result<bool, String> {
        if requested_build.is_empty() || requested_build == self.build {
            return Ok(false);
        }
        if let Some(previous) = &self.previous
            && previous
                .build
                .as_deref()
                .is_none_or(|build| build == requested_build)
        {
            return Ok(true);
        }
        Err(format!(
            "engine {generation} requires build `{requested_build}`, which does not match this \
             daemon's build `{}` and no matching previous image is held",
            self.build
        ))
    }

    /// Releases the GPUs the deployment no longer uses on this node
    /// ([`super::gpus::Gpus::release`]): those no active, ending, or spawning slot runs on and
    /// no epoch keeps storage on.
    fn release_unused_gpus(&mut self) {
        let running: BTreeSet<u32> = self.hosts.values().flat_map(HostProcess::gpus).collect();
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

    /// Validates that every reservation named in `spawn.inherit` is held by `(owner, spawn.group)`.
    fn check_reservations(&self, owner: Owner, spawn: &Spawn) -> Result<(), String> {
        if let Some(reservation) = spawn.inherit.iter().find(|reservation| {
            !self
                .reservations
                .get(reservation)
                .is_some_and(|held| held.owner == owner && held.group == spawn.group)
        }) {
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
        Ok(())
    }

    /// Starts or multiplexes the engine `spawn` describes for `owner`, as `asker` asked (request
    /// `request_id`).
    ///
    /// For the current daemon build (`!use_previous`):
    /// - If a resident `HostPhase::Ready` host for `self.build` already exists on this node,
    ///   dispatches `ToHost::SpawnEpoch` over its `--host-control` Unix socketpair with
    ///   `SCM_RIGHTS` (returning [`SpawnOutcome::Pending`] until `EpochSpawned`).
    /// - If a newly started host for `self.build` is in `HostPhase::Starting` awaiting
    ///   `HostHello`, queues the spawn in `deferred_spawns` (returning [`SpawnOutcome::Pending`]).
    /// - Otherwise `fork+exec`s a new `hlse engine` host with `--host-control FD` (returning
    ///   [`SpawnOutcome::Spawned`]).
    ///
    /// For a retained previous build (`use_previous`), always `fork+exec`s a standalone OS process
    /// without `--host-control` so cross-build upgrades stay cleanly isolated by process.
    pub(crate) fn spawn_or_defer(
        &mut self,
        owner: Owner,
        asker: Asker,
        request_id: u64,
        spawn: &Spawn,
    ) -> Result<SpawnOutcome, String> {
        self.check_reservations(owner, spawn)?;

        let launch: proto::config::EngineArgs =
            serde_json::from_slice(&spawn.launch).map_err(|error| {
                format!("reading the launch of engine {}: {error}", spawn.generation)
            })?;
        let use_previous =
            self.select_previous(spawn.generation, &launch.engine_config.executable)?;
        let placement = Placement::of(&launch)
            .map_err(|error| format!("placing engine {}: {error}", spawn.generation))?;

        if !use_previous {
            let ready_host = self
                .hosts
                .values()
                .find(|host| host.build == self.build && host.phase == HostPhase::Ready)
                .map(|host| host.id);
            if let Some(host_id) = ready_host {
                return self.spawn_on_ready_host(
                    host_id, owner, asker, request_id, spawn, launch, placement,
                );
            }

            let starting_host = self.hosts.values().any(|host| {
                host.build == self.build && matches!(host.phase, HostPhase::Starting { .. })
            });
            if starting_host {
                self.deferred_spawns.push(DeferredSpawn {
                    owner,
                    asker,
                    request_id,
                    spawn: spawn.clone(),
                });
                return Ok(SpawnOutcome::Pending);
            }
        }

        let pid = self.start_os_host(owner, asker, spawn, &launch, placement, use_previous)?;
        Ok(SpawnOutcome::Spawned(pid))
    }

    /// Dispatches `ToHost::SpawnEpoch` to an already-ready resident host process. If the host
    /// channel fails on send, restores the reservations, retires the broken channel, and falls
    /// back immediately to starting a fresh OS host.
    #[expect(
        clippy::too_many_arguments,
        reason = "spawn identity, launch payload, and resolved GPU placement"
    )]
    fn spawn_on_ready_host(
        &mut self,
        host_id: u64,
        owner: Owner,
        asker: Asker,
        client_request_id: u64,
        spawn: &Spawn,
        launch: proto::config::EngineArgs,
        placement: Placement,
    ) -> Result<SpawnOutcome, String> {
        self.gpus.claim(&placement.gpus).map_err(|refusal| {
            self.release_unused_gpus();
            format!(
                "claiming the GPUs of engine {}: {refusal}",
                spawn.generation
            )
        })?;
        let launch_memfd = match crate::engine::launch::memfd(&launch) {
            Ok(fd) => fd,
            Err(error) => {
                self.release_unused_gpus();
                return Err(format!(
                    "writing the launch of engine {}: {error}",
                    spawn.generation
                ));
            }
        };

        // Keep the original `Reservation` entries until `EpochSpawned` succeeds so a host-exiting
        // refusal can restore them cleanly and fall back to `fork+exec`.
        let mut reserved = Vec::with_capacity(spawn.inherit.len());
        let mut send_fds = Vec::with_capacity(1 + spawn.inherit.len());
        send_fds.push(launch_memfd);
        for &res_id in &spawn.inherit {
            if let Some(held) = self.reservations.remove(&res_id) {
                match held.listener.try_clone() {
                    Ok(cloned) => {
                        send_fds.push(OwnedFd::from(cloned));
                        reserved.push((res_id, held));
                    }
                    Err(error) => {
                        self.reservations.insert(res_id, held);
                        for (id, prev) in reserved {
                            self.reservations.insert(id, prev);
                        }
                        self.release_unused_gpus();
                        return Err(format!(
                            "duplicating reserved listener {res_id} for engine {}: {error}",
                            spawn.generation
                        ));
                    }
                }
            }
        }

        let host_req_id = self.next_host_request;
        self.next_host_request += 1;
        let inherited_count = u32::try_from(reserved.len()).unwrap_or(u32::MAX);
        let frame = ToHost {
            kind: Some(to_host::Kind::SpawnEpoch(process::SpawnEpoch {
                request_id: host_req_id,
                engine: spawn.generation,
                inherited_count,
                has_req_fd: false,
                has_proc_fd: false,
                launch: Vec::new(),
            })),
        };
        let borrowed: Vec<_> = send_fds.iter().map(AsFd::as_fd).collect();
        let sent = self
            .hosts
            .get_mut(&host_id)
            .and_then(|host| host.channel.as_mut())
            .is_some_and(|channel| channel.send_with(&frame, &borrowed).is_ok());
        drop(borrowed);
        drop(send_fds);

        if sent {
            let gpus: BTreeSet<u32> = placement.gpus.into_iter().collect();
            self.gpus.place(placement.epoch, placement.ranks);
            let key = Key {
                owner,
                asker,
                group: spawn.group.clone(),
                rank: spawn.rank,
                generation: spawn.generation,
            };
            if let Some(host) = self.hosts.get_mut(&host_id) {
                host.spawning_slots.insert(
                    host_req_id,
                    SpawningSlot {
                        key,
                        asker,
                        client_request_id,
                        spawn: spawn.clone(),
                        gpus,
                        reserved,
                        deadline: Instant::now() + SPAWN_EPOCH_TIMEOUT,
                        cancelled: false,
                        cancel_stop: None,
                    },
                );
            }
            tracing::info!(
                host_id,
                group = %spawn.group,
                rank = spawn.rank,
                generation = spawn.generation,
                "dispatched SpawnEpoch to resident engine host"
            );
            return Ok(SpawnOutcome::Pending);
        }

        // Sending failed: restore reservations, retire the broken host channel, and fall back to
        // starting a fresh OS host process immediately.
        for (id, prev) in reserved {
            self.reservations.insert(id, prev);
        }
        if let Some(host) = self.hosts.get_mut(&host_id) {
            host.channel = None;
            host.phase = if host.has_live_work() {
                HostPhase::Standalone
            } else {
                HostPhase::Draining {
                    terminated: Some(Instant::now()),
                    killed: false,
                    exited: false,
                    sticky_fault: false,
                }
            };
        }
        let pid = self.start_os_host(owner, asker, spawn, &launch, placement, false)?;
        Ok(SpawnOutcome::Spawned(pid))
    }

    /// Starts a new OS `hlse engine` process (current build with `--host-control`, or retained
    /// previous build as standalone) and registers its initial slot in `self.hosts`.
    fn start_os_host(
        &mut self,
        owner: Owner,
        asker: Asker,
        spawn: &Spawn,
        launch: &proto::config::EngineArgs,
        placement: Placement,
        use_previous: bool,
    ) -> Result<u32, String> {
        let key = Key {
            owner,
            asker,
            group: spawn.group.clone(),
            rank: spawn.rank,
            generation: spawn.generation,
        };
        self.gpus.claim(&placement.gpus).map_err(|refusal| {
            self.release_unused_gpus();
            format!(
                "claiming the GPUs of engine {}: {refusal}",
                spawn.generation
            )
        })?;
        let launch_fd = match crate::engine::launch::memfd(launch) {
            Ok(fd) => fd,
            Err(error) => {
                self.release_unused_gpus();
                return Err(format!(
                    "writing the launch of engine {}: {error}",
                    spawn.generation
                ));
            }
        };

        let result = self.exec_child(spawn, launch_fd, use_previous);
        let (child, channel, host_build, phase) = match result {
            Ok(started) => started,
            Err(error) => {
                self.release_unused_gpus();
                return Err(error);
            }
        };

        // A repeated spawn for an already-tracked launch replaces the prior slot cleanly.
        self.replace_duplicate_key(&key, asker);

        let pid = child.id();
        let gpus: BTreeSet<u32> = placement.gpus.into_iter().collect();
        self.gpus.place(placement.epoch, placement.ranks);
        let host_id = self.next_host;
        self.next_host += 1;
        let mut slots = HashMap::new();
        slots.insert(key, HostedSlot { gpus });
        self.hosts.insert(
            host_id,
            HostProcess {
                id: host_id,
                build: host_build,
                child,
                channel,
                phase,
                slots,
                ending_slots: Vec::new(),
                spawning_slots: HashMap::new(),
            },
        );
        tracing::info!(
            host_id,
            group = %spawn.group,
            rank = spawn.rank,
            generation = spawn.generation,
            pid,
            "started a process"
        );
        Ok(pid)
    }

    /// Replaces any existing active slot matching `key` across `self.hosts` (a repeated spawn of
    /// the same launch key).
    fn replace_duplicate_key(&mut self, key: &Key, asker: Asker) {
        for host in self.hosts.values_mut() {
            let Some(previous) = host.slots.remove(key) else {
                continue;
            };
            let reason = "a repeated spawn of its launch replaced it".to_owned();
            if host.has_live_work() {
                host.send_stop_epoch(key.generation, &reason);
                host.ending_slots.push(EndingSlot {
                    key: key.clone(),
                    gpus: previous.gpus,
                    report: asker,
                    reason: Some(reason),
                    reported_exit: None,
                });
            } else {
                signal_session(host.child.id(), libc::SIGKILL);
                host.channel = None;
                host.phase = HostPhase::Draining {
                    terminated: None,
                    killed: true,
                    exited: false,
                    sticky_fault: false,
                };
                host.ending_slots.push(EndingSlot {
                    key: key.clone(),
                    gpus: previous.gpus,
                    report: asker,
                    reason: Some(reason),
                    reported_exit: None,
                });
            }
        }
    }

    /// Executes the OS child process through the supervisor shell, creating a `--host-control`
    /// Unix socketpair for current-build processes (`!use_previous`).
    fn exec_child(
        &mut self,
        spawn: &Spawn,
        launch: OwnedFd,
        use_previous: bool,
    ) -> Result<(Child, Option<::service::Connection>, String, HostPhase), String> {
        let shell = shell::get().map_err(|error| format!("starting the process: {error}"))?;
        let (image_file, program, sysroot, host_build): (
            Option<std::fs::File>,
            PathBuf,
            Option<builder::sysroot::Named>,
            String,
        ) = if use_previous {
            let previous = self
                .previous
                .as_ref()
                .ok_or_else(|| "the previous daemon image is no longer held".to_owned())?;
            let program = fd_image_path(&previous.image).unwrap_or_else(|| self.image.clone());
            tracing::info!(
                group = %spawn.group,
                rank = spawn.rank,
                generation = spawn.generation,
                program = %program.display(),
                "starting an adopted epoch's engine from the previous daemon image"
            );
            (
                None,
                program,
                previous.sysroot.clone(),
                previous.build.clone().unwrap_or_default(),
            )
        } else {
            let file = std::fs::File::open(&self.image)
                .map_err(|error| format!("opening {}: {error}", self.image.display()))?;
            (Some(file), self.image.clone(), None, self.build.clone())
        };
        let reason = ::service::exit_reason::create()
            .map_err(|error| format!("creating the process's exit reason file: {error}"))?;
        let shared = ::service::shm::create()
            .map_err(|error| format!("creating the process's shared memory file: {error}"))?;

        let (daemon_channel, child_control_fd, phase) = if use_previous {
            (None, None, HostPhase::Standalone)
        } else {
            let (daemon_end, child_end) = UnixStream::pair()
                .map_err(|error| format!("creating host-control socketpair: {error}"))?;
            let connection = ::service::Connection::new(daemon_end)
                .map_err(|error| format!("configuring host-control socket: {error}"))?;
            (
                Some(connection),
                Some(OwnedFd::from(child_end)),
                HostPhase::Starting {
                    started_at: Instant::now(),
                },
            )
        };

        let mut command = Command::new(program.as_os_str());
        command.arg(proto::ENGINE_COMMAND);
        command.envs(proto::ENGINE_RUNTIME_ENV);
        match sysroot {
            Some(builder::sysroot::Named::Path(path)) => {
                command.env(builder::sysroot::VARIABLE, path);
            }
            Some(builder::sysroot::Named::Unset) => {
                command.env_remove(builder::sysroot::VARIABLE);
            }
            None => {}
        }
        crate::engine::launch::inherit(&mut command, launch);
        if let Some(child_fd) = child_control_fd {
            inherit_host_control(&mut command, child_fd);
        }
        ::service::exit_reason::inherit(&mut command, &reason);
        ::service::shm::inherit(&mut command, &shared);
        command.args(::service::logging::arguments());
        inherit_lifeline(&mut command, shell.lifeline());
        command.session();
        for reservation in &spawn.inherit {
            if let Some(held) = self.reservations.remove(reservation) {
                command.inherit_owned(OwnedFd::from(held.listener));
            }
        }

        let records = Records {
            reason: Some(reason),
            shared: Some(shared),
        };
        let image_fd = match &image_file {
            Some(file) => file.as_fd(),
            None => self
                .previous
                .as_ref()
                .ok_or_else(|| "the previous daemon image is no longer held".to_owned())?
                .image
                .as_fd(),
        };
        let child = Child::spawn(shell, image_fd, command, records)
            .map_err(|error| format!("spawning {}: {error}", program.display()))?;
        Ok((child, daemon_channel, host_build, phase))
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

    /// Stops every slot/process of `owner`'s `group`, of launch generation `generation` when one
    /// is named, as request `request` of `asker` asked.
    ///
    /// Inside a multi-slot resident `HostPhase::Ready` host, sends `ToHost::StopEpoch` for only
    /// the matched slot(s) without signalling sibling slots; once no active or spawning slot
    /// remains in that host, moves the host to `HostPhase::Draining` (allowing clean
    /// `reset_devices_on_exit` + exit 0, with `TERMINATE_GRACE` fallback to `SIGKILL`). For
    /// standalone or starting hosts where all slots stop, signals the session `SIGTERM` directly.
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
        let mut keys = Vec::new();
        // Cancel any matching deferred spawns queued behind a starting host before they launch.
        let mut remaining_deferred = Vec::with_capacity(self.deferred_spawns.len());
        for deferred in std::mem::take(&mut self.deferred_spawns) {
            let matched = deferred.owner == owner
                && deferred.spawn.group == group
                && generation.is_none_or(|target| deferred.spawn.generation == target);
            if matched {
                self.spawned_replies.push((
                    deferred.asker,
                    proto::process::Reply {
                        id: deferred.request_id,
                        error: "launch cancelled by stop".to_owned(),
                        kind: None,
                        lost: false,
                    },
                ));
            } else {
                remaining_deferred.push(deferred);
            }
        }
        self.deferred_spawns = remaining_deferred;
        for host in self.hosts.values_mut() {
            for spawning in host.spawning_slots.values_mut() {
                if matches(&spawning.key) && !spawning.cancelled {
                    spawning.cancelled = true;
                    spawning.cancel_stop = Some(asker);
                    self.spawned_replies.push((
                        spawning.asker,
                        proto::process::Reply {
                            id: spawning.client_request_id,
                            error: "launch cancelled by stop".to_owned(),
                            kind: None,
                            lost: false,
                        },
                    ));
                    if !keys.contains(&spawning.key) {
                        keys.push(spawning.key.clone());
                    }
                }
            }
            let matched: Vec<Key> = host
                .slots
                .keys()
                .filter(|key| matches(key))
                .cloned()
                .collect();
            for key in &matched {
                if let Some(slot) = host.slots.remove(key) {
                    let sent_stop =
                        host.phase == HostPhase::Ready && host.send_stop_epoch(key.generation, "");
                    host.ending_slots.push(EndingSlot {
                        key: key.clone(),
                        gpus: slot.gpus,
                        report: asker,
                        reason: Some(String::new()),
                        reported_exit: None,
                    });
                    // Standalone or pre-hello host with no remaining live slots: terminate the
                    // OS session directly.
                    if !sent_stop
                        && !host.has_live_work()
                        && !matches!(host.phase, HostPhase::Draining { .. })
                    {
                        signal_session(host.child.id(), libc::SIGTERM);
                        host.channel = None;
                        host.phase = HostPhase::Draining {
                            terminated: Some(now),
                            killed: false,
                            exited: false,
                            sticky_fault: false,
                        };
                    }
                }
            }
            keys.extend(matched);

            // If a ready host has no remaining live/spawning slots after `StopEpoch`, mark it
            // draining so no new `SpawnEpoch` targets it while its last slot resets and exits.
            if !host.has_live_work()
                && !host.ending_slots.is_empty()
                && !matches!(host.phase, HostPhase::Draining { .. })
            {
                host.phase = HostPhase::Draining {
                    terminated: Some(now),
                    killed: false,
                    exited: false,
                    sticky_fault: false,
                };
            }

            // A slot that was ending already ends with this stop too: its completion replies to it.
            for ending in &host.ending_slots {
                if matches(&ending.key) && !keys.contains(&ending.key) {
                    keys.push(ending.key.clone());
                }
            }
        }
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

    /// Ends what a connection that closed leaves: every slot/process it asked for, and, when it
    /// was `engine`'s process link, every slot/process and reservation that engine owns. Inside a
    /// shared resident host, stops only the owned slots via `StopEpoch` without killing sibling
    /// slots.
    pub(crate) fn release(&mut self, connection: u64, engine: Option<u64>) {
        let owner = engine.map(Owner::Engine);
        let now = Instant::now();
        self.deferred_spawns.retain(|deferred| {
            deferred.asker != Asker::Connection(connection) && Some(deferred.owner) != owner
        });
        for host in self.hosts.values_mut() {
            for spawning in host.spawning_slots.values_mut() {
                if spawning.asker == Asker::Connection(connection)
                    || Some(spawning.key.owner) == owner
                {
                    spawning.cancelled = true;
                }
            }
            let ended: Vec<Key> = host
                .slots
                .keys()
                .filter(|key| {
                    key.asker == Asker::Connection(connection) || Some(key.owner) == owner
                })
                .cloned()
                .collect();
            for key in ended {
                if let Some(slot) = host.slots.remove(&key) {
                    let reason = if Some(key.owner) == owner {
                        "the process link of the engine that owns it closed"
                    } else {
                        "the connection that asked for its launch closed"
                    };
                    let asker = key.asker;
                    let sent_stop = host.phase == HostPhase::Ready
                        && host.send_stop_epoch(key.generation, reason);
                    host.ending_slots.push(EndingSlot {
                        key,
                        gpus: slot.gpus,
                        report: asker,
                        reason: Some(reason.to_owned()),
                        reported_exit: None,
                    });
                    if !sent_stop
                        && !host.has_live_work()
                        && !matches!(host.phase, HostPhase::Draining { .. })
                    {
                        signal_session(host.child.id(), libc::SIGTERM);
                        host.channel = None;
                        host.phase = HostPhase::Draining {
                            terminated: Some(now),
                            killed: false,
                            exited: false,
                            sticky_fault: false,
                        };
                    }
                }
            }
            if !host.has_live_work()
                && !host.ending_slots.is_empty()
                && !matches!(host.phase, HostPhase::Draining { .. })
            {
                host.phase = HostPhase::Draining {
                    terminated: Some(now),
                    killed: false,
                    exited: false,
                    sticky_fault: false,
                };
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
        self.deferred_spawns.clear();
        for host in self.hosts.values_mut() {
            host.channel = None;
            host.spawning_slots.clear();
            let slots: Vec<(Key, HostedSlot)> = host.slots.drain().collect();
            for (key, slot) in slots {
                let asker = key.asker;
                host.ending_slots.push(EndingSlot {
                    key,
                    gpus: slot.gpus,
                    report: asker,
                    reason: Some(String::new()),
                    reported_exit: None,
                });
            }
            if !matches!(host.phase, HostPhase::Draining { .. }) {
                signal_session(host.child.id(), libc::SIGTERM);
                host.phase = HostPhase::Draining {
                    terminated: Some(now),
                    killed: false,
                    exited: false,
                    sticky_fault: false,
                };
            }
        }
        self.reservations.clear();
        let deadline = now + STOP_BOUND;
        while !self.hosts.is_empty() && Instant::now() < deadline {
            let _ = self.exits();
            if !self.hosts.is_empty() {
                let wait = ENDING_POLL.min(deadline.saturating_duration_since(Instant::now()));
                let mut fds = self.poll_fds();
                if fds.is_empty() {
                    break;
                }
                let _ = ::service::wait_ready(&mut fds, Some(wait));
            }
        }
        if !self.hosts.is_empty() {
            tracing::warn!(
                processes = self.hosts.len(),
                "processes did not end within the bound as their daemon ended"
            );
        }
        for host in self.hosts.values_mut() {
            if host.child.has_exited().unwrap_or(false) {
                let removed = host.child.release_shared_memory();
                if !removed.is_empty() {
                    tracing::info!(
                        pid = host.child.id(),
                        ?removed,
                        "removed the NCCL shared memory of a process left unreaped"
                    );
                }
            }
        }
    }

    /// Records that `key` ended for any in-flight `Stop` waiting on it.
    fn mark_stopped_key(&mut self, key: &Key) {
        for stopping in &mut self.stopping {
            if let Some(at) = stopping.keys.iter().position(|candidate| candidate == key) {
                stopping.keys.swap_remove(at);
                stopping.exited.push(key.generation);
            }
        }
    }

    /// Processes all incoming `FromHost` messages on `--host-control` channels, advances host
    /// lifecycle phases, retries any fallback/deferred spawns, reaps exited OS processes (fanning
    /// out `Reaped(Exit)` for every hosted slot on shared-host crash), and settles stops.
    /// Never blocks.
    pub(crate) fn exits(&mut self) -> Vec<(Asker, Reaped)> {
        let now = Instant::now();
        let mut reported = Vec::new();
        let mut fallback_spawns = Vec::new();
        let mut gpus_changed = false;

        // 1. Drain `--host-control` channels (`HostHello`, `EpochSpawned`, `EpochExited`) and
        //    enforce `HOST_HELLO_GRACE` / `SPAWN_EPOCH_TIMEOUT`.
        let host_ids: Vec<u64> = self.hosts.keys().copied().collect();
        for host_id in host_ids {
            self.poll_host_channel(
                host_id,
                now,
                &mut reported,
                &mut fallback_spawns,
                &mut gpus_changed,
            );
        }

        // 2. Fallback any `SpawnEpoch` rejected or orphaned by a draining/crashed host before
        //    replaying queued `deferred_spawns`.
        self.retry_fallback_spawns(fallback_spawns, &mut gpus_changed);
        self.replay_deferred_spawns();

        // 3. Observe OS process exits via `pidfd`, escalate draining hosts past `TERMINATE_GRACE`,
        //    and reap once sessions are empty — fanning out `Reaped(Exit)` for every hosted slot.
        let mut late_fallbacks = Vec::new();
        let mut reaped_hosts = Vec::new();
        let host_ids: Vec<u64> = self.hosts.keys().copied().collect();
        for host_id in host_ids {
            let Some(host) = self.hosts.get_mut(&host_id) else {
                continue;
            };
            let already_exited = matches!(host.phase, HostPhase::Draining { exited: true, .. });
            if !already_exited && child_exited(&mut host.child, host_id) {
                // Drain any final `EpochExited` frames buffered before the process exited.
                self.poll_host_channel(
                    host_id,
                    now,
                    &mut reported,
                    &mut late_fallbacks,
                    &mut gpus_changed,
                );
                let Some(host) = self.hosts.get_mut(&host_id) else {
                    continue;
                };
                host.channel = None;
                late_fallbacks.extend(host.spawning_slots.drain().map(|(_, s)| s));
                let sticky = matches!(
                    host.phase,
                    HostPhase::Draining {
                        sticky_fault: true,
                        ..
                    }
                );
                signal_session(host.child.id(), libc::SIGKILL);
                host.phase = HostPhase::Draining {
                    terminated: None,
                    killed: true,
                    exited: true,
                    sticky_fault: sticky,
                };
            }

            let Some(host) = self.hosts.get_mut(&host_id) else {
                continue;
            };
            if let HostPhase::Draining {
                terminated,
                ref mut killed,
                exited,
                ..
            } = host.phase
            {
                let grace_over =
                    terminated.is_none_or(|started| now.duration_since(started) >= TERMINATE_GRACE);
                if !*killed && (exited || grace_over) {
                    if !exited {
                        tracing::warn!(
                            host_id,
                            pid = host.child.id(),
                            "a host process did not end after grace; its session is sent SIGKILL"
                        );
                    }
                    signal_session(host.child.id(), libc::SIGKILL);
                    *killed = true;
                }
                if exited && !session_lives(host.child.id()) {
                    match host.child.reap() {
                        Ok(status) => reaped_hosts.push((host_id, status)),
                        Err(error) => {
                            tracing::warn!(
                                host_id,
                                pid = host.child.id(),
                                %error,
                                "an exited process could not be reaped; it stays supervised"
                            );
                        }
                    }
                }
            }
        }

        for (host_id, status) in reaped_hosts {
            let Some(host) = self.hosts.remove(&host_id) else {
                continue;
            };
            gpus_changed = true;
            let os_reason = host.child.reason();
            let removed = host.child.release_shared_memory();
            if !removed.is_empty() {
                tracing::info!(
                    host_id,
                    pid = host.child.id(),
                    ?removed,
                    "removed the NCCL shared memory a process left"
                );
            }
            let sticky_reason = if matches!(
                host.phase,
                HostPhase::Draining {
                    sticky_fault: true,
                    ..
                }
            ) {
                Some(
                    host.ending_slots
                        .iter()
                        .find_map(|ending| {
                            ending
                                .reported_exit
                                .as_ref()
                                .filter(|(_, reason)| !reason.is_empty())
                                .map(|(_, reason)| reason.clone())
                        })
                        .unwrap_or_else(|| "host exited on sticky GPU fault".to_owned()),
                )
            } else {
                None
            };
            for ending in host.ending_slots {
                let (reaped_status, reason) = match ending.reported_exit {
                    Some((code, slot_reason)) => {
                        let reason = ending.reason.unwrap_or(slot_reason);
                        (Some(code), reason)
                    }
                    None => (None, ending.reason.unwrap_or_else(|| os_reason.clone())),
                };
                tracing::info!(
                    owner = ?ending.key.owner,
                    group = %ending.key.group,
                    rank = ending.key.rank,
                    generation = ending.key.generation,
                    %status,
                    %reason,
                    "a process ended"
                );
                self.mark_stopped_key(&ending.key);
                let (_, reaped) = match reaped_status {
                    Some(code) => ending.key.reaped_code(&self.host, code, reason),
                    None => ending.key.reaped(&self.host, status, reason),
                };
                reported.push((ending.report, reaped));
            }
            for (key, _) in host.slots {
                let slot_reason = if !os_reason.is_empty() {
                    os_reason.clone()
                } else {
                    sticky_reason.clone().unwrap_or_default()
                };
                tracing::info!(
                    owner = ?key.owner,
                    group = %key.group,
                    rank = key.rank,
                    generation = key.generation,
                    %status,
                    reason = %slot_reason,
                    "a hosted slot ended with its host process"
                );
                self.mark_stopped_key(&key);
                let (asker, reaped) = key.reaped(&self.host, status, slot_reason);
                reported.push((asker, reaped));
            }
        }

        self.retry_fallback_spawns(late_fallbacks, &mut gpus_changed);
        self.replay_deferred_spawns();
        self.settle_stops(now);
        if gpus_changed || !reported.is_empty() {
            self.release_unused_gpus();
        }
        reported
    }

    /// Drains incoming `FromHost` messages on `host_id`'s control channel and updates its phase.
    fn poll_host_channel(
        &mut self,
        host_id: u64,
        now: Instant,
        reported: &mut Vec<(Asker, Reaped)>,
        fallback_spawns: &mut Vec<SpawningSlot>,
        gpus_changed: &mut bool,
    ) {
        let mut received = Vec::new();
        let mut closed = false;
        if let Some(host) = self.hosts.get_mut(&host_id)
            && let Some(channel) = host.channel.as_mut()
        {
            loop {
                match channel.try_recv::<FromHost>() {
                    Ok(Some(msg)) => received.push(msg),
                    Ok(None) => break,
                    Err(_) => {
                        closed = true;
                        break;
                    }
                }
            }
        }

        for msg in received {
            match msg.kind {
                Some(from_host::Kind::Hello(hello)) => {
                    let window = self.window.current();
                    let compatible = self.hosts.get(&host_id).is_some_and(|host| {
                        (hello.build == proto::BUILD
                            || hello.build == proto::ENGINE_BUILD
                            || hello.build == host.build)
                            && proto::agree(hello.oldest, hello.newest, window)
                                .is_ok_and(|v| v >= proto::EPOCH_SLOTS)
                    });
                    if let Some(host) = self.hosts.get_mut(&host_id)
                        && matches!(host.phase, HostPhase::Starting { .. })
                    {
                        if compatible {
                            tracing::info!(
                                host_id,
                                pid = host.child.id(),
                                build = %hello.build,
                                initial_engine = hello.initial_engine,
                                "resident engine host ready for EpochSlot multiplexing"
                            );
                            host.phase = HostPhase::Ready;
                        } else {
                            tracing::warn!(
                                host_id,
                                stated_build = %hello.build,
                                expected_build = %host.build,
                                "host hello incompatible; treating process as standalone"
                            );
                            host.channel = None;
                            host.phase = HostPhase::Standalone;
                        }
                    }
                }
                Some(from_host::Kind::EpochSpawned(ack)) => {
                    let spawning = self
                        .hosts
                        .get_mut(&host_id)
                        .and_then(|host| host.spawning_slots.remove(&ack.request_id));
                    let Some(spawning) = spawning else {
                        continue;
                    };
                    if ack.error.is_empty() {
                        if spawning.cancelled {
                            let (report, reason) = match spawning.cancel_stop {
                                Some(stop_asker) => (stop_asker, String::new()),
                                None => (
                                    spawning.asker,
                                    "the connection that asked for its launch closed".to_owned(),
                                ),
                            };
                            if let Some(host) = self.hosts.get_mut(&host_id) {
                                host.send_stop_epoch(spawning.key.generation, &reason);
                                host.ending_slots.push(EndingSlot {
                                    key: spawning.key,
                                    gpus: spawning.gpus,
                                    report,
                                    reason: Some(reason),
                                    reported_exit: None,
                                });
                                if !host.has_live_work() {
                                    host.phase = HostPhase::Draining {
                                        terminated: Some(now),
                                        killed: false,
                                        exited: false,
                                        sticky_fault: false,
                                    };
                                }
                            }
                        } else {
                            // Host accepted the slot and owns the duplicated listeners.
                            drop(spawning.reserved);
                            self.replace_duplicate_key(&spawning.key, spawning.asker);
                            if let Some(host) = self.hosts.get_mut(&host_id) {
                                let pid = host.child.id();
                                host.slots.insert(
                                    spawning.key,
                                    HostedSlot {
                                        gpus: spawning.gpus,
                                    },
                                );
                                self.spawned_replies.push((
                                    spawning.asker,
                                    proto::process::Reply {
                                        id: spawning.client_request_id,
                                        error: String::new(),
                                        kind: Some(reply::Kind::Spawned(Spawned { pid })),
                                        lost: false,
                                    },
                                ));
                            }
                        }
                    } else {
                        tracing::info!(
                            host_id,
                            engine = ack.engine,
                            error = %ack.error,
                            "resident host declined SpawnEpoch; falling back to fresh host"
                        );
                        if let Some(host) = self.hosts.get_mut(&host_id) {
                            host.channel = None;
                            if !matches!(host.phase, HostPhase::Draining { .. }) {
                                host.phase = if host.has_live_work() {
                                    HostPhase::Standalone
                                } else {
                                    HostPhase::Draining {
                                        terminated: Some(now),
                                        killed: false,
                                        exited: false,
                                        sticky_fault: false,
                                    }
                                };
                            }
                        }
                        fallback_spawns.push(spawning);
                    }
                }
                Some(from_host::Kind::EpochExited(exited)) => {
                    let mut settled_now = None;
                    if let Some(host) = self.hosts.get_mut(&host_id) {
                        if exited.sticky_fault {
                            fallback_spawns.extend(host.spawning_slots.drain().map(|(_, s)| s));
                            if !matches!(host.phase, HostPhase::Draining { .. }) {
                                host.phase = HostPhase::Draining {
                                    terminated: Some(now),
                                    killed: false,
                                    exited: false,
                                    sticky_fault: true,
                                };
                            }
                        }
                        if let Some(pos) = host
                            .ending_slots
                            .iter()
                            .position(|slot| slot.key.generation == exited.engine)
                        {
                            // Keep the final/sticky slot until the OS host process exits and is
                            // reaped so GPUs and NCCL SHM are fully released before relaunch.
                            if !exited.sticky_fault && host.has_live_work() {
                                let slot = host.ending_slots.swap_remove(pos);
                                let reason = slot.reason.unwrap_or_else(|| exited.reason.clone());
                                settled_now = Some((slot.key, slot.report, reason));
                            } else {
                                host.ending_slots[pos].reported_exit =
                                    Some((exited.code, exited.reason.clone()));
                            }
                        } else if let Some(key) = host
                            .slots
                            .keys()
                            .find(|key| key.generation == exited.engine)
                            .cloned()
                            && let Some(slot) = host.slots.remove(&key)
                        {
                            if !exited.sticky_fault && host.has_live_work() {
                                let asker = key.asker;
                                settled_now = Some((key, asker, exited.reason.clone()));
                            } else {
                                let asker = key.asker;
                                host.ending_slots.push(EndingSlot {
                                    key,
                                    gpus: slot.gpus,
                                    report: asker,
                                    reason: None,
                                    reported_exit: Some((exited.code, exited.reason.clone())),
                                });
                                if !matches!(host.phase, HostPhase::Draining { .. }) {
                                    host.phase = HostPhase::Draining {
                                        terminated: Some(now),
                                        killed: false,
                                        exited: false,
                                        sticky_fault: exited.sticky_fault,
                                    };
                                }
                            }
                        }
                        if !host.has_live_work()
                            && !matches!(host.phase, HostPhase::Draining { .. })
                        {
                            host.phase = HostPhase::Draining {
                                terminated: Some(now),
                                killed: false,
                                exited: false,
                                sticky_fault: exited.sticky_fault,
                            };
                        }
                    }
                    if let Some((key, report_asker, reason)) = settled_now {
                        *gpus_changed = true;
                        tracing::info!(
                            host_id,
                            group = %key.group,
                            rank = key.rank,
                            generation = key.generation,
                            code = exited.code,
                            sticky_fault = exited.sticky_fault,
                            %reason,
                            "a hosted epoch slot exited"
                        );
                        self.mark_stopped_key(&key);
                        let (_, reaped) = key.reaped_code(&self.host, exited.code, reason);
                        reported.push((report_asker, reaped));
                    }
                }
                None => {}
            }
        }

        if let Some(host) = self.hosts.get_mut(&host_id) {
            // Expire any hung `SpawnEpoch` requests.
            let expired: Vec<u64> = host
                .spawning_slots
                .iter()
                .filter_map(|(&id, slot)| (slot.deadline <= now).then_some(id))
                .collect();
            for id in expired {
                if let Some(slot) = host.spawning_slots.remove(&id) {
                    tracing::warn!(
                        host_id,
                        engine = slot.key.generation,
                        "SpawnEpoch timed out awaiting host ack; falling back to fresh host"
                    );
                    fallback_spawns.push(slot);
                    closed = true;
                }
            }

            if closed {
                host.channel = None;
                fallback_spawns.extend(host.spawning_slots.drain().map(|(_, s)| s));
                match host.phase {
                    HostPhase::Starting { .. } => {
                        host.phase = HostPhase::Standalone;
                    }
                    HostPhase::Ready => {
                        host.phase = if host.has_live_work() {
                            HostPhase::Standalone
                        } else {
                            HostPhase::Draining {
                                terminated: Some(now),
                                killed: false,
                                exited: false,
                                sticky_fault: false,
                            }
                        };
                    }
                    HostPhase::Standalone | HostPhase::Draining { .. } => {}
                }
            } else if let HostPhase::Starting { started_at } = host.phase
                && now.duration_since(started_at) >= HOST_HELLO_GRACE
            {
                tracing::warn!(
                    host_id,
                    pid = host.child.id(),
                    grace_ms = HOST_HELLO_GRACE.as_millis(),
                    "host did not send HostHello within grace; treating as standalone"
                );
                host.channel = None;
                host.phase = HostPhase::Standalone;
            }
        }
    }

    /// Restores reservations and retries `SpawnEpoch` requests that were refused or orphaned by a
    /// draining/crashed host.
    fn retry_fallback_spawns(&mut self, fallbacks: Vec<SpawningSlot>, gpus_changed: &mut bool) {
        if fallbacks.is_empty() {
            return;
        }
        *gpus_changed = true;
        for spawning in fallbacks {
            for (id, held) in spawning.reserved {
                self.reservations.insert(id, held);
            }
            if spawning.cancelled {
                self.mark_stopped_key(&spawning.key);
                continue;
            }
            match self.spawn_or_defer(
                spawning.key.owner,
                spawning.asker,
                spawning.client_request_id,
                &spawning.spawn,
            ) {
                Ok(SpawnOutcome::Spawned(pid)) => {
                    self.spawned_replies.push((
                        spawning.asker,
                        proto::process::Reply {
                            id: spawning.client_request_id,
                            error: String::new(),
                            kind: Some(reply::Kind::Spawned(Spawned { pid })),
                            lost: false,
                        },
                    ));
                }
                Ok(SpawnOutcome::Pending) => {}
                Err(error) => {
                    self.spawned_replies.push((
                        spawning.asker,
                        proto::process::Reply {
                            id: spawning.client_request_id,
                            error,
                            kind: None,
                            lost: false,
                        },
                    ));
                }
            }
        }
    }

    /// Replays queued same-build spawns once no current-build host remains in `HostPhase::Starting`
    /// (or once a `HostPhase::Ready` host is available).
    fn replay_deferred_spawns(&mut self) {
        if self.deferred_spawns.is_empty() {
            return;
        }
        let has_ready = self
            .hosts
            .values()
            .any(|host| host.build == self.build && host.phase == HostPhase::Ready);
        let has_starting = self.hosts.values().any(|host| {
            host.build == self.build && matches!(host.phase, HostPhase::Starting { .. })
        });
        if !has_ready && has_starting {
            return;
        }
        let pending = std::mem::take(&mut self.deferred_spawns);
        for deferred in pending {
            match self.spawn_or_defer(
                deferred.owner,
                deferred.asker,
                deferred.request_id,
                &deferred.spawn,
            ) {
                Ok(SpawnOutcome::Spawned(pid)) => {
                    self.spawned_replies.push((
                        deferred.asker,
                        proto::process::Reply {
                            id: deferred.request_id,
                            error: String::new(),
                            kind: Some(reply::Kind::Spawned(Spawned { pid })),
                            lost: false,
                        },
                    ));
                }
                Ok(SpawnOutcome::Pending) => {}
                Err(error) => {
                    self.spawned_replies.push((
                        deferred.asker,
                        proto::process::Reply {
                            id: deferred.request_id,
                            error,
                            kind: None,
                            lost: false,
                        },
                    ));
                }
            }
        }
    }

    /// Replies to every stop whose slots/processes all ended, or whose [`STOP_BOUND`] passed by
    /// `now`, naming in its error the ones still alive.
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

    /// The replies of deferred/multiplexed spawns that settled since the last call.
    pub(crate) fn spawned(&mut self) -> Vec<(Asker, proto::process::Reply)> {
        std::mem::take(&mut self.spawned_replies)
    }

    /// The replies of the stops that ended since the last call, each with the asker of its stop.
    pub(crate) fn stopped(&mut self) -> Vec<(Asker, proto::process::Reply)> {
        std::mem::take(&mut self.stopped)
    }

    /// How long the service may wait before it looks at the hosts again: [`ENDING_POLL`] while a
    /// host is starting (`HostHello` grace), draining, stopping, or has in-flight spawns.
    pub(crate) fn next_look(&self) -> Option<Duration> {
        let active_timer = !self.stopping.is_empty()
            || !self.deferred_spawns.is_empty()
            || self.hosts.values().any(|host| {
                matches!(
                    host.phase,
                    HostPhase::Starting { .. } | HostPhase::Draining { .. }
                ) || !host.ending_slots.is_empty()
                    || !host.spawning_slots.is_empty()
            });
        active_timer.then_some(ENDING_POLL)
    }

    /// Poll descriptors for all supervised hosts: each host's `pidfd` (until exited) and its
    /// `--host-control` Unix socketpair.
    pub(crate) fn poll_fds(&self) -> Vec<libc::pollfd> {
        self.hosts
            .values()
            .flat_map(HostProcess::poll_fds)
            .collect()
    }
}

/// Whether `child` of `host_id` exited, without reaping it.
fn child_exited(child: &mut Child, host_id: u64) -> bool {
    match child.has_exited() {
        Ok(exited) => exited,
        Err(error) => {
            tracing::warn!(
                host_id,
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
    /// Summary of the logical slots/processes this node currently supervises (including ending
    /// ones) for the daemon's process table, without transferring ownership.
    pub(crate) fn live(&self) -> Vec<LiveProcess> {
        self.hosts
            .values()
            .flat_map(HostProcess::live_entries)
            .collect()
    }

    /// Checkpoints every supervised host process (including its `--host-control` socketpair,
    /// active/ending logical slots, and pending stops), every socket reservation, and the node's
    /// GPU claims into `fds`, leaving this supervisor holding nothing afterwards.
    ///
    /// # Errors
    ///
    /// Fails when a host cannot checkpoint yet or a descriptor cannot be duplicated; this
    /// supervisor keeps all hosts and GPU claims intact on error.
    pub(crate) fn checkpoint_in_place(
        &mut self,
        fds: &mut ::service::FdTable,
    ) -> std::io::Result<SupervisorSnapshot> {
        if !self.can_checkpoint() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "a host control channel or spawn is still in flight",
            ));
        }
        let mut staged_hosts = Vec::with_capacity(self.hosts.len());
        for (&host_id, host) in &self.hosts {
            let (pidfd, reason, shared) = host.checkpoint_child_fds()?;
            staged_hosts.push((host_id, pidfd, reason, shared));
        }
        let mut staged_reservations = Vec::with_capacity(self.reservations.len());
        for (&id, reservation) in &self.reservations {
            let fd = OwnedFd::from(reservation.listener.try_clone()?);
            staged_reservations.push((id, reservation.owner, reservation.group.clone(), fd));
        }
        // Only mutate `self` once every descriptor clone above has succeeded.
        let gpus = self.gpus.checkpoint_in_place(fds)?;
        let mut hosts = Vec::with_capacity(staged_hosts.len());
        for (host_id, pidfd, reason, shared) in staged_hosts {
            if let Some(host) = self.hosts.remove(&host_id) {
                hosts.push(host.into_snapshot(fds, pidfd, reason, shared)?);
            }
        }
        let reservations = staged_reservations
            .into_iter()
            .map(|(id, owner, group, fd)| ReservationSnapshot {
                id,
                owner,
                group,
                fd: fds.push(fd),
            })
            .collect();
        self.reservations.clear();
        let stopping = self
            .stopping
            .drain(..)
            .map(|stopping| StoppingSnapshot {
                asker: stopping.asker,
                request: stopping.request,
                keys: stopping.keys,
                exited: stopping.exited,
            })
            .collect();
        Ok(SupervisorSnapshot {
            gpus,
            hosts,
            processes: Vec::new(),
            reservations,
            next_reservation: self.next_reservation,
            stopping,
        })
    }

    /// Attaches the retained previous daemon image after restoring from a checkpoint.
    pub(crate) fn with_previous(mut self, previous: Option<PreviousImage>) -> Self {
        self.previous = previous;
        self
    }
}

impl ::service::Checkpointable for Supervisor {
    type Snapshot = SupervisorSnapshot;
    type Context = String;
    type Error = std::io::Error;

    fn checkpoint(mut self, fds: &mut ::service::FdTable) -> std::io::Result<SupervisorSnapshot> {
        self.checkpoint_in_place(fds)
    }

    fn restore(
        snap: SupervisorSnapshot,
        fds: &mut ::service::FdTable,
        host: &String,
    ) -> std::io::Result<Self> {
        let gpus = super::gpus::Gpus::restore(snap.gpus, fds, &())?;
        let mut supervisor = Self::new(host.clone(), gpus, PathBuf::from(super::RUNNING_IMAGE));
        for reservation in snap.reservations {
            let listener = TcpListener::from(fds.take(reservation.fd)?);
            supervisor.reservations.insert(
                reservation.id,
                Reservation {
                    owner: reservation.owner,
                    group: reservation.group,
                    listener,
                },
            );
        }
        let now = Instant::now();
        for host_snap in snap.hosts {
            let pidfd = fds.take(host_snap.pidfd)?;
            let reason = host_snap.reason_fd.map(|slot| fds.take(slot)).transpose()?;
            let shared = host_snap.shared_fd.map(|slot| fds.take(slot)).transpose()?;
            let child = Child::adopt(host_snap.pid, pidfd, Records { reason, shared });
            let channel = host_snap
                .channel
                .map(|conn| ::service::Connection::restore(conn, fds, &()))
                .transpose()?;
            let phase = match host_snap.phase {
                HostPhaseSnapshot::Starting => HostPhase::Starting { started_at: now },
                HostPhaseSnapshot::Ready => {
                    if channel.is_some() {
                        HostPhase::Ready
                    } else {
                        HostPhase::Standalone
                    }
                }
                HostPhaseSnapshot::Standalone => HostPhase::Standalone,
                HostPhaseSnapshot::Draining {
                    killed,
                    sticky_fault,
                } => {
                    if channel.is_none() {
                        let signal = if killed { libc::SIGKILL } else { libc::SIGTERM };
                        signal_session(child.id(), signal);
                    }
                    HostPhase::Draining {
                        terminated: Some(now),
                        killed,
                        exited: false,
                        sticky_fault,
                    }
                }
            };
            let slots = host_snap
                .slots
                .into_iter()
                .map(|slot| (slot.key, HostedSlot { gpus: slot.gpus }))
                .collect();
            let ending_slots = host_snap
                .ending_slots
                .into_iter()
                .map(|ending| EndingSlot {
                    key: ending.key,
                    gpus: ending.gpus,
                    report: ending.report,
                    reason: ending.reason,
                    reported_exit: None,
                })
                .collect();
            let host_id = supervisor.next_host;
            supervisor.next_host += 1;
            tracing::info!(
                host_id,
                pid = child.id(),
                build = %host_snap.build,
                ?phase,
                "adopted a host process"
            );
            supervisor.hosts.insert(
                host_id,
                HostProcess {
                    id: host_id,
                    build: host_snap.build,
                    child,
                    channel,
                    phase,
                    slots,
                    ending_slots,
                    spawning_slots: HashMap::new(),
                },
            );
        }
        // Adopt standalone processes from an earlier pre-`EPOCH_SLOTS` daemon snapshot.
        for process in snap.processes {
            let pidfd = fds.take(process.pidfd)?;
            let reason = process.reason_fd.map(|slot| fds.take(slot)).transpose()?;
            let shared = process.shared_fd.map(|slot| fds.take(slot)).transpose()?;
            let child = Child::adopt(process.pid, pidfd, Records { reason, shared });
            let gpus = process
                .gpus
                .unwrap_or_else(|| supervisor.gpus.held().clone());
            tracing::info!(
                group = %process.group,
                rank = process.rank,
                generation = process.generation,
                pid = process.pid,
                ending = process.ending.is_some(),
                "adopted a process"
            );
            let key = Key {
                owner: process.owner,
                asker: process.asker,
                group: process.group,
                rank: process.rank,
                generation: process.generation,
            };
            let host_id = supervisor.next_host;
            supervisor.next_host += 1;
            let (phase, slots, ending_slots) = match process.ending {
                None => {
                    let mut slots = HashMap::new();
                    slots.insert(key, HostedSlot { gpus });
                    (HostPhase::Standalone, slots, Vec::new())
                }
                Some(ending) => {
                    let signal = if ending.killed {
                        libc::SIGKILL
                    } else {
                        libc::SIGTERM
                    };
                    signal_session(child.id(), signal);
                    (
                        HostPhase::Draining {
                            terminated: Some(now),
                            killed: ending.killed,
                            exited: false,
                            sticky_fault: false,
                        },
                        HashMap::new(),
                        vec![EndingSlot {
                            key,
                            gpus,
                            report: ending.report,
                            reason: ending.reason,
                            reported_exit: None,
                        }],
                    )
                }
            };
            supervisor.hosts.insert(
                host_id,
                HostProcess {
                    id: host_id,
                    build: String::new(),
                    child,
                    channel: None,
                    phase,
                    slots,
                    ending_slots,
                    spawning_slots: HashMap::new(),
                },
            );
        }
        supervisor.stopping = snap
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
        tracing::info!(
            hosts = supervisor.hosts.len(),
            "a supervisor restored the processes the previous daemon supervised"
        );
        supervisor.next_reservation = snap.next_reservation;
        Ok(supervisor)
    }
}

impl Drop for Supervisor {
    /// A daemon's processes never outlive it, unless it checkpointed them. Its GPU claims drop
    /// with its fields after this returns, so they are released only once every process it
    /// supervised ended, or the bound of [`Supervisor::terminate_all`] passed.
    fn drop(&mut self) {
        self.terminate_all();
    }
}

/// Summary of one currently supervised process for the daemon's live process table.
#[derive(Debug, Clone)]
pub(crate) struct LiveProcess {
    pub(crate) group: String,
    pub(crate) rank: u32,
    pub(crate) generation: u64,
    pub(crate) pid: u32,
}

/// Serializable snapshot of [`Supervisor`] crossing a daemon checkpoint/restore boundary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SupervisorSnapshot {
    pub(crate) gpus: super::gpus::GpusSnapshot,
    #[serde(default)]
    pub(crate) hosts: Vec<HostSnapshot>,
    /// Legacy standalone process records from a pre-`EPOCH_SLOTS` daemon snapshot.
    #[serde(default)]
    pub(crate) processes: Vec<ProcessSnapshot>,
    pub(crate) reservations: Vec<ReservationSnapshot>,
    pub(crate) next_reservation: u64,
    /// The stops not replied to yet, which the next image replies to once their processes are
    /// reaped.
    #[serde(default)]
    pub(crate) stopping: Vec<StoppingSnapshot>,
}

impl SupervisorSnapshot {
    /// Returns the OS process id hosting `(group, rank, generation)` in this snapshot, checking
    /// current `hosts` first and falling back to legacy `processes` for pre-`EPOCH_SLOTS` execs.
    pub(crate) fn pid(&self, group: &str, rank: u32, generation: u64) -> Option<u32> {
        for host in &self.hosts {
            let matched = host
                .slots
                .iter()
                .map(|slot| &slot.key)
                .chain(host.ending_slots.iter().map(|slot| &slot.key))
                .any(|key| key.group == group && key.rank == rank && key.generation == generation);
            if matched {
                return Some(host.pid);
            }
        }
        self.processes
            .iter()
            .find(|process| {
                process.group == group && process.rank == rank && process.generation == generation
            })
            .map(|process| process.pid)
    }
}

/// One checkpointed supervised process, referencing its pidfd and optional record descriptors by
/// slot index in [`::service::FdTable`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ProcessSnapshot {
    pub(crate) owner: Owner,
    /// Who asked for its launch, which its exit report goes to.
    pub(crate) asker: Asker,
    pub(crate) group: String,
    pub(crate) rank: u32,
    pub(crate) generation: u64,
    pub(crate) pid: u32,
    pub(crate) pidfd: usize,
    #[serde(default)]
    pub(crate) reason_fd: Option<usize>,
    #[serde(default)]
    pub(crate) shared_fd: Option<usize>,
    /// How the daemon was ending it, when it was.
    #[serde(default)]
    pub(crate) ending: Option<EndingSnapshot>,
    /// The GPUs it runs on, by node ordinal.
    #[serde(default)]
    pub(crate) gpus: Option<BTreeSet<u32>>,
}

/// How a daemon was ending a process it checkpointed ([`Ending`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct EndingSnapshot {
    report: Asker,
    reason: Option<String>,
    killed: bool,
}

/// A stop not replied to yet, captured in [`SupervisorSnapshot`] ([`Stopping`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct StoppingSnapshot {
    asker: Asker,
    request: u64,
    keys: Vec<Key>,
    exited: Vec<u64>,
}

/// One checkpointed socket reservation, referencing its TCP listener descriptor in
/// [`::service::FdTable`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ReservationSnapshot {
    pub(crate) id: u64,
    pub(crate) owner: Owner,
    pub(crate) group: String,
    pub(crate) fd: usize,
}

/// Resolves the installed executable path for `image` via `/proc/self/fd`, used as `argv[0]`
/// when spawning from a retained previous daemon executable descriptor.
fn fd_image_path(image: &OwnedFd) -> Option<PathBuf> {
    let link = format!("/proc/self/fd/{}", image.as_raw_fd());
    let path = std::fs::read_link(link).ok()?;
    Some(::service::image::installed_path_of(&path))
}

/// Makes the process `command` starts inherit the lifeline's read end at its
/// descriptor number, which the option appended to its command line names
/// (`proto::LIFELINE_OPTION`).
fn inherit_lifeline(command: &mut Command, read: std::os::fd::BorrowedFd<'_>) {
    command
        .arg(proto::LIFELINE_OPTION)
        .arg(read.as_raw_fd().to_string())
        .inherit(read);
}

/// A process this daemon supervises, a child of its supervisor shell (`service::shell`): one this
/// image had the shell start, or one an image of the serving process before its exec did
/// (`Supervisor::adopt`). Either is seen to exit through its pidfd and reaped by the shell on
/// request, so the image that reaps it never depends on the image that started it.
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
    /// The shared memory file the process inherited (`service::shm`).
    shared: Option<OwnedFd>,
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
    /// Its shared memory file (`service::shm`).
    pub(crate) shared: Option<OwnedFd>,
}

impl Child {
    /// Has `shell` start the process `command` describes, of the executable `image` opens, which
    /// inherits the files of `records` ([`::service::exit_reason::inherit`],
    /// [`::service::shm::inherit`]).
    pub(crate) fn spawn(
        shell: &shell::Shell,
        image: std::os::fd::BorrowedFd<'_>,
        command: Command,
        records: Records,
    ) -> std::io::Result<Self> {
        let (pid, pidfd) = shell.spawn(image, command)?;
        Ok(Self {
            pid,
            pidfd,
            exited: None,
            reason: records.reason,
            shared: records.shared,
        })
    }

    /// Clones this child's pidfd and its optional exit reason and shared memory descriptors for
    /// checkpointing across an exec.
    fn checkpoint_descriptors(
        &self,
    ) -> std::io::Result<(OwnedFd, Option<OwnedFd>, Option<OwnedFd>)> {
        let pidfd = self.pidfd()?;
        let reason = self.reason.as_ref().map(OwnedFd::try_clone).transpose()?;
        let shared = self.shared.as_ref().map(OwnedFd::try_clone).transpose()?;
        Ok((pidfd, reason, shared))
    }

    /// Removes the NCCL shared memory the process stated that no process maps any longer
    /// ([`::service::shm::release`]); returns what it removed. Call it once the process
    /// was reaped and nothing of its session is left.
    fn release_shared_memory(&self) -> Vec<PathBuf> {
        self.shared
            .as_ref()
            .map(::service::shm::release)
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

    /// Supervises process `pid`, a child of the shell that an image of the serving process before
    /// its exec had the shell start, through its pidfd, with the files it inherited that the
    /// handoff holds.
    fn adopt(pid: u32, pidfd: OwnedFd, records: Records) -> Self {
        Self {
            pid,
            pidfd,
            exited: None,
            reason: records.reason,
            shared: records.shared,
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
        Ok(self.exited.is_some() || ::service::pidfd_exited(self.pidfd.as_fd()))
    }

    /// Has the shell reap the process, which exited ([`Child::has_exited`]), and returns how it
    /// ended.
    fn reap(&mut self) -> std::io::Result<ExitStatus> {
        if let Some(exited) = self.exited {
            return Ok(exited);
        }
        let exited = shell::get()?.reap(self.pid)?.ok_or_else(|| {
            std::io::Error::other("the process had not exited when it was reaped")
        })?;
        self.exited = Some(exited);
        Ok(exited)
    }
}

#[cfg(test)]
pub(crate) mod tests;
